#include "kernel_operator.h"
#include "tiles.h"

using namespace AscendC;
using Bf = bfloat16_t;

template<int Rows, int Cols, int Depth, typename Out, int Step = 128, bool Decode = false>
class LinearCube {
    static_assert(2 * Rows * Step * sizeof(Bf) <= 64 * 1024);
    static_assert(2 * Cols * Step * sizeof(Bf) <= 64 * 1024);
    static_assert(2 * (Rows + Cols) * Depth * sizeof(Bf) <= 512 * 1024);
    static constexpr int CacheK = 8192;
    TPipe pipe;
    event_t fragmentFree[2];
    TBuf<TPosition::A1> left;
    TBuf<TPosition::B1> right;
    TBuf<TPosition::A2> fragmentA;
    TBuf<TPosition::B2> fragmentB;
    TBuf<TPosition::CO1> accumulator;
    GlobalTensor<Bf> input, weight;
    GlobalTensor<Out> output;
    int64_t rows, cols, depth;
    bool cached;

    __aicore__ inline void Pack(LocalTensor<Bf> dst, GlobalTensor<Bf> src,
                                uint16_t count, uint16_t width, uint16_t pitch) {
        Nd2NzParams params(1, count, width, 0, static_cast<uint16_t>(depth), pitch, 1, 0);
        DataCopy(dst, src, params);
    }

    __aicore__ inline void Prefetch(int64_t row, int64_t col, int64_t base,
                                    int validM, int validN, int slot) {
        int width = depth - base < Depth ? depth - base : Depth;
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        if (!cached) {
            auto panel = left.Get<Bf>()[slot * Rows * Depth];
            Pack(panel, input[row * depth + base], validM, width, Rows);
        }
        Pack(right.Get<Bf>()[slot * Cols * Depth], weight[col * depth + base],
             validN, width, validN);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ inline void Compute(int64_t row, int64_t col, int64_t endN) {
        int validM = rows - row < Rows ? rows - row : Rows;
        int validN = endN - col < Cols ? endN - col : Cols;
        int paddedM = (validM + 15) / 16 * 16;
        auto acc = accumulator.Get<float>();
        Prefetch(row, col, 0, validM, validN, 0);
        int phase = 0;
        for (int64_t base = 0; base < depth; base += Depth) {
            int slot = (base / Depth) & 1;
            int width = depth - base < Depth ? depth - base : Depth;
            if (base + Depth < depth) {
                Prefetch(row, col, base + Depth, validM, validN, slot ^ 1);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            auto panelA = left.Get<Bf>()[cached ? base * Rows : slot * Rows * Depth];
            auto panelB = right.Get<Bf>()[slot * Cols * Depth];
            for (int offset = 0; offset < width; offset += Step) {
                int stepK = width - offset < Step ? width - offset : Step;
                WaitFlag<HardEvent::M_MTE1>(fragmentFree[phase]);
                auto fragA = fragmentA.Get<Bf>()[phase * Rows * Step];
                auto fragB = fragmentB.Get<Bf>()[phase * Cols * Step];
                LoadData2DParams loadA;
                loadA.repeatTimes = stepK / 16;
                loadA.srcStride = Rows / 16;
                for (int block = 0; block < paddedM / 16; ++block) {
                    LoadData(fragA[block * stepK * 16],
                             panelA[offset * Rows + block * 256], loadA);
                }
                LoadData2DParams loadB;
                loadB.repeatTimes = validN * stepK / 256;
                loadB.srcStride = 1;
                loadB.ifTranspose = false;
                LoadData(fragB, panelB[offset * validN], loadB);
                if (offset + stepK == width) {
                    SetFlag<HardEvent::MTE1_MTE2>(slot);
                }
                SetFlag<HardEvent::MTE1_M>(phase);
                WaitFlag<HardEvent::MTE1_M>(phase);
                bool first = base == 0 && offset == 0;
                if (first) WaitFlag<HardEvent::FIX_M>(0);
                MmadParams params;
                params.m = paddedM;
                params.n = validN;
                params.k = stepK;
                params.cmatrixInitVal = first;
                Mmad(acc, fragA, fragB, params);
                SetFlag<HardEvent::M_MTE1>(fragmentFree[phase]);
                phase ^= 1;
            }
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 store;
        store.mSize = validM;
        store.nSize = validN;
        store.srcStride = paddedM;
        store.dstStride = cols;
        if constexpr (sizeof(Out) == 2) store.quantPre = QuantMode_t::F322BF16;
        Fixpipe<Out, float, CFG_ROW_MAJOR>(output[row * cols + col], acc, store);
        SetFlag<HardEvent::FIX_M>(0);
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR matrix, GM_ADDR dst,
                               int64_t totalM, int64_t totalN, int64_t totalK) {
        rows = totalM;
        cols = totalN;
        depth = totalK;
        cached = Decode && depth <= CacheK;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(src), rows * depth);
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(matrix), cols * depth);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(dst), rows * cols);
        int leftElements = cached ? Rows * depth : 2 * Rows * Depth;
        pipe.InitBuffer(left, leftElements * sizeof(Bf));
        pipe.InitBuffer(right, 2 * Cols * Depth * sizeof(Bf));
        pipe.InitBuffer(fragmentA, 2 * Rows * Step * sizeof(Bf));
        pipe.InitBuffer(fragmentB, 2 * Cols * Step * sizeof(Bf));
        pipe.InitBuffer(accumulator, Rows * Cols * sizeof(float));
        if constexpr (Decode) {
            InitConstValueParams<Bf> clear(1, leftElements / 16, 0, static_cast<Bf>(0));
            InitConstValue(left.Get<Bf>(), clear);
            PipeBarrier<PIPE_ALL>();
            if (cached) Pack(left.Get<Bf>(), input, 1, depth, Rows);
        }
        for (int slot = 0; slot < 2; ++slot) {
            fragmentFree[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            SetFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
        }
        SetFlag<HardEvent::FIX_M>(0);
        int64_t tilesN = (cols + Cols - 1) / Cols;
        int64_t tilesM = (rows + Rows - 1) / Rows;
        const int64_t cores = GetBlockNum();
        const int64_t core = GetBlockIdx();
        if (Decode && tilesN > cores && tilesN < 2 * cores && tilesN % cores != 0) {
            const int64_t groups = cols / 16;
            const int64_t perCore = groups / cores;
            const int64_t remainder = groups % cores;
            const int64_t beginN = (core * perCore + (core < remainder ? core : remainder)) * 16;
            const int64_t endN = beginN + (perCore + (core < remainder ? 1 : 0)) * 16;
            const int64_t span = endN - beginN;
            if (span > Cols && span < Cols + Cols / 2) {
                const int64_t splitN = beginN + ((span / 16 + 1) / 2) * 16;
                Compute(0, beginN, splitN);
                Compute(0, splitN, endN);
            } else {
                for (int64_t col = beginN; col < endN; col += Cols) {
                    Compute(0, col, endN);
                }
            }
        } else {
            for (int64_t tile = core; tile < tilesM * tilesN; tile += cores) {
                int64_t tileM = tile / tilesN;
                int64_t tileN = tile % tilesN;
                if (tileM & 1) tileN = tilesN - 1 - tileN;
                Compute(tileM * Rows, tileN * Cols, cols);
            }
        }
        WaitFlag<HardEvent::FIX_M>(0);
        for (int slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
            WaitFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
            pipe.ReleaseEventID<HardEvent::M_MTE1>(fragmentFree[slot]);
        }
    }
};

namespace {
constexpr int32_t TileRows = 16;
constexpr int32_t TileK = 1024;
constexpr int32_t PanelK = 4096;
constexpr int32_t MaxK = 32768;
static_assert(MaxK * sizeof(bfloat16_t) <= 64 * 1024);
constexpr int32_t FullPanelK = 5120;
constexpr int32_t FourPanelK = 3840;
constexpr int32_t TwoPanelK = 7936;
static_assert((1 + 4 * TileRows) * FourPanelK * sizeof(bfloat16_t) <= 512 * 1024);
static_assert((1 + 2 * TileRows) * TwoPanelK * sizeof(bfloat16_t) <= 512 * 1024);
static_assert((MaxK + 3 * TileRows * PanelK) * sizeof(bfloat16_t) <= 512 * 1024);
static_assert((1 + 3 * TileRows) * FullPanelK * sizeof(bfloat16_t) <= 512 * 1024);

class CompactDecode {
    TPipe pipe;
    TQue<TPosition::A1, 1> rhsL1;
    TQue<TPosition::A2, 1> rhsL0;
    TQue<TPosition::B1, 4> matrixL1;
    TBuf<TPosition::B2> matrixL0;
    event_t fragmentFree[2];
    event_t fragmentReady;
    int32_t phase;
    LoadData2DParams fullLoad;
    MmadParams fullMultiply;
    TQue<TPosition::CO1, 1> accumulators;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> rhs;
    GlobalTensor<bfloat16_t> output;
    int32_t width, panelK, nextK, stages;
    int64_t nextRow, endRow;

    __aicore__ inline LocalTensor<bfloat16_t> CacheRhs() {
        auto staging = rhsL1.AllocTensor<bfloat16_t>();
        DataCopy(staging, rhs, static_cast<uint32_t>(width));
        rhsL1.EnQue(staging);
        PrefetchPanel();
        auto source = rhsL1.DeQue<bfloat16_t>();
        auto cached = rhsL0.AllocTensor<bfloat16_t>();
        LoadData2DParams load;
        load.repeatTimes = static_cast<uint8_t>(width / 256);
        load.srcStride = 1;
        LoadData(cached, source, load);
        rhsL0.EnQue(cached);
        rhsL1.FreeTensor(source);
        for (int32_t slot = 1; slot < stages; ++slot) {
            PrefetchPanel();
        }
        return rhsL0.DeQue<bfloat16_t>();
    }

    __aicore__ inline uint16_t PanelWidth(int32_t start) const {
        return static_cast<uint16_t>(width - start < panelK ? width - start : panelK);
    }

    __aicore__ inline void PrefetchPanel() {
        if (nextRow >= endRow) return;
        const int64_t base = nextRow * width;
        const int32_t start = nextK;
        nextK += panelK;
        if (nextK >= width) {
            nextK = 0;
            nextRow += TileRows;
        }
        auto panel = matrixL1.AllocTensor<bfloat16_t>();
        Nd2NzParams pack;
        pack.ndNum = 1;
        pack.nValue = TileRows;
        pack.dValue = PanelWidth(start);
        pack.srcDValue = static_cast<uint16_t>(width);
        pack.dstNzC0Stride = TileRows;
        pack.dstNzNStride = 1;
        DataCopy(panel, matrix[base + start], pack);
        matrixL1.EnQue(panel);
    }

    template<bool Last>
    __aicore__ inline void IssueFragment(LocalTensor<float> result,
                                         const LocalTensor<bfloat16_t>& cached,
                                         LocalTensor<bfloat16_t> panel, int32_t start,
                                         int32_t localK, uint16_t active) {
        const int32_t slot = phase;
        const int32_t globalK = start + localK;
        auto packed = matrixL0.Get<bfloat16_t>()[slot * TileRows * TileK];
        WaitFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
        if constexpr (Last) {
            LoadData2DParams load = fullLoad;
            load.repeatTimes = static_cast<uint8_t>(TileRows * active / 256);
            LoadData(packed, panel[localK * TileRows], load);
        } else {
            LoadData(packed, panel[localK * TileRows], fullLoad);
        }
        SetFlag<HardEvent::MTE1_M>(fragmentReady);
        if constexpr (Last) {
            matrixL1.FreeTensor(panel);
            PrefetchPanel();
        }
        WaitFlag<HardEvent::MTE1_M>(fragmentReady);
        fullMultiply.cmatrixInitVal = globalK == 0;
        if constexpr (Last) {
            MmadParams multiply = fullMultiply;
            multiply.k = active;
            Mmad(result, cached[globalK], packed, multiply);
        } else {
            Mmad(result, cached[globalK], packed, fullMultiply);
        }
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
        phase = slot ^ 1;
    }

    __aicore__ inline void ComputeTile(int64_t rowBase, const LocalTensor<bfloat16_t>& cached) {
        auto result = accumulators.AllocTensor<float>();
        for (int32_t start = 0; start < width; start += panelK) {
            const int32_t panelWidth = PanelWidth(start);
            auto panel = matrixL1.DeQue<bfloat16_t>();
            int32_t localK = 0;
            for (; localK + TileK < panelWidth; localK += TileK) {
                IssueFragment<false>(result, cached, panel, start, localK, TileK);
            }
            IssueFragment<true>(result, cached, panel, start, localK,
                                static_cast<uint16_t>(panelWidth - localK));
        }
        accumulators.EnQue(result);
        auto ready = accumulators.DeQue<float>();
        FixpipeParamsV220 store(TileRows, 1, 16, TileRows, false);
        store.quantPre = QuantMode_t::F322BF16;
        store.deqScalar = 0;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(output[rowBase], ready, store);
        accumulators.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                               int64_t rows, int32_t contraction) {
        width = contraction;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
        pipe.InitBuffer(rhsL1, 1, width * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsL0, 1, width * sizeof(bfloat16_t));
        panelK = width <= TwoPanelK ? width : PanelK;
        stages = width <= FourPanelK ? 4 :
                 (width > FullPanelK && width <= TwoPanelK ? 2 : 3);
        pipe.InitBuffer(matrixL1, stages, TileRows * panelK * sizeof(bfloat16_t));
        pipe.InitBuffer(matrixL0, 2 * TileRows * TileK * sizeof(bfloat16_t));
        pipe.InitBuffer(accumulators, 2, 16 * TileRows * sizeof(float));

        const int64_t tiles = rows / TileRows;
        const int64_t blocks = GetBlockNum();
        const int64_t block = GetBlockIdx();
        const int64_t regular = tiles / blocks;
        const int64_t extra = tiles % blocks;
        const int64_t begin = block * regular + (block < extra ? block : extra);
        const int64_t end = begin + regular + (block < extra ? 1 : 0);
        if (begin >= end) return;
        nextRow = begin * TileRows;
        endRow = end * TileRows;
        nextK = 0;
        phase = 0;
        fullLoad.repeatTimes = static_cast<uint8_t>(TileRows * TileK / 256);
        fullLoad.srcStride = 1;
        fullLoad.ifTranspose = false;
        fullMultiply.m = 1;
        fullMultiply.n = TileRows;
        fullMultiply.k = TileK;
        fragmentReady = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_M>());
        for (int32_t slot = 0; slot < 2; ++slot) {
            fragmentFree[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
            SetFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
        }
        auto cached = CacheRhs();
        for (int64_t tile = begin; tile < end; ++tile) {
            ComputeTile(tile * TileRows, cached);
        }
        for (int32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::M_MTE1>(fragmentFree[slot]);
            pipe.ReleaseEventID<HardEvent::M_MTE1>(fragmentFree[slot]);
        }
        pipe.ReleaseEventID<HardEvent::MTE1_M>(fragmentReady);
        rhsL0.FreeTensor(cached);
    }
};
}

extern "C" __global__ __aicore__ void linear_decode(GM_ADDR src, GM_ADDR matrix, GM_ADDR dst,
                                                    int64_t rows, int64_t cols, int64_t depth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // GEMV mode keeps one compact left vector in L0A across all output tiles.
    if (depth <= MaxK && depth % 256 == 0 && cols % TileRows == 0) {
        CompactDecode kernel;
        kernel.Run(matrix, src, dst, cols, static_cast<int32_t>(depth));
    } else if (depth > 8192) {
        LinearCube<16, 128, 768, Bf, 64, true> kernel;
        kernel.Run(src, matrix, dst, rows, cols, depth);
    } else {
        LinearCube<16, KANON_TUNE_TILE_N, KANON_TUNE_TILE_K, Bf, 64, true> kernel;
        kernel.Run(src, matrix, dst, rows, cols, depth);
    }
}

// Sweep adjacent M tiles while the full K extent of a weight panel stays
// in B1. Two independent A1 panels and two L0C accumulators allow a new
// tile to start without draining the previous output store.
namespace {
class WeightStrip {
    static constexpr int32_t TileM = 128;
    static constexpr int32_t TileN = 128;
    static constexpr int32_t StepK = 128;
    static constexpr int32_t WeightEvent = 2;
    static_assert(2 * TileM * StepK * sizeof(Bf) <= 64 * 1024);
    static_assert(2 * TileN * StepK * sizeof(Bf) <= 64 * 1024);
    static_assert(2 * TileM * TileN * sizeof(float) <= 128 * 1024);

    TPipe pipe;
    TBuf<TPosition::A1> inputs;
    TBuf<TPosition::B1> weights;
    TBuf<TPosition::A2> leftFragments;
    TBuf<TPosition::B2> rightFragments;
    TBuf<TPosition::CO1> accumulators;
    GlobalTensor<Bf> input, weight, output;
    int64_t rows, cols;
    int32_t depth;
    int32_t phase;
    event_t freeFragment[2];

    __aicore__ inline int32_t ValidRows(int64_t row) const {
        return rows - row < TileM ? static_cast<int32_t>(rows - row) : TileM;
    }

    __aicore__ inline void Pack(LocalTensor<Bf> dst, GlobalTensor<Bf> src,
                                uint16_t count, uint16_t pitch) {
        Nd2NzParams pack(1, count, static_cast<uint16_t>(depth), 0,
                         static_cast<uint16_t>(depth), pitch, 1, 0);
        DataCopy(dst, src, pack);
    }

    __aicore__ inline void StageInput(int64_t row, int32_t slot) {
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        Pack(inputs.Get<Bf>()[slot * TileM * depth], input[row * depth],
             static_cast<uint16_t>(ValidRows(row)), TileM);
        // The first A panel on this strip follows the B panel on MTE2.
        SetFlag<HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ inline void Compute(int64_t row, int64_t col, int32_t validN,
                                  int32_t slot, bool lastInStrip) {
        const int32_t validM = ValidRows(row);
        const int32_t paddedM = (validM + 15) / 16 * 16;
        auto a = inputs.Get<Bf>()[slot * TileM * depth];
        auto b = weights.Get<Bf>();
        auto c = accumulators.Get<float>()[slot * TileM * TileN];
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        for (int32_t k = 0; k < depth; k += StepK) {
            const int32_t active = depth - k < StepK ? depth - k : StepK;
            WaitFlag<HardEvent::M_MTE1>(freeFragment[phase]);
            auto fragA = leftFragments.Get<Bf>()[phase * TileM * StepK];
            auto fragB = rightFragments.Get<Bf>()[phase * TileN * StepK];
            LoadData2DParams loadA;
            loadA.repeatTimes = active / 16;
            loadA.srcStride = TileM / 16;
            for (int32_t i = 0; i < paddedM / 16; ++i) {
                LoadData(fragA[i * active * 16], a[k * TileM + i * 256], loadA);
            }
            LoadData2DParams loadB;
            loadB.repeatTimes = validN * active / 256;
            loadB.srcStride = 1;
            loadB.ifTranspose = false;
            LoadData(fragB, b[k * validN], loadB);
            if (k + active == depth) {
                SetFlag<HardEvent::MTE1_MTE2>(slot);
                if (lastInStrip) SetFlag<HardEvent::MTE1_MTE2>(WeightEvent);
            }
            SetFlag<HardEvent::MTE1_M>(phase);
            WaitFlag<HardEvent::MTE1_M>(phase);
            if (k == 0) WaitFlag<HardEvent::FIX_M>(slot);
            MmadParams product;
            product.m = paddedM;
            product.n = validN;
            product.k = active;
            product.cmatrixInitVal = k == 0;
            Mmad(c, fragA, fragB, product);
            if (paddedM < TileM || validN < TileN) PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(freeFragment[phase]);
            phase ^= 1;
        }
        SetFlag<HardEvent::M_FIX>(slot);
        WaitFlag<HardEvent::M_FIX>(slot);
        FixpipeParamsV220 store;
        store.mSize = validM;
        store.nSize = validN;
        store.srcStride = paddedM;
        store.dstStride = cols;
        store.quantPre = QuantMode_t::F322BF16;
        Fixpipe<Bf, float, CFG_ROW_MAJOR>(output[row * cols + col], c, store);
        SetFlag<HardEvent::FIX_M>(slot);
    }

public:
    static constexpr int32_t RowSpan = TileM;
    static constexpr int32_t MaxDepth = (512 * 1024) / ((2 * TileM + TileN) * sizeof(Bf));

    __aicore__ inline void Run(GM_ADDR src, GM_ADDR matrix, GM_ADDR dst,
                               int64_t m, int64_t n, int64_t k) {
        rows = m;
        cols = n;
        depth = static_cast<int32_t>(k);
        phase = 0;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(src), rows * depth);
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(matrix), cols * depth);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(dst), rows * cols);
        pipe.InitBuffer(inputs, 2 * TileM * depth * sizeof(Bf));
        pipe.InitBuffer(weights, TileN * depth * sizeof(Bf));
        pipe.InitBuffer(leftFragments, 2 * TileM * StepK * sizeof(Bf));
        pipe.InitBuffer(rightFragments, 2 * TileN * StepK * sizeof(Bf));
        pipe.InitBuffer(accumulators, 2 * TileM * TileN * sizeof(float));
        for (int32_t i = 0; i < 2; ++i) {
            freeFragment[i] = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
            SetFlag<HardEvent::M_MTE1>(freeFragment[i]);
            SetFlag<HardEvent::MTE1_MTE2>(i);
            SetFlag<HardEvent::FIX_M>(i);
        }
        SetFlag<HardEvent::MTE1_MTE2>(WeightEvent);

        // Flatten N-major, then assign consecutive ranges. Even the cores
        // straddling an N boundary receive at most one extra output tile.
        const int64_t mTiles = (rows + TileM - 1) / TileM;
        const int64_t nTiles = (cols + TileN - 1) / TileN;
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        const int64_t regular = mTiles * nTiles / cores;
        const int64_t extra = mTiles * nTiles % cores;
        int64_t tile = core * regular + (core < extra ? core : extra);
        const int64_t end = tile + regular + (core < extra ? 1 : 0);
        while (tile < end) {
            const int64_t nTile = tile / mTiles;
            const int64_t col = nTile * TileN;
            const int32_t validN = cols - col < TileN ? static_cast<int32_t>(cols - col) : TileN;
            const int64_t boundary = (nTile + 1) * mTiles;
            const int64_t stop = boundary < end ? boundary : end;
            int64_t row = (tile - nTile * mTiles) * TileM;
            WaitFlag<HardEvent::MTE1_MTE2>(WeightEvent);
            Pack(weights.Get<Bf>(), weight[col * depth], validN, validN);
            StageInput(row, static_cast<int32_t>(tile & 1));
            for (; tile < stop; ++tile, row += TileM) {
                const int32_t slot = static_cast<int32_t>(tile & 1);
                if (tile + 1 < stop) StageInput(row + TileM, slot ^ 1);
                Compute(row, col, validN, slot, tile + 1 == stop);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(WeightEvent);
        for (int32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(i);
            WaitFlag<HardEvent::M_MTE1>(freeFragment[i]);
            WaitFlag<HardEvent::FIX_M>(i);
            pipe.ReleaseEventID<HardEvent::M_MTE1>(freeFragment[i]);
        }
    }
};
}

extern "C" __global__ __aicore__ void linear_dense(GM_ADDR src, GM_ADDR matrix, GM_ADDR dst,
                                                   int64_t rows, int64_t cols, int64_t depth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (rows > WeightStrip::RowSpan && depth <= WeightStrip::MaxDepth) {
        WeightStrip kernel;
        kernel.Run(src, matrix, dst, rows, cols, depth);
    } else {
        LinearCube<128, 128, 256, Bf> kernel;
        kernel.Run(src, matrix, dst, rows, cols, depth);
    }
}

extern "C" __global__ __aicore__ void linear_dense_fp32(GM_ADDR src, GM_ADDR matrix, GM_ADDR dst,
                                                        int64_t rows, int64_t cols, int64_t depth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    LinearCube<128, 128, 128, float> kernel;
    kernel.Run(src, matrix, dst, rows, cols, depth);
}
