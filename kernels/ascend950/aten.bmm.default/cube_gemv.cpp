#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t CompactK = 256;
constexpr int32_t MaxK = 4096;

template<int32_t TileRows, int32_t TileK, int32_t PanelK>
class CubeGemv {
    TPipe pipe;
    TQue<QuePosition::A1, 1> rhsL1;
    TQue<QuePosition::A2, 1> rhsL0;
    TQue<QuePosition::B1, 2> matrixL1;
    TQue<QuePosition::B2, 2> matrixL0;
    TQue<QuePosition::CO1, 2> accumulators;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> rhs;
    GlobalTensor<bfloat16_t> output;
    int32_t width;

    __aicore__ inline LocalTensor<bfloat16_t> CacheRhs(int64_t batch) {
        auto staging = rhsL1.AllocTensor<bfloat16_t>();
        // Initialize the last partially used compact L0A unit in L1.
        // Only the valid K extent is read from GM and consumed by MMAD.
        if (width % CompactK) {
            InitConstValueParams<uint16_t> zeros(1, CompactK / 16, 0, 0);
            auto tail = staging.ReinterpretCast<uint16_t>()[width / CompactK * CompactK];
            Fill(tail, zeros);
            PipeBarrier<PIPE_MTE2>();
        }
        DataCopy(staging, rhs[batch * width], static_cast<uint32_t>(width));
        rhsL1.EnQue(staging);
        auto source = rhsL1.DeQue<bfloat16_t>();
        auto cached = rhsL0.AllocTensor<bfloat16_t>();
        // GEMV mode consumes the dense RHS in compact 256-element L0A units.
        LoadData2DParamsV2 load(0, 0, 1, (width + CompactK - 1) / CompactK, 1, 1, false, 0);
        LoadData(cached, source, load);
        rhsL0.EnQue(cached);
        rhsL1.FreeTensor(source);
        return rhsL0.DeQue<bfloat16_t>();
    }

    __aicore__ inline uint16_t PanelWidth(int32_t start) const {
        return static_cast<uint16_t>(width - start < PanelK ? width - start : PanelK);
    }

    __aicore__ inline void LoadPanel(int64_t base, int32_t start) {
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

    __aicore__ inline void StageFragment(const LocalTensor<bfloat16_t>& panel, int32_t offset, int32_t remaining) {
        const int32_t active = remaining < TileK ? remaining : TileK;
        auto packed = matrixL0.AllocTensor<bfloat16_t>();
        LoadData2DParamsV2 load(0, offset / 16, TileRows / 16, active / 16,
                                 TileRows / 16, TileRows / 16, false, 0);
        LoadData(packed, panel, load);
        matrixL0.EnQue(packed);
    }

    __aicore__ inline void ComputeTile(int64_t rowBase, const LocalTensor<bfloat16_t>& cached, bool more) {
        const int64_t base = rowBase * width;
        auto result = accumulators.AllocTensor<float>();
        for (int32_t start = 0; start < width; start += PanelK) {
            if (start + PanelK < width) LoadPanel(base, start + PanelK);
            else if (more) LoadPanel(base + TileRows * static_cast<int64_t>(width), 0);
            const int32_t panelWidth = PanelWidth(start);
            auto panel = matrixL1.DeQue<bfloat16_t>();
            StageFragment(panel, 0, panelWidth);
            for (int32_t localK = 0; localK < panelWidth; localK += TileK) {
                const int32_t globalK = start + localK;
                const int32_t remaining = panelWidth - localK;
                const uint16_t active = static_cast<uint16_t>(remaining < TileK ? remaining : TileK);
                if (remaining > TileK) {
                    StageFragment(panel, localK + TileK, remaining - TileK);
                }
                auto ready = matrixL0.DeQue<bfloat16_t>();
                MmadParams multiply;
                multiply.m = 1;
                multiply.n = TileRows;
                multiply.k = active;
                multiply.cmatrixInitVal = globalK == 0;
                Mmad(result, cached[globalK], ready, multiply);
                matrixL0.FreeTensor(ready);
            }
            matrixL1.FreeTensor(panel);
        }
        accumulators.EnQue(result);
        auto ready = accumulators.DeQue<float>();
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store(TileRows, 1, 16, TileRows);
        store.quantPre = QuantMode_t::F322BF16;
        Fixpipe(output[rowBase], ready, store);
        accumulators.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                               int64_t batches, int64_t rows, int32_t contraction) {
        width = contraction;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
        pipe.InitBuffer(rhsL1, 1, MaxK * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsL0, 1, MaxK * sizeof(bfloat16_t));
        const int32_t panelCapacity = width > TileK ? PanelK : TileK;
        pipe.InitBuffer(matrixL1, 2, TileRows * panelCapacity * sizeof(bfloat16_t));
        pipe.InitBuffer(matrixL0, 2, TileRows * TileK * sizeof(bfloat16_t));
        pipe.InitBuffer(accumulators, 2, 16 * TileRows * sizeof(float));

        const int64_t tilesPerBatch = rows / TileRows;
        const int64_t tiles = batches * tilesPerBatch;
        const int64_t blocks = GetBlockNum();
        const int64_t block = GetBlockIdx();
        const int64_t regular = tiles / blocks;
        const int64_t extra = tiles % blocks;
        const int64_t begin = block * regular + (block < extra ? block : extra);
        const int64_t end = begin + regular + (block < extra ? 1 : 0);
        // Keep one panel in flight across tile and batch boundaries.
        // Each core owns a contiguous range of complete, aligned row tiles.
        if (begin >= end) return;
        LoadPanel(begin * TileRows * width, 0);
        int64_t tile = begin;
        while (tile < end) {
            const int64_t batch = tile / tilesPerBatch;
            const int64_t nextBatch = (batch + 1) * tilesPerBatch;
            const int64_t stop = nextBatch < end ? nextBatch : end;
            auto cached = CacheRhs(batch);
            for (; tile < stop; ++tile) ComputeTile(tile * TileRows, cached, tile + 1 < end);
            rhsL0.FreeTensor(cached);
        }
    }
};
}

extern "C" __global__ __aicore__ void cube_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                               int64_t batches, int64_t rows, int32_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeGemv<64, 256, 1024> kernel;
    kernel.Run(left, right, result, batches, rows, contraction);
}

// Read twice as many contiguous K elements per row while keeping the same
// L0B and L1 footprints. RHS remains packed in compact 256-element units.
extern "C" __global__ __aicore__ void long_panel_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                                      int64_t batches, int64_t rows, int32_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    CubeGemv<32, 512, 2048> kernel;
    kernel.Run(left, right, result, batches, rows, contraction);
}

// A complete 16-row matrix panel fits in B1. Stage the right vectors
// for all the batches touched by this core before starting the strip.
namespace {
class BatchStrip {
    using BF = bfloat16_t;
    static constexpr int32_t Rows = 16;
    static constexpr int32_t Step = 1024;
    static constexpr int32_t Stages = 3;
    static constexpr int32_t Vectors = 2 * MaxK;
    static constexpr int32_t Group = 8;
    static_assert((Vectors + Stages * Rows * MaxK) * sizeof(BF) <= 512 * 1024);
    static_assert(Vectors * sizeof(BF) <= 64 * 1024);
    static_assert(2 * Rows * Step * sizeof(BF) <= 64 * 1024);
    static_assert(2 * Group * 16 * Rows * sizeof(float) <= 256 * 1024);
    TPipe pipe;
    TQue<QuePosition::A1, 1> vecL1;
    TQue<QuePosition::A2, 1> vecL0;
    TQue<QuePosition::B1, Stages> matL1;
    TQue<QuePosition::B2, 2> matL0;
    TQue<QuePosition::CO1, 2> outL0;
    GlobalTensor<BF> matrix, vectors, output;
    int32_t width, pitch;
    int64_t next, end;

    __aicore__ inline void Prefetch() {
        if (next >= end) return;
        auto panel = matL1.AllocTensor<BF>();
        Nd2NzParams pack(1, Rows, width, 0, width, Rows, 1, 0);
        DataCopy(panel, matrix[next * Rows * width], pack);
        matL1.EnQue(panel);
        ++next;
    }

    __aicore__ inline LocalTensor<BF> CacheVectors(int64_t first, int32_t count) {
        auto staging = vecL1.AllocTensor<BF>();
        const uint32_t span = count * pitch;
        if (pitch == width) {
            DataCopy(staging, vectors[first * width], span);
        } else {
            // Round each L0A start to 512 bytes. Pad only on chip, leaving
            // GM reads at the true vector length even for the final batch.
            auto words = staging.ReinterpretCast<uint16_t>();
            InitConstValueParams<uint16_t> clear(1, span / 16, 0, 0);
            Fill(words, clear);
            PipeBarrier<PIPE_MTE2>();
            for (int32_t i = 0; i < count; ++i) {
                DataCopy(staging[i * pitch], vectors[(first + i) * width],
                         static_cast<uint32_t>(width));
            }
        }
        vecL1.EnQue(staging);
        Prefetch();
        auto source = vecL1.DeQue<BF>();
        auto cache = vecL0.AllocTensor<BF>();
        LoadData2DParamsV2 load(0, 0, 1, span / CompactK, 1, 1, false, 0);
        LoadData(cache, source, load);
        vecL0.EnQue(cache);
        vecL1.FreeTensor(source);
        for (int32_t i = 1; i < Stages; ++i) Prefetch();
        return vecL0.DeQue<BF>();
    }

    __aicore__ inline void StageFragment(const LocalTensor<BF>& panel, int32_t k) {
        const int32_t active = width - k < Step ? width - k : Step;
        auto fragment = matL0.AllocTensor<BF>();
        LoadData2DParamsV2 load(0, k / 16, Rows / 16, active / 16,
                                Rows / 16, Rows / 16, false, 0);
        LoadData(fragment, panel, load);
        matL0.EnQue(fragment);
    }

    __aicore__ inline void Multiply(LocalTensor<float> sum, LocalTensor<BF> x) {
        auto panel = matL1.DeQue<BF>();
        StageFragment(panel, 0);
        for (int32_t k = 0; k < width; k += Step) {
            const int32_t active = width - k < Step ? width - k : Step;
            if (k + Step < width) {
                StageFragment(panel, k + Step);
            } else {
                // The last L1 read is complete before this slot can be
                // reallocated. The corresponding L0B data remains live.
                matL1.FreeTensor(panel);
                Prefetch();
            }
            auto ready = matL0.DeQue<BF>();
            MmadParams mm;
            mm.m = 1;
            mm.n = Rows;
            mm.k = active;
            mm.cmatrixInitVal = k == 0;
            Mmad(sum, x[k], ready, mm);
            matL0.FreeTensor(ready);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                               int64_t batches, int64_t rows, int32_t k) {
        const int64_t perBatch = rows / Rows;
        const int64_t total = batches * perBatch;
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        const int64_t quota = total / cores;
        const int64_t extra = total % cores;
        const int64_t begin = core * quota + (core < extra ? core : extra);
        end = begin + quota + (core < extra ? 1 : 0);
        if (begin >= end) return;
        next = begin;
        width = k;
        pitch = (k + CompactK - 1) / CompactK * CompactK;
        const int64_t first = begin / perBatch;
        const int32_t count = static_cast<int32_t>((end - 1) / perBatch - first + 1);
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(left), batches * rows * width);
        vectors.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(right), batches * width);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ BF*>(result), batches * rows);
        pipe.InitBuffer(vecL1, 1, Vectors * sizeof(BF));
        pipe.InitBuffer(vecL0, 1, Vectors * sizeof(BF));
        pipe.InitBuffer(matL1, Stages, Rows * width * sizeof(BF));
        pipe.InitBuffer(matL0, 2, Rows * Step * sizeof(BF));
        pipe.InitBuffer(outL0, 2, Group * 16 * Rows * sizeof(float));

        auto cache = CacheVectors(first, count);
        int64_t boundary = (first + 1) * perBatch;
        int32_t vectorOffset = 0;
        for (int64_t tile = begin; tile < end; tile += Group) {
            const int32_t size = end - tile < Group ? static_cast<int32_t>(end - tile) : Group;
            auto strip = outL0.AllocTensor<float>();
            for (int32_t i = 0; i < size; ++i) {
                if (tile + i == boundary) {
                    vectorOffset += pitch;
                    boundary += perBatch;
                }
                // Each 1 x 16 result occupies one full NZ fractal in L0C.
                Multiply(strip[i * 16 * Rows], cache[vectorOffset]);
            }
            outL0.EnQue(strip);
            auto ready = outL0.DeQue<float>();
            const uint16_t n = static_cast<uint16_t>(size * Rows);
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store(n, 1, 16, n);
            store.quantPre = QuantMode_t::F322BF16;
            Fixpipe(output[tile * Rows], ready, store);
            outL0.FreeTensor(ready);
        }
        vecL0.FreeTensor(cache);
    }
};
}

extern "C" __global__ __aicore__ void batch_strip_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                                       int64_t batches, int64_t rows, int32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    BatchStrip kernel;
    kernel.Run(left, right, result, batches, rows, width);
}

namespace {
using SlabBF = bfloat16_t;
constexpr uint32_t slabRows = 128;
constexpr uint32_t slabWidth = 512;
constexpr uint32_t slabElements = slabRows * slabWidth;
constexpr uint32_t slabSlots = 3;
constexpr uint32_t cacheElements = 32768;
constexpr uint32_t dotRows = 64;
constexpr uint32_t dotDepth = 256;
constexpr uint32_t fragmentElements = dotRows * dotDepth;
constexpr uint32_t stripeRows = 2048;
static_assert((slabSlots * slabElements + cacheElements) * sizeof(SlabBF) <= 524288);
static_assert(2 * fragmentElements * sizeof(SlabBF) <= 65536);
static_assert(cacheElements * sizeof(SlabBF) <= 65536);
static_assert((stripeRows / 64 + 1) * slabWidth <= cacheElements);
static_assert(stripeRows * 16 * sizeof(float) <= 262144);

__aicore__ inline uint32_t SlabSize(uint32_t remaining) {
    return remaining < slabRows ? remaining : slabRows;
}

__aicore__ inline void ReadSlab(LocalTensor<SlabBF> data, GlobalTensor<SlabBF> matrix,
                                uint32_t slot, uint32_t row, uint32_t count, uint32_t k) {
    const uint32_t size = SlabSize(count - row);
    Nd2NzParams layout(1, size, k, 0, k, size, 1, 0);
    DataCopy(data[slot * slabElements], matrix[row * k], layout);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}
}

// One contiguous stripe per core. Input slabs may cross batch boundaries.
// Split them in L1 at the actual vector boundaries, keeping the same
// 256-term FP32 accumulation order for each 1-by-N product.
extern "C" __global__ __aicore__ void batch_slab_gather(
        GM_ADDR lhs, GM_ADDR rhs, GM_ADDR result, uint32_t batchRows,
        uint32_t width, uint32_t quota, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    const uint32_t core = GetBlockIdx();
    const uint32_t first = (core * quota + (core < extra ? core : extra)) * 16;
    const uint32_t count = (quota + (core < extra)) * 16;
    const uint32_t firstBatch = first / batchRows;
    const uint32_t lastBatch = (first + count - 1) / batchRows;
    const uint32_t vectorElements = (lastBatch - firstBatch + 1) * width;

    LocalTensor<SlabBF> vectors(TPosition::A1, 0, cacheElements);
    LocalTensor<SlabBF> slabs(TPosition::B1, cacheElements * sizeof(SlabBF), slabSlots * slabElements);
    LocalTensor<SlabBF> cached(TPosition::A2, 0, cacheElements);
    LocalTensor<SlabBF> pair(TPosition::B2, 0, 2 * fragmentElements);
    LocalTensor<float> sums(TPosition::CO1, 0, stripeRows * 16);
    GlobalTensor<SlabBF> matrix, right, output;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ SlabBF*>(lhs) + first * width);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ SlabBF*>(rhs) + firstBatch * width);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ SlabBF*>(result) + first);

    DataCopy(vectors, right, vectorElements);
    SetFlag<HardEvent::MTE2_MTE1>(slabSlots);
#pragma unroll
    for (uint32_t slot = 0; slot < slabSlots; ++slot) {
        if (slot * slabRows < count) ReadSlab(slabs, matrix, slot, slot * slabRows, count, width);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(slabSlots);
    LoadData2DParamsV2 rhsLayout(0, 0, 1, vectorElements / dotDepth, 1, 1, false, 0);
    LoadData(cached, vectors, rhsLayout);
    uint32_t boundary = (firstBatch + 1) * batchRows - first;
    uint32_t vectorOffset = 0;
    uint32_t issued = 0;
    for (uint32_t base = 0; base < count; base += slabRows) {
        const uint32_t slot = (base / slabRows) % slabSlots;
        const uint32_t span = SlabSize(count - base);
        const uint32_t next = base + slabSlots * slabRows;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        for (uint32_t pos = 0; pos < span;) {
            const uint32_t row = base + pos;
            if (row == boundary) {
                boundary += batchRows;
                vectorOffset += width;
            }
            const uint32_t limit = boundary - row < span - pos ? boundary - row : span - pos;
            const uint32_t tile = limit < dotRows ? limit : dotRows;
            for (uint32_t k = 0; k < width; k += dotDepth) {
                const uint32_t lane = issued & 1;
                if (issued >= 2) WaitFlag<HardEvent::M_MTE1>(lane);
                auto fragment = pair[lane * fragmentElements];
                LoadData2DParamsV2 load(pos / 16, k / 16, tile / 16, dotDepth / 16,
                                        span / 16, tile / 16, false, 0);
                LoadData(fragment, slabs[slot * slabElements], load);
                SetFlag<HardEvent::MTE1_M>(lane);
                // Once the last reader has retired, MTE2 can refill the
                // L1 slot while Cube still consumes its L0B fragment.
                if (pos + tile == span && k + dotDepth == width && next < count) {
                    SetFlag<HardEvent::MTE1_MTE2>(slot);
                    WaitFlag<HardEvent::MTE1_MTE2>(slot);
                    ReadSlab(slabs, matrix, slot, next, count, width);
                }
                WaitFlag<HardEvent::MTE1_M>(lane);
                MmadParams mm;
                mm.m = 1;
                mm.n = tile;
                mm.k = dotDepth;
                mm.cmatrixInitVal = k == 0;
                Mmad(sums[row * 16], cached[vectorOffset + k], fragment, mm);
                SetFlag<HardEvent::M_MTE1>(lane);
                ++issued;
            }
            pos += tile;
        }
    }
    SetFlag<HardEvent::M_FIX>(0);
    // Every admitted stripe contains at least three 128-row slabs in
    // part or in full. Both L0B lanes have a pending release.
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> store(count, 1, 16, count);
    store.quantPre = QuantMode_t::F322BF16;
    Fixpipe(output, sums, store);
}
