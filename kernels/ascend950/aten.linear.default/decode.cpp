#include "kernel_operator.h"

#define KANON_TUNE_TILE_K 1024
#define KANON_TUNE_ROWS 8

using namespace AscendC;

namespace {
constexpr int32_t TileK = KANON_TUNE_TILE_K;
constexpr int32_t CachedTileK = 4096;
constexpr int32_t StreamLimit = (203136 - 1024) / (17 * sizeof(bfloat16_t));
constexpr int32_t Rows = KANON_TUNE_ROWS;
constexpr int32_t CacheElements = 32768;
constexpr int32_t CachedPanels = (CacheElements + CachedTileK - 1) / CachedTileK;
constexpr int32_t CachedScratch = (CachedPanels * 8 + 64) * sizeof(float);
static_assert((CacheElements + 2 * Rows * CachedTileK + 16) * sizeof(bfloat16_t) +
              CachedScratch + 16 * sizeof(float) <= 203161);
static_assert(TileK > 0 && TileK <= 1024 && TileK % 64 == 0);
static_assert(Rows > 0 && Rows <= 8 && 16 % Rows == 0);

constexpr Reg::CastTrait WidenBF16 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <int32_t ValidRows, int32_t PanelK>
__simd_vf__ inline void DotPanel(__ubuf__ float* partial, __ubuf__ bfloat16_t* activation,
                                 __ubuf__ bfloat16_t* panel, uint16_t slices, int32_t stride = PanelK,
                                 int32_t activeRows = ValidRows) {
    Reg::RegTensor<float> sums[ValidRows];
    Reg::MaskReg full = Reg::CreateMask<float>();
#pragma unroll
    for (int32_t lane = 0; lane < ValidRows; ++lane) {
        Reg::Duplicate(sums[lane], 0.0f, full);
    }
    for (uint16_t slice = 0; slice < slices; ++slice) {
        Reg::RegTensor<bfloat16_t> activationBF16;
        Reg::RegTensor<float> activationFP32;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(activationBF16, activation + slice * 64);
        Reg::Cast<float, bfloat16_t, WidenBF16>(activationFP32, activationBF16, full);
#pragma unroll
        for (int32_t lane = 0; lane < ValidRows; ++lane) {
            Reg::RegTensor<bfloat16_t> weightBF16;
            Reg::RegTensor<float> weightFP32;
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
                weightBF16, panel + (lane < activeRows ? lane : 0) * stride + slice * 64);
            Reg::Cast<float, bfloat16_t, WidenBF16>(weightFP32, weightBF16, full);
            Reg::MulAddDst(sums[lane], activationFP32, weightFP32, full);
        }
    }
    Reg::UnalignReg storeState;
#pragma unroll
    for (int32_t lane = 0; lane < ValidRows; ++lane) {
        Reg::RegTensor<float> reduced;
        Reg::Reduce<Reg::ReduceType::SUM>(reduced, sums[lane], full);
        Reg::StoreUnAlign(partial, reduced, storeState, 1);
    }
    Reg::StoreUnAlignPost(partial, storeState, 0);
}

__simd_vf__ inline void FinishPanels(__ubuf__ float* destination, __ubuf__ float* partials,
                                     uint16_t panels, uint32_t rows, uint32_t pitch = 8) {
    Reg::MaskReg valid = Reg::UpdateMask<float>(rows);
    Reg::RegTensor<float> total, current;
    Reg::LoadAlign(total, partials);
    for (uint16_t panelIndex = 1; panelIndex < panels; ++panelIndex) {
        Reg::LoadAlign(current, partials + panelIndex * pitch);
        Reg::Add(total, total, current, valid);
    }
    Reg::StoreAlign(destination, total, valid);
}

class DecodeLinear {
    TQue<QuePosition::VECIN, 1> activationQueue;
    TQue<QuePosition::VECIN, 2> weightQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> activationFloat, products, accumulators, scratch, result;
    GlobalTensor<bfloat16_t> input, weight, output;
    int64_t width;

    __aicore__ inline void StreamLoad(int64_t row) {
        auto panel = weightQueue.AllocTensor<bfloat16_t>();
        DataCopy(panel, weight[row * width], static_cast<uint32_t>(8 * width));
        weightQueue.EnQue(panel);
    }

    __aicore__ inline void StreamRows(int64_t first, int64_t end, LocalTensor<bfloat16_t> cached) {
        auto activation = reinterpret_cast<__ubuf__ bfloat16_t*>(cached.GetPhyAddr());
        auto reduced = reinterpret_cast<__ubuf__ float*>(result.Get<float>().GetPhyAddr());
        auto partials = reinterpret_cast<__ubuf__ float*>(scratch.Get<float>().GetPhyAddr());
        if (first >= end) return;
        StreamLoad(first);
        for (int64_t row = first; row < end; row += 8) {
            if (row + 8 < end) StreamLoad(row + 8);
            auto panel = weightQueue.DeQue<bfloat16_t>();
            auto weights = reinterpret_cast<__ubuf__ bfloat16_t*>(panel.GetPhyAddr());
            int32_t dest = row % 16;
            if (width <= CachedTileK) {
                DotPanel<8, CachedTileK>(reduced + dest, activation, weights, width / 64, width);
            } else {
                DotPanel<8, CachedTileK>(partials, activation, weights, CachedTileK / 64, width);
                DotPanel<8, CachedTileK>(partials + 8, activation + CachedTileK, weights + CachedTileK,
                                         (width - CachedTileK) / 64, width);
                PipeBarrier<PIPE_V>();
                FinishPanels(reduced + dest, partials, 2, 8);
            }
            weightQueue.FreeTensor(panel);
            if (dest != 0) {
                PipeBarrier<PIPE_V>();
                auto packed = outputQueue.AllocTensor<bfloat16_t>();
                Cast(packed, result.Get<float>(), RoundMode::CAST_RINT, 16);
                outputQueue.EnQue(packed);
                auto ready = outputQueue.DeQue<bfloat16_t>();
                DataCopy(output[row - 8], ready, 16);
                outputQueue.FreeTensor(ready);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadActivation(int64_t offset, int32_t count) {
        auto local = activationQueue.AllocTensor<bfloat16_t>();
        DataCopy(local, input[offset], static_cast<uint32_t>(count));
        activationQueue.EnQue(local);
    }

    template <int32_t PanelK = TileK>
    __aicore__ inline void LoadPanel(int64_t row, int64_t offset, int32_t rows) {
        auto panel = weightQueue.AllocTensor<bfloat16_t>();
        int32_t count = width - offset < PanelK ? width - offset : PanelK;
        int64_t gap = (width - count) / 16;
        if (gap <= 65535) {
            DataCopyParams params(static_cast<uint16_t>(rows), static_cast<uint16_t>(count / 16),
                                  static_cast<uint16_t>(gap), static_cast<uint16_t>((PanelK - count) / 16));
            DataCopy(panel, weight[row * width + offset], params);
        } else {
            for (int32_t lane = 0; lane < rows; ++lane) {
                DataCopy(panel[lane * PanelK], weight[(row + lane) * width + offset],
                         static_cast<uint32_t>(count));
            }
        }
        weightQueue.EnQue(panel);
    }

    template <int32_t PanelK>
    __aicore__ inline void ComputeCachedRows(int64_t row, int32_t rows, int32_t destination,
                                             LocalTensor<bfloat16_t> cached) {
        auto partials = reinterpret_cast<__ubuf__ float*>(scratch.Get<float>().GetPhyAddr());
        auto activation = reinterpret_cast<__ubuf__ bfloat16_t*>(cached.GetPhyAddr());
        auto reduced = reinterpret_cast<__ubuf__ float*>(result.Get<float>().GetPhyAddr());
        uint16_t panels = 0;
        LoadPanel<PanelK>(row, 0, rows);
        for (int32_t offset = 0; offset < width; offset += PanelK) {
            int32_t count = width - offset < PanelK ? width - offset : PanelK;
            if (offset + PanelK < width) {
                LoadPanel<PanelK>(row, offset + PanelK, rows);
            }
            auto panel = weightQueue.DeQue<bfloat16_t>();
            DotPanel<Rows, PanelK>(partials + panels * 8, activation + offset,
                                   reinterpret_cast<__ubuf__ bfloat16_t*>(panel.GetPhyAddr()),
                                   count / 64, PanelK, rows);
            weightQueue.FreeTensor(panel);
            ++panels;
        }
        PipeBarrier<PIPE_V>();
        FinishPanels(reduced + destination, partials, panels, rows);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeRows(int64_t row, int32_t rows, int32_t destination,
                                      LocalTensor<bfloat16_t> cached) {
        if (width <= CacheElements && width % 64 == 0) {
            if (width >= CachedTileK) {
                ComputeCachedRows<CachedTileK>(row, rows, destination, cached);
            } else {
                ComputeCachedRows<TileK>(row, rows, destination, cached);
            }
            return;
        }
        auto sums = accumulators.Get<float>();
        auto xFloat = activationFloat.Get<float>();
        auto panelFloat = products.Get<float>();
        auto reduced = result.Get<float>();
        auto temporary = scratch.Get<float>();
        LoadPanel(row, 0, rows);
        Duplicate(sums, 0.0f, rows * TileK);
        for (int64_t offset = 0; offset < width; offset += TileK) {
            int32_t count = width - offset < TileK ? width - offset : TileK;
            if (offset + TileK < width) {
                LoadPanel(row, offset + TileK, rows);
            }
            if (width <= CacheElements) {
                Cast(xFloat, cached[offset], RoundMode::CAST_NONE, count);
            } else {
                LoadActivation(offset, count);
                auto chunk = activationQueue.DeQue<bfloat16_t>();
                Cast(xFloat, chunk, RoundMode::CAST_NONE, count);
                activationQueue.FreeTensor(chunk);
            }
            auto panel = weightQueue.DeQue<bfloat16_t>();
            if (count == TileK) {
                Cast(panelFloat, panel, RoundMode::CAST_NONE, rows * TileK);
            } else {
                for (int32_t lane = 0; lane < rows; ++lane) {
                    int32_t base = lane * TileK;
                    Cast(panelFloat[base], panel[base], RoundMode::CAST_NONE, count);
                    Duplicate(panelFloat[base + count], 0.0f, TileK - count);
                }
            }
            weightQueue.FreeTensor(panel);
            PipeBarrier<PIPE_V>();
            for (int32_t lane = 0; lane < rows; ++lane) {
                int32_t base = lane * TileK;
                Mul(panelFloat[base], panelFloat[base], xFloat, count);
            }
            PipeBarrier<PIPE_V>();
            Add(sums, sums, panelFloat, rows * TileK);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t lane = 0; lane < rows; ++lane) {
            ReduceSum(reduced[destination + lane], sums[lane * TileK], temporary, TileK);
            PipeBarrier<PIPE_V>();
        }
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR outputPtr,
                              int64_t columns, int64_t contraction) {
        width = contraction;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputPtr));
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weightPtr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputPtr));
        constexpr int64_t l2Elements = (128LL << 20) / sizeof(bfloat16_t);
        if (columns > l2Elements / width) {
            weight.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        } else {
            weight.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        const bool registerPath = width <= CacheElements && width % 64 == 0;
        const bool widePanel = registerPath && width >= CachedTileK;
        const bool streamRows = widePanel && width <= StreamLimit && columns % 16 == 0;
        pipe.InitBuffer(activationQueue, 1, (streamRows ? width : CacheElements) * sizeof(bfloat16_t));
        pipe.InitBuffer(weightQueue, 2, (streamRows ? 8 * width : Rows * (widePanel ? CachedTileK : TileK)) * sizeof(bfloat16_t));
        if (registerPath) {
            constexpr int32_t SmallPanels = (CachedTileK + TileK - 1) / TileK;
            constexpr int32_t SmallScratch = (SmallPanels * 8 + 64) * sizeof(float);
            pipe.InitBuffer(scratch, widePanel ? CachedScratch : SmallScratch);
        } else {
            pipe.InitBuffer(activationFloat, TileK * sizeof(float));
            pipe.InitBuffer(products, Rows * TileK * sizeof(float));
            pipe.InitBuffer(accumulators, Rows * TileK * sizeof(float));
            pipe.InitBuffer(scratch, TileK * sizeof(float));
        }
        pipe.InitBuffer(result, 16 * sizeof(float));
        pipe.InitBuffer(outputQueue, 1, 16 * sizeof(bfloat16_t));
        int64_t groups = (columns + 15) / 16;
        int64_t core = GetBlockIdx();
        int64_t cores = GetBlockNum();
        int64_t first = groups / cores * core + (core < groups % cores ? core : groups % cores);
        int64_t end = first + groups / cores + (core < groups % cores);
        LocalTensor<bfloat16_t> cached;
        if (width <= CacheElements) {
            LoadActivation(0, static_cast<int32_t>(width));
            cached = activationQueue.DeQue<bfloat16_t>();
        }
        if (streamRows) {
            StreamRows(first * 16, end * 16, cached);
            activationQueue.FreeTensor(cached);
            return;
        }
        for (int64_t group = first; group < end; ++group) {
            int64_t row = group * 16;
            int32_t valid = columns - row < 16 ? columns - row : 16;
            if (valid < 16) {
                Duplicate(result.Get<float>(), 0.0f, 16);
                PipeBarrier<PIPE_V>();
            }
            for (int32_t start = 0; start < valid; start += Rows) {
                int32_t rows = valid - start < Rows ? valid - start : Rows;
                ComputeRows(row + start, rows, start, cached);
            }
            auto packed = outputQueue.AllocTensor<bfloat16_t>();
            Cast(packed, result.Get<float>(), RoundMode::CAST_RINT, 16);
            outputQueue.EnQue(packed);
            auto ready = outputQueue.DeQue<bfloat16_t>();
            if (valid == 16) {
                DataCopy(output[row], ready, 16);
            } else {
                DataCopyPad(output[row], ready, DataCopyExtParams(1, valid * 2, 0, 0, 0));
            }
            outputQueue.FreeTensor(ready);
        }
        if (width <= CacheElements) {
            activationQueue.FreeTensor(cached);
        }
    }
};
}

extern "C" __global__ __aicore__ void linear_decode(GM_ADDR input, GM_ADDR weight, GM_ADDR output,
                                                  int64_t columns, int64_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    DecodeLinear kernel;
    kernel.Run(pipe, input, weight, output, columns, contraction);
}

// AIV GEMV. Retain x, stage complete groups of output rows in a ring,
// perform one reduction per row, then cast the entire output stripe.
extern "C" __global__ __aicore__ void row_stream(GM_ADDR a, GM_ADDR w, GM_ADDR y,
                                               uint32_t width, uint32_t quota, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t lanes = 8;
    constexpr uint32_t depth = 2;
    constexpr uint32_t stride = 5760;
    constexpr uint32_t cap = 1024;
    constexpr uint32_t weights = lanes * stride;
    constexpr uint32_t scratchOffset = 2 * (depth * weights + stride);
    static_assert(scratchOffset + 6 * cap <= 203136);
    LocalTensor<bfloat16_t> panel(TPosition::VECIN, 0, depth * weights);
    LocalTensor<bfloat16_t> x(TPosition::VECIN, 2 * depth * weights, stride);
    LocalTensor<float> sums(TPosition::VECCALC, scratchOffset, cap);
    LocalTensor<bfloat16_t> output(TPosition::VECOUT, scratchOffset + cap * 4, cap);
    const uint32_t core = GetBlockIdx();
    const uint32_t first = (core * quota + (core < extra ? core : extra)) * 16;
    const uint32_t count = (quota + (core < extra)) * 16;
    GlobalTensor<bfloat16_t> input, matrix, dest;
    input.SetGlobalBuffer((__gm__ bfloat16_t*)a);
    matrix.SetGlobalBuffer((__gm__ bfloat16_t*)w + uint64_t(first) * width);
    dest.SetGlobalBuffer((__gm__ bfloat16_t*)y + first);
    if (uint64_t(quota * GetBlockNum() + extra) * 16 * width > (128ULL<<19))
        matrix.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    else matrix.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint32_t jobs = count / lanes;
    const uint32_t chunk = lanes * width;
    DataCopy(x, input, width);
    #pragma unroll
    for (uint32_t slot = 0; slot < depth; ++slot) {
        if (slot < jobs) {
            DataCopy(panel[slot * weights], matrix[slot * chunk], chunk);
            SetFlag<HardEvent::MTE2_V>(slot);
        }
    }
    auto act = (__ubuf__ bfloat16_t*)x.GetPhyAddr();
    auto bank = (__ubuf__ bfloat16_t*)panel.GetPhyAddr();
    auto out = (__ubuf__ float*)sums.GetPhyAddr();
    for (uint32_t job = 0; job < jobs; ++job) {
        uint32_t slot = job % depth;
        WaitFlag<HardEvent::MTE2_V>(slot);
        DotPanel<lanes, stride>(out + job * lanes, act, bank + slot * weights, width / 64, width);
        if (job + depth < jobs) {
            SetFlag<HardEvent::V_MTE2>(slot);
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(panel[slot * weights], matrix[(job + depth) * chunk], chunk);
            SetFlag<HardEvent::MTE2_V>(slot);
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(output, sums, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dest, output, count);
}

// Stream weight panels across row groups without draining the pipeline
// between adjacent outputs. Reload the input once per core, accumulate in FP32.
extern "C" __global__ __aicore__ void deep_rows(GM_ADDR a, GM_ADDR w, GM_ADDR y,
    uint32_t width, uint32_t quota, uint32_t extra, uint32_t panelDepth, uint32_t panels) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t group = 8;
    constexpr uint32_t kmax = 2752;
    constexpr uint32_t slotSize = kmax * group;
    constexpr uint32_t depth = 3;
    constexpr uint32_t sumOffset = depth * slotSize * 2 + 65536;
    constexpr uint32_t cap = 512;
    constexpr uint32_t mergeRows = 32;
    constexpr uint32_t maxPanels = (32768 + kmax - 1) / kmax;
    constexpr uint32_t pieceCount = mergeRows * maxPanels + 64;
    constexpr uint32_t accumOffset = sumOffset + pieceCount * sizeof(float);
    static_assert(mergeRows % group == 0 && mergeRows <= 64);
    static_assert(accumOffset + cap * 6 <= 203136);
    LocalTensor<bfloat16_t> workspace(TPosition::VECIN, 0, slotSize * depth);
    LocalTensor<bfloat16_t> vec(TPosition::VECIN, depth * slotSize * 2, 32768);
    LocalTensor<float> pieces(TPosition::VECCALC, sumOffset, pieceCount);
    LocalTensor<float> accum(TPosition::VECCALC, accumOffset, cap);
    LocalTensor<bfloat16_t> converted(TPosition::VECOUT, accumOffset+4*cap, cap);
    const uint32_t core = GetBlockIdx();
    const uint32_t first = (core * quota + (core < extra ? core : extra)) * 8;
    const uint32_t count = (quota + (core < extra)) * 8;
    GlobalTensor<bfloat16_t> x, weight, dst;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)a);
    weight.SetGlobalBuffer((__gm__ bfloat16_t*)w+uint64_t(first)*width);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)y+first);
    weight.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(vec,x,width);
    auto input = (__ubuf__ bfloat16_t*)vec.GetPhyAddr();
    auto bank = (__ubuf__ bfloat16_t*)workspace.GetPhyAddr();
    auto partial = (__ubuf__ float*)pieces.GetPhyAddr();
    auto sums = (__ubuf__ float*)accum.GetPhyAddr();
    const uint32_t groups = count / group;
    const uint32_t jobs = groups * panels;
    uint32_t srcGroup = 0, srcPos = 0, col = 0, row = 0, pos = 0;
    for (uint32_t i = 0; i < jobs + depth - 1; ++i) {
        if (i < jobs) {
            const uint32_t slot = i % depth;
            if (i >= depth) WaitFlag<HardEvent::V_MTE2>(slot);
            const uint32_t k = width - srcPos < panelDepth ? width - srcPos : panelDepth;
            const DataCopyParams layout(group,static_cast<uint16_t>(k/16),
                  static_cast<uint16_t>((width-k)/16),static_cast<uint16_t>((kmax-k)/16));
            DataCopy(workspace[slot*slotSize], weight[srcGroup*width + srcPos],layout);
            SetFlag<HardEvent::MTE2_V>(slot);
            srcPos += panelDepth;
            if (srcPos>=width) {srcGroup += group; srcPos=0;}
        }
        if (i+1>=depth) {
            const uint32_t job = i+1-depth;
            const uint32_t slot = job % depth;
            WaitFlag<HardEvent::MTE2_V>(slot);
            const uint32_t k = width-pos<panelDepth ? width-pos : panelDepth;
            const uint32_t laneBase = row % mergeRows;
            DotPanel<group,kmax>(partial+col*mergeRows+laneBase,input+pos,
                                 bank+slot*slotSize,k/64,kmax);
            if (job+depth<jobs) SetFlag<HardEvent::V_MTE2>(slot);
            pos+=panelDepth;
            ++col;
            if (col==panels) {
                const uint32_t valid = laneBase + group;
                if (valid == mergeRows || row + group == count) {
                    PipeBarrier<PIPE_V>();
                    FinishPanels(sums + row - laneBase, partial, panels, valid, mergeRows);
                    PipeBarrier<PIPE_V>();
                }
                pos=0;
                col=0;
                row+=group;
            }
        }
    }
    PipeBarrier<PIPE_V>();
    Cast(converted,accum,RoundMode::CAST_RINT,count);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyPad(dst,converted,DataCopyExtParams(1,count * 2,0,0,0));
}
