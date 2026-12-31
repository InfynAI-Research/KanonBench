#include "kernel_operator.h"
using namespace AscendC;

template<class T, int Capacity, bool negative>
class SigmoidTile {
public:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<T> src, dst;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y) {
        src.SetGlobalBuffer((__gm__ T*)x);
        dst.SetGlobalBuffer((__gm__ T*)y);
        pipe.InitBuffer(input, 2, Capacity * sizeof(T));
        pipe.InitBuffer(output, 2, Capacity * sizeof(T));
        pipe.InitBuffer(scratch, (2 * Capacity + 64) * sizeof(float));
        auto constants = scratch.Get<float>();
        Duplicate(constants[Capacity + 64], 1.0f, Capacity);
    }
    __aicore__ inline void Prefetch(uint32_t offset, uint32_t count) {
        DataCopyExtParams bytes{1, uint32_t(count * sizeof(T)), 0, 0, 0};
        LocalTensor<T> in = input.template AllocTensor<T>();
        DataCopyPad(in, src[offset], bytes, DataCopyPadExtParams<T>{false, 0, 0, 0});
        input.EnQue(in);
    }
    __aicore__ inline void Run(uint32_t offset, uint32_t count) {
        DataCopyExtParams bytes{1, uint32_t(count * sizeof(T)), 0, 0, 0};
        auto in = input.template DeQue<T>();
        auto work = scratch.Get<float>();
        auto ones = work[Capacity + 64];
        if constexpr (sizeof(T) == 2) {
            Cast(work, in, RoundMode::CAST_NONE, count);
            if constexpr (!negative) {
                PipeBarrier<PIPE_V>();
                Muls(work, work, -1.f, count);
            }
            PipeBarrier<PIPE_V>();
            Exp(work, work, count);
        } else if constexpr (negative) {
            Exp(work, in, count);
        } else {
            Muls(work, in, -1.f, count);
            PipeBarrier<PIPE_V>();
            Exp(work, work, count);
        }
        PipeBarrier<PIPE_V>();
        Adds(work, work, 1.f, count);
        PipeBarrier<PIPE_V>();
        auto out = output.template AllocTensor<T>();
        if constexpr (sizeof(T) == 2) {
            Div(work, ones, work, count);
            PipeBarrier<PIPE_V>();
            Cast(out, work, RoundMode::CAST_RINT, count);
        } else {
            Div(out, ones, work, count);
        }
        PipeBarrier<PIPE_V>();
        input.FreeTensor(in);
        output.EnQue(out);
        out = output.template DeQue<T>();
        DataCopyPad(dst[offset], out, bytes);
        output.FreeTensor(out);
    }
};

// Shift the numerator by a vector relative to the denominator.
template<class T, bool negative = false>
__aicore__ inline void Stream(GM_ADDR x, GM_ADDR y, uint32_t n) {
    constexpr uint32_t tile = sizeof(T) == 2 ? 8192 : 4096;
    static_assert(tile * (4 * sizeof(T) + 2 * sizeof(float)) + 256 <= 192 * 1024);
    const uint32_t cores = GetBlockNum();
    const uint32_t id = GetBlockIdx();
    const uint32_t units = (n + 255u) / 256u;
    const uint32_t base = units / cores;
    const uint32_t extra = units % cores;
    uint32_t pos = (base * id + (id < extra ? id : extra)) * 256u;
    if (pos >= n) return;
    const uint32_t span = (base + (id < extra ? 1u : 0u)) * 256u;
    uint32_t left = n - pos < span ? n - pos : span;
    SigmoidTile<T, tile, negative> pipe;
    pipe.Init(x, y);
    pipe.Prefetch(pos, left < tile ? left : tile);
    while (left > tile) {
        const uint32_t remaining = left - tile;
        pipe.Prefetch(pos + tile, remaining < tile ? remaining : tile);
        pipe.Run(pos, tile);
        pos += tile;
        left = remaining;
    }
    pipe.Run(pos, left);
}

template<class T, uint32_t Capacity, bool tiled, bool alignedShort = false>
__aicore__ inline void ShortTile(GM_ADDR x, GM_ADDR y, uint32_t count, uint64_t active = 0) {
    constexpr bool single = !tiled && Capacity == 64;
    constexpr uint32_t inputBytes = Capacity * sizeof(T);
    constexpr uint32_t workBytes = Capacity * sizeof(float);
    const uint32_t offset = tiled ? GetBlockIdx() * Capacity : 0;
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer((__gm__ T*)x + offset, count);
    dst.SetGlobalBuffer((__gm__ T*)y + offset, count);
    // On NPU 2201 each 64 KiB slab has a separate physical bank set.
    // A 256-byte offset rotates a full FP32 repeat by eight bank groups.
    constexpr uint32_t slab = 64 * 1024;
    constexpr uint32_t phase = 8 * 32;
    constexpr uint32_t srcBase = sizeof(T) == 2 ? 0 : phase;
    constexpr uint32_t numeratorBase = 8 * 1024 + phase;
    constexpr uint32_t dstBase = 16 * 1024;
    static_assert(srcBase + inputBytes <= numeratorBase && numeratorBase + workBytes <= dstBase);
    static_assert(dstBase + inputBytes <= slab && phase + workBytes <= slab);
    LocalTensor<T> in(TPosition::VECIN, srcBase, Capacity);
    LocalTensor<float> ones(TPosition::VECCALC, numeratorBase, Capacity);
    LocalTensor<T> out(TPosition::VECOUT, dstBase, Capacity);
    LocalTensor<float> work(TPosition::VECCALC, slab + phase, Capacity);
    LocalTensor<float> alternate(TPosition::VECCALC, 2 * slab, Capacity);
    DataCopyExtParams bytes{1, uint32_t(count * sizeof(T)), 0, 0, 0};
    const DataCopyParams blocks{1, static_cast<uint16_t>(count * sizeof(T) / 32u), 0, 0};
    if constexpr (tiled) DataCopy(in, src, Capacity);
    else if constexpr (alignedShort) DataCopy(in, src, blocks);
    else DataCopyPad(in, src, bytes, DataCopyPadExtParams<T>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (single) {
        SetMaskNorm();
        SetVectorMask<float>(0, active);
    } else {
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(0, count);
    }
    UnaryRepeatParams unary{1, 1, 8, 8};
    Duplicate<float, false>(ones, 1.f, MASK_PLACEHOLDER, 1, 1, 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (sizeof(T) == 2) {
        Cast<float, T, false>(work, in, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, {1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        Muls<float, false>(alternate, work, -1.f, MASK_PLACEHOLDER, 1, unary);
    } else {
        Muls<float, false>(alternate, in, -1.f, MASK_PLACEHOLDER, 1, unary);
    }
    PipeBarrier<PIPE_V>();
    Exp<float, false>(work, alternate, MASK_PLACEHOLDER, 1, unary);
    PipeBarrier<PIPE_V>();
    Adds<float, false>(alternate, work, 1.f, MASK_PLACEHOLDER, 1, unary);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == 2) {
        Div<float, false>(work, ones, alternate, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        Cast<T, float, false>(out, work, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 1, {1, 1, 4, 8});
    } else {
        Div<float, false>(out, ones, alternate, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (!single) SetMaskNorm();
    ResetMask();
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (tiled) DataCopy(dst, out, Capacity);
    else if constexpr (alignedShort) DataCopy(dst, out, blocks);
    else DataCopyPad(dst, out, bytes);
}

// One BF16 scalar. Prepare both FP32 operands on the scalar pipe
// and publish them together. Only bit zero of the mask is active.
extern "C" __global__ __aicore__ void sig_scalar_lane(GM_ADDR x, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t line = 32;
    LocalTensor<uint32_t> bits(TPosition::VECIN, 0, line / sizeof(float));
    LocalTensor<float> ones(TPosition::VECCALC, line, line / sizeof(float));
    LocalTensor<bfloat16_t> out(TPosition::VECOUT, 2 * line, line / sizeof(bfloat16_t));
    const uint32_t raw = ReadGmBypassDCache<uint16_t>(reinterpret_cast<__gm__ uint16_t*>(x));
    ones.SetValue(0, 1.0f);
    bits.SetValue(0, (raw << 16) ^ 0x80000000u);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    SetMaskNorm();
    SetVectorMask<float>(0, uint64_t{1});
    auto values = bits.ReinterpretCast<float>();
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Exp<float, false>(values, values, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Adds<float, false>(values, values, 1.f, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Div<float, false>(values, ones, values, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Cast<bfloat16_t, float, false>(out, values, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 1, {1, 1, 4, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ResetMask();
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y), 1);
    const DataCopyExtParams bytes{1, sizeof(bfloat16_t), 0, 0, 0};
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, out, bytes);
}

// One 32-byte FP32 work line. BF16 is the high half of FP32, so
// expansion and sign inversion can share one scalar integer operation chain.
extern "C" __global__ __aicore__ void sig_widen(GM_ADDR x, GM_ADDR y, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 32 / sizeof(float);
    LocalTensor<uint32_t> bits(TPosition::VECIN, 0, capacity);
    LocalTensor<float> ones(TPosition::VECCALC, 32, capacity);
    LocalTensor<bfloat16_t> out(TPosition::VECOUT, 64, 32 / sizeof(bfloat16_t));
    auto src = reinterpret_cast<__gm__ uint16_t*>(x);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t raw = AscendC::ReadGmBypassDCache<uint16_t>(src + i);
        bits.SetValue(i, (raw << 16) ^ 0x80000000u);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    SetMaskNorm();
    SetVectorMask<float, MaskMode::NORMAL>(count);
    Duplicate<float, false>(ones, 1.f, MASK_PLACEHOLDER, 1, 1, 8);
    auto values = bits.ReinterpretCast<float>();
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Exp<float, false>(values, values, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Adds<float, false>(values, values, 1.f, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
    PipeBarrier<PIPE_V>();
    Div<float, false>(values, ones, values, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Cast<bfloat16_t, float, false>(out, values, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 1, {1, 1, 4, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ResetMask();
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y), count);
    const DataCopyExtParams bytes{1, count * 2, 0, 0, 0};
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, out, bytes);
}

// One DMA in each direction. All vector instructions use the default
// full mask, and all repeats are covered without a tail or counter mode.
extern "C" __global__ __aicore__ void sig_fp_complete(GM_ADDR x, GM_ADDR y, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 4096;
    constexpr uint32_t bytes = capacity * sizeof(float);
    constexpr uint32_t bankPlane = 64 * 1024;
    constexpr uint32_t phase = 256;
    static_assert(3 * bytes + phase <= bankPlane);
    static_assert(2 * bankPlane + bytes <= 150 * 1024);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    LocalTensor<float> xLocal(TPosition::VECIN, 0, capacity);
    LocalTensor<float> ones(TPosition::VECCALC, bytes + phase, capacity);
    LocalTensor<float> out(TPosition::VECOUT, 2 * bytes + phase, capacity);
    LocalTensor<float> expValues(TPosition::VECCALC, bankPlane + phase, capacity);
    LocalTensor<float> work(TPosition::VECCALC, 2 * bankPlane, capacity);
    const DataCopyParams blocks{1, static_cast<uint16_t>(repeats * 8), 0, 0};
    DataCopy(xLocal, src, blocks);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint8_t n = static_cast<uint8_t>(repeats);
    const UnaryRepeatParams unary{1, 1, 8, 8};
    SetMaskNorm();
    ResetMask();
    Duplicate<float, false>(ones, 1.f, MASK_PLACEHOLDER, n, 1, 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls<float, false>(work, xLocal, -1.f, MASK_PLACEHOLDER, n, unary);
    PipeBarrier<PIPE_V>();
    Exp<float, false>(expValues, work, MASK_PLACEHOLDER, n, unary);
    PipeBarrier<PIPE_V>();
    Adds<float, false>(work, expValues, 1.f, MASK_PLACEHOLDER, n, unary);
    PipeBarrier<PIPE_V>();
    Div<float, false>(out, ones, work, MASK_PLACEHOLDER, n, {1, 1, 1, 8, 8, 8});
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, out, blocks);
}

extern "C" __global__ __aicore__ void sig_fp_lines(GM_ADDR x, GM_ADDR y, uint32_t count, uint64_t active) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ShortTile<float, 64, false, true>(x, y, count, active);
}

extern "C" __global__ __aicore__ void sig_fp_tail(GM_ADDR x, GM_ADDR y, uint32_t count, uint64_t active) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ShortTile<float, 64, false, false>(x, y, count, active);
}

extern "C" __global__ __aicore__ void sig_bf_lines(GM_ADDR x, GM_ADDR y, uint32_t count, uint64_t active) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ShortTile<bfloat16_t, 64, false, true>(x, y, count, active);
}

extern "C" __global__ __aicore__ void sig_bf_tail(GM_ADDR x, GM_ADDR y, uint32_t count, uint64_t active) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ShortTile<bfloat16_t, 64, false, false>(x, y, count, active);
}

extern "C" __global__ __aicore__ void sig_float(GM_ADDR x, GM_ADDR y, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (count <= 128) {
        ShortTile<float, 128, false>(x, y, count);
        return;
    }
    Stream<float>(x, y, count);
}

extern "C" __global__ __aicore__ void sig_decode(GM_ADDR x, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ShortTile<bfloat16_t, 1024, true>(x, y, 1024);
}

extern "C" __global__ __aicore__ void sig_bulk(GM_ADDR x, GM_ADDR y, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (count <= 256) {
        if (!(count % 16) && !((reinterpret_cast<uint64_t>(x) | reinterpret_cast<uint64_t>(y)) & 31u)) ShortTile<bfloat16_t, 256, false, true>(x, y, count);
        else ShortTile<bfloat16_t, 256, false>(x, y, count);
        return;
    }
    const uint32_t tiles = GetBlockNum();
    if (count <= tiles * 256u) {
        const uint32_t pos = GetBlockIdx() * 256u;
        if (pos < count) {
            const uint32_t span = count - pos < 256u ? count - pos : 256u;
            ShortTile<bfloat16_t, 256, false>(x + pos * 2, y + pos * 2, span);
        }
        return;
    }
    Stream<bfloat16_t>(x, y, count);
}

// A negative view represents -x at a physical address containing x.
// Directly exponentiate the stored value in FP32 in the usual pipeline.
extern "C" __global__ __aicore__ void sig_negative(GM_ADDR x, GM_ADDR y, uint32_t count, uint32_t fp) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (fp) Stream<float, true>(x, y, count);
    else Stream<bfloat16_t, true>(x, y, count);
}
