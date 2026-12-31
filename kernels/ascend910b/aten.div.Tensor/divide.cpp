#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void divide_tiles(GM_ADDR input, GM_ADDR rhs, GM_ADDR output, uint32_t count, uint32_t mode, float scalar) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode == 3) {
        const uint32_t length = count <= 4 * 6144 ? count / 4 : count / 8;
        const uint32_t offset = GetBlockIdx() * length;
        GlobalTensor<float> source, destination;
        source.SetGlobalBuffer((__gm__ float*)input + offset);
        destination.SetGlobalBuffer((__gm__ float*)output + offset);
        const uint32_t firstLength = ((length + 8u) / 16u) * 8u;
        const uint32_t secondLength = length - firstLength;
        LocalTensor<float> first(TPosition::VECCALC, 0, 3072);
        LocalTensor<float> second(TPosition::VECCALC, 3072 * sizeof(float), 3072);
        DataCopy(first, source, firstLength);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (secondLength != 0) {
            DataCopy(second, source[firstLength], secondLength);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(first, first, scalar, firstLength);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(destination, first, firstLength);
        if (secondLength != 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Muls(second, second, scalar, secondLength);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(destination[firstLength], second, secondLength);
        }
        return;
    }
    const uint32_t align = mode == 1 ? 16 : 8;
    const uint32_t units = count / align;
    const uint32_t begin = units * GetBlockIdx() / GetBlockNum() * align;
    const uint32_t end = units * (GetBlockIdx() + 1) / GetBlockNum() * align;
    constexpr uint32_t cap = 6144;
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, cap * 16);
    auto numerator = arena.Get<float>();
    auto denominator = numerator[cap];
    auto narrow = numerator[2 * cap].ReinterpretCast<bfloat16_t>();
    auto wide = numerator[2 * cap].ReinterpretCast<int64_t>();
    GlobalTensor<float> in32, out32;
    GlobalTensor<bfloat16_t> in16, out16;
    GlobalTensor<int64_t> divisors;
    in32.SetGlobalBuffer((__gm__ float*)input);
    out32.SetGlobalBuffer((__gm__ float*)output);
    in16.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    out16.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    divisors.SetGlobalBuffer((__gm__ int64_t*)rhs);
    for (uint32_t offset = begin; offset < end; offset += cap) {
        uint32_t length = end - offset < cap ? end - offset : cap;
        if (mode == 1) DataCopy(narrow, in16[offset], length);
        else DataCopy(numerator, in32[offset], length);
        if (mode == 2) DataCopy(wide, divisors[offset], length);
        if (mode != 0) PipeBarrier<PIPE_ALL>();
        if (mode == 2) {
            for (uint32_t idx = 0; idx < length; ++idx)
                denominator.SetValue(idx, static_cast<float>(wide.GetValue(idx)));
        } else {
            Duplicate(denominator, scalar, length);
        }
        if (mode == 1) Cast(numerator, narrow, RoundMode::CAST_NONE, length);
        PipeBarrier<PIPE_ALL>();
        Div(numerator, numerator, denominator, length);
        PipeBarrier<PIPE_V>();
        if (mode == 1) Cast(narrow, numerator, RoundMode::CAST_RINT, length);
        PipeBarrier<PIPE_ALL>();
        if (mode == 1) DataCopy(out16[offset], narrow, length);
        else DataCopy(out32[offset], numerator, length);
        PipeBarrier<PIPE_ALL>();
    }
}
