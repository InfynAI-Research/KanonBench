#include "kernel_operator.h"

using namespace AscendC;

template <bool InverseRoot, bool Pipelined>
__aicore__ inline void power_range(GM_ADDR input, GM_ADDR output, uint32_t count) {
    constexpr uint32_t capacity = 8192;
    constexpr uint32_t slotBytes = capacity * sizeof(float);
    const uint32_t cores = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint32_t units = (count + 63u) / 64u;
    const uint32_t base = units / cores;
    const uint32_t extra = units % cores;
    const uint32_t start = (core * base + (core < extra ? core : extra)) * 64u;
    if (start >= count) return;
    const uint32_t assigned = (base + (core < extra ? 1u : 0u)) * 64u;
    const uint32_t span = assigned < count - start ? assigned : count - start;
    GlobalTensor<float> source, dest;
    source.SetGlobalBuffer((__gm__ float*)input + start, span);
    dest.SetGlobalBuffer((__gm__ float*)output + start, span);
    const bool aligned = ((reinterpret_cast<uint64_t>(input) |
                           reinterpret_cast<uint64_t>(output)) & 31u) == 0;
    for (uint32_t offset = 0; offset < span; offset += capacity) {
        const uint32_t len = span - offset < capacity ? span - offset : capacity;
        const uint32_t slot = Pipelined ? ((offset / capacity) & 1u) : 0u;
        const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
        LocalTensor<float> values(TPosition::VECIN, slot * slotBytes, capacity);
        LocalTensor<float> result(TPosition::VECOUT, (2u + slot) * slotBytes, capacity);
        const bool direct = aligned && (len & 7u) == 0;
        DataCopyExtParams transfer{1, len * 4u, 0, 0, 0};
        if (Pipelined && offset >= 2u * capacity) {
            WaitFlag<HardEvent::V_MTE2>(event);
        }
        if (direct) {
            DataCopy(values, source[offset], len);
        } else {
            DataCopyPadExtParams<float> padding{false, 0, 0, 0};
            DataCopyPad(values, source[offset], transfer, padding);
        }
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        if (Pipelined && offset >= 2u * capacity) {
            WaitFlag<HardEvent::MTE3_V>(event);
        }
        if (InverseRoot) {
            LocalTensor<float> roots(TPosition::VECCALC, 4u * slotBytes, capacity);
            Sqrt(roots, values, len);
            PipeBarrier<PIPE_V>();
            Duplicate(values, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(result, values, roots, len);
            PipeBarrier<PIPE_V>();
        } else {
            Mul(result, values, values, len);
        }
        if (Pipelined && span - offset > 2u * capacity) {
            SetFlag<HardEvent::V_MTE2>(event);
        }
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        if (direct) {
            DataCopy(dest[offset], result, len);
        } else {
            DataCopyPad(dest[offset], result, transfer);
        }
        if (Pipelined && span - offset > 2u * capacity) {
            SetFlag<HardEvent::MTE3_V>(event);
        }
    }
}

extern "C" __global__ __aicore__ void square_decode(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    power_range<false, false>(input, output, count);
}

extern "C" __global__ __aicore__ void square_tiles(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    power_range<false, true>(input, output, count);
}

extern "C" __global__ __aicore__ void rsqrt_tiles(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    power_range<true, true>(input, output, count);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_power(void* stream, uint8_t* input, uint8_t* output, uint32_t count) {
    if (count == 0) return;
    const uint32_t requested = (count - 1u) / 512u + 1u;
    const uint32_t cores = requested < 40u ? requested : 40u;
    if (count <= cores * 8192u) {
        square_decode<<<cores, nullptr, stream>>>(input, output, count);
    } else {
        square_tiles<<<cores, nullptr, stream>>>(input, output, count);
    }
}

extern "C" void launch_power_rsqrt(void* stream, uint8_t* input, uint8_t* output, uint32_t count) {
    if (count == 0) return;
    const uint32_t requested = (count - 1u) / 512u + 1u;
    const uint32_t cores = requested < 40u ? requested : 40u;
    rsqrt_tiles<<<cores, nullptr, stream>>>(input, output, count);
}
#endif
