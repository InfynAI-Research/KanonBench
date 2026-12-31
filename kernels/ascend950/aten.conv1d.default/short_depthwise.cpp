#include "kernel_operator.h"
using namespace AscendC;

// One thread per depthwise row. Two neighboring outputs share each input
// sample and each coefficient. A last unpaired window never reads beyond L.
__simt_vf__ __launch_bounds__(1024) inline void PairRows(
    __gm__ bfloat16_t* input, __gm__ bfloat16_t* weight, __gm__ bfloat16_t* bias,
    __gm__ bfloat16_t* output, uint32_t rows, uint32_t channels, uint32_t length,
    uint32_t taps, uint32_t biased, uint32_t block, uint32_t blocks) {
    const uint32_t width = length - taps + 1;
    for (uint32_t row = block * 1024 + Simt::GetThreadIdx<0>(); row < rows; row += blocks * 1024) {
        const uint32_t channel = row < channels ? row : row % channels;
        const uint32_t source = row * length;
        const uint32_t coeff = channel * taps;
        const uint32_t target = row * width;
        const float shift = biased ? static_cast<float>(bias[channel]) : 0.0f;
        uint32_t time = 0;
        for (; time + 1 < width; time += 2) {
            float even = 0.0f;
            float odd = 0.0f;
            float prior = static_cast<float>(input[source + time]);
            for (uint32_t tap = 0; tap < taps; ++tap) {
                const float next = static_cast<float>(input[source + time + tap + 1]);
                const float factor = static_cast<float>(weight[coeff + tap]);
                even += prior * factor;
                odd += next * factor;
                prior = next;
            }
            output[target + time] = static_cast<bfloat16_t>(even + shift);
            output[target + time + 1] = static_cast<bfloat16_t>(odd + shift);
        }
        if (time < width) {
            float last = 0.0f;
            for (uint32_t tap = 0; tap < taps; ++tap) {
                last += static_cast<float>(input[source + time + tap]) *
                        static_cast<float>(weight[coeff + tap]);
            }
            output[target + time] = static_cast<bfloat16_t>(last + shift);
        }
    }
}

extern "C" __global__ __aicore__ void depthwise_pairs(GM_ADDR input, GM_ADDR weight,
    GM_ADDR bias, GM_ADDR output, uint32_t rows, uint32_t channels, uint32_t length,
    uint32_t taps, uint32_t biased) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Simt::VF_CALL<PairRows>(Simt::Dim3(1024), (__gm__ bfloat16_t*)input,
        (__gm__ bfloat16_t*)weight, (__gm__ bfloat16_t*)bias, (__gm__ bfloat16_t*)output,
        rows, channels, length, taps, biased, static_cast<uint32_t>(GetBlockIdx()),
        static_cast<uint32_t>(GetBlockNum()));
}
