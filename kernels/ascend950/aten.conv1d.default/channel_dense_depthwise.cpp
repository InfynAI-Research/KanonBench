#include "kernel_operator.h"
using namespace AscendC;

// Read complete channel vectors from a physical NLC layout. The extra
// column in the slab separates neighboring time rows in UB.
__simt_vf__ __launch_bounds__(256) inline void StreamRows(
    __gm__ bfloat16_t* input, __gm__ bfloat16_t* weight, __gm__ bfloat16_t* bias,
    __gm__ bfloat16_t* output, __ubuf__ float* slab, uint32_t tiles, uint32_t channels,
    uint32_t length, uint32_t width, uint32_t taps, uint32_t pad, uint32_t biased,
    uint32_t block, uint32_t blocks) {
    const uint32_t timeTiles = (width + 31) / 32;
    const uint32_t lane = Simt::GetThreadIdx<0>();
    for (uint32_t tile = block; tile < tiles; tile += blocks) {
        const uint32_t rowBase = (tile / timeTiles) * 32;
        const uint32_t channel = rowBase % channels;
        const uint32_t batchBase = (rowBase - channel) * length;
        const uint32_t timeBase = (tile % timeTiles) * 32;
        for (uint32_t pos = lane; pos < (31 + taps) * 32; pos += 256) {
            const uint32_t row = pos / 32;
            const uint32_t col = pos % 32;
            const uint32_t sample = timeBase + row - pad;
            slab[row * 33 + col] = sample < length
                ? static_cast<float>(input[batchBase + sample * channels + channel + col]) : 0.0f;
        }
        Simt::ThreadBarrier();
        for (uint32_t pos = lane; pos < 32 * 32; pos += 256) {
            const uint32_t col = pos / 32;
            const uint32_t row = pos % 32;
            const uint32_t time = timeBase + row;
            if (time < width) {
                float sum = 0.0f;
                for (uint32_t tap = 0; tap < taps; ++tap) {
                    if (time + tap - pad < length) {
                        sum += slab[(row + tap) * 33 + col] *
                               static_cast<float>(weight[(channel + col) * taps + tap]);
                    }
                }
                if (biased) sum += static_cast<float>(bias[channel + col]);
                output[(rowBase + col) * width + time] = static_cast<bfloat16_t>(sum);
            }
        }
        Simt::ThreadBarrier();
    }
}

extern "C" __global__ __aicore__ void depthwise_stream(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output,
    uint32_t tiles, uint32_t channels, uint32_t length, uint32_t width,
    uint32_t taps, uint32_t pad, uint32_t biased) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    constexpr uint32_t storage = ((32 + 16 - 1) * 33 * sizeof(float) + 31) / 32 * 32;
    pipe.InitBuffer(scratch, storage);
    Simt::VF_CALL<StreamRows>(Simt::Dim3(256), (__gm__ bfloat16_t*)input,
        (__gm__ bfloat16_t*)weight, (__gm__ bfloat16_t*)bias, (__gm__ bfloat16_t*)output,
        (__ubuf__ float*)scratch.Get<float>().GetPhyAddr(), tiles, channels, length,
        width, taps, pad, biased, static_cast<uint32_t>(GetBlockIdx()),
        static_cast<uint32_t>(GetBlockNum()));
}
