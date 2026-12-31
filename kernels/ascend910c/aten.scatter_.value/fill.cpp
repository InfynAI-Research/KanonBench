#include "kernel_operator.h"

using namespace AscendC;

static __aicore__ __attribute__((noinline)) void fill_span(__gm__ float* output, int64_t count, float value) {
    constexpr int64_t tile = 4096;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tile;
    const int64_t step = static_cast<int64_t>(GetBlockNum()) * tile;
    if (start >= count) return;
    const uint32_t length = count - start < tile ? count - start : tile;
    TPipe pipe;
    TQue<TPosition::VECOUT, 1> queue;
    pipe.InitBuffer(queue, 1, tile * sizeof(float));
    auto local = queue.AllocTensor<float>();
    Duplicate(local, value, static_cast<int32_t>((length + 63) / 64 * 64));
    queue.EnQue(local);
    auto ready = queue.DeQue<float>();
    GlobalTensor<float> global;
    global.SetGlobalBuffer(output);
    const bool aligned = (reinterpret_cast<uint64_t>(output) & 31) == 0;
    for (int64_t offset = start; offset < count; offset += step) {
        const uint32_t elements = count - offset < tile ? count - offset : tile;
        if (aligned && elements % 8 == 0) {
            DataCopy(global[offset], ready, elements);
        } else {
            DataCopyExtParams params{1, elements * 4U, 0, 0, 0};
            DataCopyPad(global[offset], ready, params);
        }
    }
    queue.FreeTensor(ready);
}

extern "C" __global__ __aicore__ void singleton_fill(GM_ADDR destination, int64_t count, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto output = reinterpret_cast<__gm__ float*>(destination);
    if (count == 1) {
        output[0] = value;
        return;
    }

    fill_span(output, count, value);
}

extern "C" __global__ __aicore__ void singleton_fill_packed(GM_ADDR destination, uint64_t packed) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto output = reinterpret_cast<__gm__ float*>(destination);
    const uint32_t countMinusOne = static_cast<uint32_t>(packed >> 32);
    const uint32_t bits = static_cast<uint32_t>(packed);
    const float value = __builtin_bit_cast(float, bits);
    if (countMinusOne == 0) {
        output[0] = value;
        return;
    }

    const uint32_t count = countMinusOne + 1U;
    fill_span(output, count, value);
}
