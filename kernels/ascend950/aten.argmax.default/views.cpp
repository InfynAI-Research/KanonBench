#include "kernel_operator.h"
using namespace AscendC;

// The key treats both signed zeros equally. All NaNs have the highest
// priority. Strict improvement selects the first occurrence in a tie.
__aicore__ inline uint32_t orderedBits(uint32_t x) {
    const uint32_t absolute = x & 0x7fffffffu;
    if (absolute > 0x7f800000u) return 0xffffffffu;
    return (x >> 31) ? 0x80000000u - absolute : 0x80000000u + absolute;
}

extern "C" __global__ __aicore__ void argmax_views(GM_ADDR input, GM_ADDR output, GM_ADDR meta,
    int64_t count, int64_t width, int64_t pitch, int32_t rank, int32_t neg) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto view = (__gm__ int64_t*)meta;
    auto x = (__gm__ uint32_t*)input;
    auto y = (__gm__ int64_t*)output;
    const int64_t span = ((count - 1) / GetBlockNum() / 32 + 1) * 32;
    const int64_t first = span * GetBlockIdx();
    for (int64_t r = first; r < count && r < first + span; ++r) {
        int64_t start = 0, key = r;
        for (int32_t d = 0; d < rank; ++d) {
            int64_t extent = view[2 * d];
            start += (key % extent) * view[2 * d + 1];
            key /= extent;
        }
        uint32_t best = 0;
        int64_t index = 0;
        for (int64_t i = 0; i < width; ++i) {
            const uint32_t bits = x[start + pitch * i] ^ (neg ? 0x80000000u : 0u);
            uint32_t value = orderedBits(bits);
            if (value > best) { best = value; index = i; }
        }
        y[r] = index;
    }
}
