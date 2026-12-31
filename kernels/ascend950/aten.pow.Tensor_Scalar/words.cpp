#include "kernel_operator.h"
#if __has_include("lib/std/cmath.h")
#include "lib/std/cmath.h"
#elif __has_include("lib/std/math.h")
#include "lib/std/math.h"
#endif
using namespace AscendC;
union ScalarBits { uint32_t bits; float value; };

__aicore__ inline uint32_t inverseRootWord(uint32_t raw) {
    ScalarBits x, y;
    x.bits = raw;
    if (raw >= 0x00800000u && raw < 0x7f800000u) {
        y.value = 1.0f / AscendC::Std::sqrt(x.value);
        return y.bits;
    }
    if ((raw & 0x7fffffffu) == 0) return raw | 0x7f800000u;
    if (raw == 0x7f800000u) return 0;
    if (raw > 0x7f800000u) return 0x7fc00000u;
    // Positive subnormal. Its integer significand times 2^-125 is x * 2^24.
    y.value = 4096.0f / AscendC::Std::sqrt(static_cast<float>(raw) * 0x1p-125f);
    return y.bits;
}

__aicore__ inline uint32_t squareWord(uint32_t raw) {
    ScalarBits x, y;
    x.bits = raw;
    y.value = x.value * x.value;
    return y.bits;
}

template<bool Inverse>
__aicore__ inline void powerWord(GM_ADDR input, GM_ADDR output) {
    // Prefetch the fresh output cache line. The only data accesses are
    // one FP32-sized input load and one FP32-sized output store.
    GlobalTensor<uint64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output));
    DataCachePreload(line, static_cast<int64_t>(0));
    GlobalTensor<uint32_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input), 1);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(output), 1);
    const uint32_t raw = src.GetValue(0);
    if constexpr (Inverse) dst.SetValue(0, inverseRootWord(raw));
    else dst.SetValue(0, squareWord(raw));
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dst);
}

extern "C" __global__ __aicore__ void square_word(GM_ADDR input, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    powerWord<false>(input, output);
}

extern "C" __global__ __aicore__ void inverse_word(GM_ADDR input, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    powerWord<true>(input, output);
}
