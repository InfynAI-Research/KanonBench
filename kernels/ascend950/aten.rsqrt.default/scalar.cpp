#include "kernel_operator.h"
#include "c_api/scalar_compute/scalar_store.h"
#include "c_api/sync/sync.h"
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

extern "C" __global__ __aicore__ void cached_root(GM_ADDR input, GM_ADDR output) {
    // Only the scalar pipe is needed for a single word. Larger
    // vectors still use the independent AIV kernels in rsqrt.cpp.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // The output is a fresh FP32 allocation, accessed only via one
    // aligned device store. No cache line for it is loaded or dirtied.
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input), 1);
    const uint32_t result = inverseRootWord(src.GetValue(0));
    asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(output), result);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}
