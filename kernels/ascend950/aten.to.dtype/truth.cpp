#include "kernel_operator.h"
using namespace AscendC;

// The zero-stride input has a single FP32 word. Every nonzero magnitude
// (including a subnormal or NaN) maps to true, and both zeros map to false.
extern "C" __global__ __aicore__ void truth_line(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GlobalTensor<uint32_t> src;
    GlobalTensor<uint64_t> dst;
    const uint32_t words = count / sizeof(uint64_t);
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input), 1);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output), words);
    constexpr uint32_t lineWords = 64 / sizeof(uint64_t);
    for (uint32_t j = 0; j < words; j += lineWords) {
        auto line = dst[j];
        DataCachePreload(line, static_cast<int64_t>(0));
    }
    const uint64_t value = (src.GetValue(0) & 0x7fffffffu) ? 0x0101010101010101ULL : 0;
    for (uint32_t j = 0; j < words; j += lineWords) {
        #pragma unroll
        for (uint32_t i = 0; i < lineWords; ++i) dst.SetValue(j + i, value);
    }
    for (uint32_t j = 0; j < words; j += lineWords) {
        auto line = dst[j];
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line);
    }
}
