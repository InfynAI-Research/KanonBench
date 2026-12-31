#include "kernel_operator.h"
#include "c_api/scalar_compute/scalar_load.h"
using namespace AscendC;

union FloatPair {
    int64_t raw;
    float value[2];
};

// The host confines all stores to one 32-byte block. Read the broadcast
// operand once before the first store, including the one-word self alias.
extern "C" __global__ __aicore__ void div_scalar_core(
        GM_ADDR self, GM_ADDR other, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    constexpr uint32_t words = 32 / sizeof(float);
    // Warm the numerator line while fetching the independent denominator.
    if ((reinterpret_cast<uint64_t>(self) & 7u) == 0) {
        GlobalTensor<uint64_t> line;
        line.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(self));
        DataCachePreload(line, static_cast<int64_t>(0));
    }
    GlobalTensor<float> target, factor;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(self), count);
    // The numerator is a read-modify-write in its own cache line. If
    // the divisor shares that line, keep both reads on the cached path.
    float denominator;
    if ((reinterpret_cast<uint64_t>(self) ^ reinterpret_cast<uint64_t>(other)) < 64) {
        factor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(other), 1);
        denominator = factor.GetValue(0);
    } else {
        union Bits { uint32_t word; float value; } divisor;
        divisor.word = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(other));
        denominator = divisor.value;
    }
    if (((reinterpret_cast<uint64_t>(self) & 7u) == 0) && (count % 2 == 0)) {
        // Fetch each valid word pair before the first in-place store.
        // The whole interval belongs to one block. There is no second writer.
        GlobalTensor<int64_t> packed;
        const uint32_t pairs = count / 2;
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(self), pairs);
        FloatPair values[words / 2];
        #pragma unroll
        for (uint32_t i = 0; i < words / 2; ++i)
            if (i < pairs) values[i].raw = packed.GetValue(i);
        #pragma unroll
        for (uint32_t i = 0; i < words / 2; ++i) {
            if (i < pairs) {
                FloatPair result;
                result.value[0] = values[i].value[0] / denominator;
                result.value[1] = values[i].value[1] / denominator;
                packed.SetValue(i, result.raw);
            }
        }
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(packed);
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const float numerator = target.GetValue(i);
        target.SetValue(i, numerator / denominator);
    }
    DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(target);
}
