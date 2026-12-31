#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void pack_view(GM_ADDR src, GM_ADDR dst, uint64_t n, uint64_t width, uint64_t unit, uint64_t pitch, uint32_t word, uint32_t negate) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Partition cache lines, including a potentially misaligned first slab.
    const uint64_t chunk = 64 / word;
    const uint64_t skew = (reinterpret_cast<uint64_t>(dst) % 64) / word;
    for (uint64_t line=GetBlockIdx()*chunk; line<n+skew; line+=GetBlockNum()*chunk) {
        const uint64_t start=line>=skew ? line-skew : 0;
        const uint64_t stop=line+chunk-skew;
        for (uint32_t i=0; start+i<stop && start+i<n; ++i) {
            const uint64_t pos=((start+i)/width)*pitch+((start+i)%width)*unit;
            if (word == 2) ((__gm__ uint16_t*)dst)[start+i] = ((__gm__ uint16_t*)src)[pos] ^ (negate << 15);
            else ((__gm__ uint32_t*)dst)[start+i] = ((__gm__ uint32_t*)src)[pos] ^ (negate << 31);
        }
    }
}
