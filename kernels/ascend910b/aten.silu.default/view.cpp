#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void pack_view(GM_ADDR src, GM_ADDR dst, GM_ADDR md, uint64_t n, uint32_t rank, uint32_t word, uint32_t negate) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto dims = (__gm__ uint64_t*)md;
    // Give each output cache line to one core.
    const uint64_t chunk = 64 / word;
    for (uint64_t start = GetBlockIdx()*chunk; start<n; start+=GetBlockNum()*chunk) {
        for (uint32_t i=0; i<chunk && start+i<n; ++i) {
            uint64_t q=start+i, pos=0;
            for (uint32_t j=0; j<rank; ++j) {
                const auto extent=dims[j*2];
                pos += (q % extent)*dims[j*2+1];
                q /= extent;
            }
            if (word == 2) ((__gm__ uint16_t*)dst)[start+i] = ((__gm__ uint16_t*)src)[pos] ^ (negate << 15);
            else ((__gm__ uint32_t*)dst)[start+i] = ((__gm__ uint32_t*)src)[pos] ^ (negate << 31);
        }
    }
}
