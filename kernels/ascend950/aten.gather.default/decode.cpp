#include "kernel_operator.h"

template <uint32_t Lanes>
__aicore__ inline void gather_decode_lanes(
    __gm__ uint32_t* src, __gm__ int64_t* idx, __gm__ uint32_t* dst,
    uint32_t sourceWidth) {
    int64_t selected[Lanes];
    uint32_t values[Lanes];
#pragma unroll
    for (uint32_t lane = 0; lane < Lanes; ++lane) {
        selected[lane] = idx[lane];
    }
#pragma unroll
    for (uint32_t lane = 0; lane < Lanes; ++lane) {
        if (static_cast<uint64_t>(selected[lane]) >= sourceWidth) {
            trap();
            return;
        }
        values[lane] = src[selected[lane]];
    }
#pragma unroll
    for (uint32_t lane = 0; lane < Lanes; ++lane) {
        dst[lane] = values[lane];
    }
    AscendC::GlobalTensor<uint32_t> result;
    result.SetGlobalBuffer(dst, Lanes);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(result);
}

extern "C" __global__ __aicore__ void gather_decode(
    GM_ADDR source, GM_ADDR indices, GM_ADDR output, int64_t rows,
    uint32_t sourceWidth, uint32_t indexWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto src = reinterpret_cast<__gm__ uint32_t*>(source);
    auto idx = reinterpret_cast<__gm__ int64_t*>(indices);
    auto dst = reinterpret_cast<__gm__ uint32_t*>(output);
    switch (indexWidth) {
        case 1: gather_decode_lanes<1>(src, idx, dst, sourceWidth); break;
        case 2: gather_decode_lanes<2>(src, idx, dst, sourceWidth); break;
        case 3: gather_decode_lanes<3>(src, idx, dst, sourceWidth); break;
        case 4: gather_decode_lanes<4>(src, idx, dst, sourceWidth); break;
        case 5: gather_decode_lanes<5>(src, idx, dst, sourceWidth); break;
        case 6: gather_decode_lanes<6>(src, idx, dst, sourceWidth); break;
        case 7: gather_decode_lanes<7>(src, idx, dst, sourceWidth); break;
        case 8: gather_decode_lanes<8>(src, idx, dst, sourceWidth); break;
    }
}
