#include "kernel_operator.h"

template <typename Payload>
__aicore__ inline void CopyPayload(GM_ADDR source, GM_ADDR output, int64_t srcOffset, int64_t dstOffset) {
    reinterpret_cast<__gm__ Payload*>(output)[dstOffset] =
        reinterpret_cast<__gm__ Payload*>(source)[srcOffset];
}

extern "C" __global__ __aicore__ void gather_strided(
    GM_ADDR source, GM_ADDR indices, GM_ADDR output, GM_ADDR metadata,
    int64_t count, int64_t axisSize, int64_t axisStride, uint32_t rank,
    uint32_t bytes, uint32_t indexBytes,
    int64_t size0, int64_t src0, int64_t idx0,
    int64_t size1, int64_t src1, int64_t idx1,
    int64_t size2, int64_t src2, int64_t idx2,
    int64_t size3, int64_t src3, int64_t idx3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t local[] = {size0, src0, idx0, size1, src1, idx1,
                             size2, src2, idx2, size3, src3, idx3};
    auto remote = reinterpret_cast<__gm__ int64_t*>(metadata);
    int64_t block = AscendC::GetBlockIdx();
    int64_t blocks = AscendC::GetBlockNum();
    int64_t groups = (count - 1) / 256 + 1;
    int64_t begin = (groups * block / blocks) * 256;
    int64_t end = block + 1 == blocks ? count : (groups * (block + 1) / blocks) * 256;
    for (int64_t linear = begin; linear < end; ++linear) {
        int64_t remaining = linear;
        int64_t srcOffset = 0;
        int64_t idxOffset = 0;
        for (uint32_t dim = 0; dim < rank; ++dim) {
            uint32_t slot = dim * 3;
            int64_t extent = rank <= 4 ? local[slot] : remote[slot];
            int64_t srcStride = rank <= 4 ? local[slot + 1] : remote[slot + 1];
            int64_t idxStride = rank <= 4 ? local[slot + 2] : remote[slot + 2];
            int64_t coordinate = remaining % extent;
            remaining /= extent;
            srcOffset += coordinate * srcStride;
            idxOffset += coordinate * idxStride;
        }
        int64_t selected = indexBytes == 8
            ? reinterpret_cast<__gm__ int64_t*>(indices)[idxOffset]
            : reinterpret_cast<__gm__ int32_t*>(indices)[idxOffset];
        if (static_cast<uint64_t>(selected) >= static_cast<uint64_t>(axisSize)) {
            trap();
            return;
        }
        srcOffset += selected * axisStride;
        switch (bytes) {
            case 1: CopyPayload<uint8_t>(source, output, srcOffset, linear); break;
            case 2: CopyPayload<uint16_t>(source, output, srcOffset, linear); break;
            case 4: CopyPayload<uint32_t>(source, output, srcOffset, linear); break;
            case 8: CopyPayload<uint64_t>(source, output, srcOffset, linear); break;
            case 16:
                CopyPayload<uint64_t>(source, output, srcOffset * 2, linear * 2);
                CopyPayload<uint64_t>(source, output, srcOffset * 2 + 1, linear * 2 + 1);
                break;
        }
    }
    AscendC::GlobalTensor<uint8_t> result;
    result.SetGlobalBuffer(output + begin * bytes, (end - begin) * bytes);
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(result);
}
