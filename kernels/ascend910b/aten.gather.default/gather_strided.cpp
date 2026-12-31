#include "kernel_operator.h"

using namespace AscendC;

template <typename Payload>
__aicore__ inline void GatherStrided(GM_ADDR source, GM_ADDR indices, GM_ADDR output,
    GM_ADDR metadata, int64_t total, int64_t extent, int64_t axisStride,
    int32_t rank, int32_t axis, int32_t indexBytes, int32_t words, uint32_t flags, const int64_t *small) {
    auto sourcePtr = (__gm__ Payload *)source;
    auto outputPtr = (__gm__ Payload *)output;
    auto meta = (__gm__ int64_t *)metadata;
    LocalTensor<Payload> packed(TPosition::VECOUT, 0, 256);
    GlobalTensor<Payload> result;
    result.SetGlobalBuffer(outputPtr);
    const int64_t step = 128LL * GetBlockNum();
    for (int64_t start = 128LL * GetBlockIdx(); start < total; start += step) {
        uint32_t count = total - start < 128 ? total - start : 128;
        if (start >= step) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        for (uint32_t pos = 0; pos < count; ++pos) {
            int64_t linear = start + pos;
            int64_t sourceOffset = 0;
            int64_t indexOffset = 0;
            for (int32_t dim = rank - 1; dim >= 0; --dim) {
                int32_t slot = 3 * dim;
                int64_t size = rank <= 4 ? small[slot] : meta[slot];
                int64_t sourceStride = rank <= 4 ? small[slot + 1] : meta[slot + 1];
                int64_t indexStride = rank <= 4 ? small[slot + 2] : meta[slot + 2];
                int64_t coordinate = linear % size;
                linear /= size;
                indexOffset += coordinate * indexStride;
                if (dim != axis) sourceOffset += coordinate * sourceStride;
            }
            int64_t selected = indexBytes == 8 ? ((__gm__ int64_t *)indices)[indexOffset]
                                               : ((__gm__ int32_t *)indices)[indexOffset];
            if (flags & 4u) {
                const int64_t minimum = indexBytes == 8 ? (-9223372036854775807LL - 1) : -2147483648LL;
                if (selected != minimum) selected = -selected;
            }
            if (selected < 0 || selected >= extent) {
                assert(false && "gather index out of bounds");
                return;
            }
            sourceOffset += selected * axisStride;
            // Same-width bit operations preserve NaN payloads, signed zero and integer minima.
            const bool negative = flags & 1u;
            const bool conjugate = flags & 2u;
            const bool complexValue = flags & 8u;
            const bool floating = flags & 16u;
            const uint64_t high = uint64_t{1} << (8 * sizeof(Payload) - 1);
            uint64_t bits = sourcePtr[sourceOffset * words];
            if (complexValue) {
                if (words == 1) {
                    if (negative) bits ^= high >> (4 * sizeof(Payload));
                    if (negative != conjugate) bits ^= high;
                } else {
                    if (negative) bits ^= high;
                    uint64_t imag = sourcePtr[sourceOffset * 2 + 1];
                    if (negative != conjugate) imag ^= high;
                    packed.SetValue(pos * 2 + 1, static_cast<Payload>(imag));
                }
            } else if (negative) {
                bits = floating ? (bits ^ high) : (uint64_t{0} - bits);
            }
            packed.SetValue(pos * words, static_cast<Payload>(bits));
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        uint32_t bytes = count * words * sizeof(Payload);
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(result[start * words], packed, params);
    }
}

extern "C" __global__ __aicore__ void gather_strided(GM_ADDR source, GM_ADDR indices, GM_ADDR output, GM_ADDR metadata, int64_t total, int64_t extent, int64_t axisStride, int32_t rank, int32_t axis, int32_t indexBytes, int32_t payloadBytes, uint32_t flags, int64_t size0, int64_t src0, int64_t idx0, int64_t size1, int64_t src1, int64_t idx1, int64_t size2, int64_t src2, int64_t idx2, int64_t size3, int64_t src3, int64_t idx3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int64_t small[12] = {size0, src0, idx0, size1, src1, idx1, size2, src2, idx2, size3, src3, idx3};
    if (payloadBytes == 1) {
        GatherStrided<uint8_t>(source, indices, output, metadata, total, extent, axisStride,
                               rank, axis, indexBytes, 1, flags, small);
    } else if (payloadBytes == 2) {
        GatherStrided<uint16_t>(source, indices, output, metadata, total, extent, axisStride,
                                rank, axis, indexBytes, 1, flags, small);
    } else if (payloadBytes == 4) {
        GatherStrided<uint32_t>(source, indices, output, metadata, total, extent, axisStride,
                                rank, axis, indexBytes, 1, flags, small);
    } else {
        GatherStrided<uint64_t>(source, indices, output, metadata, total, extent, axisStride,
                                rank, axis, indexBytes, payloadBytes / 8, flags, small);
    }
}
