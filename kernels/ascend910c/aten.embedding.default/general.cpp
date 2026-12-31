#include "kernel_operator.h"
#include "embedding_meta.h"

using namespace AscendC;

__aicore__ inline int64_t ReadIndex(GM_ADDR indices, int64_t logical, const EmbeddingMeta &meta)
{
    int64_t offset = logical;
    if (!meta.contiguousIndices) {
        offset = 0;
        for (int32_t axis = static_cast<int32_t>(meta.rank) - 1; axis >= 0; --axis) {
            offset += (logical % meta.sizes[axis]) * meta.strides[axis];
            logical /= meta.sizes[axis];
        }
    }
    if (meta.indexBytes == 8) {
        return reinterpret_cast<__gm__ int64_t *>(indices)[offset];
    }
    return reinterpret_cast<__gm__ int32_t *>(indices)[offset];
}

extern "C" __global__ __aicore__ void embedding_general(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, EmbeddingMeta meta)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileBytes = 32768;
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(queue, 2, tileBytes);
    pipe.InitBuffer(scratch, 32);
    const int64_t tasks = meta.rows * meta.tilesPerRow;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t logical = task / meta.tilesPerRow;
        const int64_t start = (task % meta.tilesPerRow) * tileBytes;
        const int64_t row = ReadIndex(indices, logical, meta);
        const int64_t remaining = meta.rowBytes - start;
        const uint32_t count = remaining < tileBytes ? remaining : tileBytes;
        const int64_t sourceOffset = row * meta.rowStride + start * meta.featureStride;
        const int64_t destinationOffset = logical * meta.rowBytes + start;
        GlobalTensor<uint8_t> source;
        GlobalTensor<uint8_t> destination;
        source.SetGlobalBuffer(weight + sourceOffset);
        destination.SetGlobalBuffer(output + destinationOffset);
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
        const bool alignedInput = (reinterpret_cast<uint64_t>(weight + sourceOffset) & 31) == 0;
        const bool alignedOutput = (reinterpret_cast<uint64_t>(output + destinationOffset) & 31) == 0;
        if (count < 32 && meta.featureStride == 1) {
            auto residual = scratch.Get<uint8_t>();
            DataCopyPad(residual, source, params, padding);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(destination, residual, params);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            continue;
        }
        auto payload = queue.AllocTensor<uint8_t>();
        if (meta.featureStride == 1) {
            if (alignedInput && count % 32 == 0) {
                DataCopy(payload, source, count);
            } else {
                DataCopyPad(payload, source, params, padding);
            }
        } else {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            for (uint32_t position = 0; position < count; position += meta.elementBytes) {
                const int64_t feature = static_cast<int64_t>(position) * meta.featureStride;
                for (uint32_t byte = 0; byte < meta.elementBytes; ++byte) {
                    payload.SetValue(position + byte, weight[sourceOffset + feature + byte]);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
        queue.EnQue(payload);
        auto ready = queue.DeQue<uint8_t>();
        if (alignedOutput && count % 32 == 0) {
            DataCopy(destination, ready, count);
        } else {
            DataCopyPad(destination, ready, params);
        }
        queue.FreeTensor(ready);
    }
}
