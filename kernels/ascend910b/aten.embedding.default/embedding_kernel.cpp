#include "kernel_operator.h"
#include "embedding_meta.h"

using namespace AscendC;
constexpr uint32_t kChunkBytes = 16384;
using CopyQueue = TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>;

extern "C" __global__ __aicore__ void embedding_row_equal(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, uint32_t halfWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t row = *reinterpret_cast<__gm__ int64_t *>(indices);
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * halfWidth;
    const int64_t sourceOffset = row * 2 * halfWidth + start;
    GlobalTensor<uint16_t> source;
    GlobalTensor<uint16_t> destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(weight) + sourceOffset);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(output) + start);
    LocalTensor<uint16_t> tile(TPosition::VECIN, 0, kChunkBytes / sizeof(uint16_t));
    DataCopy(tile, source, halfWidth);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopy(destination, tile, halfWidth);
}

extern "C" __global__ __aicore__ void embedding_row(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, int64_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t row = *reinterpret_cast<__gm__ int64_t *>(indices);
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t units = width / 16;
    const int64_t quotient = units / cores;
    const int64_t remainder = units % cores;
    const int64_t start = (core * quotient + (core < remainder ? core : remainder)) * 16;
    const int64_t count = (quotient + (core < remainder ? 1 : 0)) * 16;
    GlobalTensor<uint16_t> source;
    GlobalTensor<uint16_t> destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(weight) + row * width + start);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(output) + start);
    constexpr uint32_t chunk = kChunkBytes / sizeof(uint16_t);
    LocalTensor<uint16_t> tile(TPosition::VECIN, 0, chunk);
    for (int64_t offset = 0; offset < count; offset += chunk) {
        const uint32_t length = count - offset < chunk ? count - offset : chunk;
        DataCopy(tile, source[offset], length);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(destination[offset], tile, length);
        if (count - offset > chunk) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline int64_t indexOffset(int64_t linear, const EmbeddingMeta &meta) {
    int64_t offset = 0;
    for (int32_t axis = meta.rank - 1; axis > 0; --axis) {
        offset += (linear % meta.sizes[axis]) * meta.strides[axis];
        linear /= meta.sizes[axis];
    }
    return offset + linear * meta.strides[0];
}

__aicore__ inline void copyContiguous(CopyQueue &queue, GM_ADDR sourcePtr,
                                     GM_ADDR outputPtr, int64_t bytes) {
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> destination;
    source.SetGlobalBuffer(sourcePtr);
    destination.SetGlobalBuffer(outputPtr);
    const bool aligned = ((reinterpret_cast<uint64_t>(sourcePtr) |
                           reinterpret_cast<uint64_t>(outputPtr)) & 31) == 0;
    for (int64_t offset = 0; offset < bytes; offset += kChunkBytes) {
        const uint32_t length = bytes - offset < kChunkBytes ? bytes - offset : kChunkBytes;
        auto tile = queue.AllocTensor<uint8_t>();
        const bool full = aligned && length % 32 == 0;
        DataCopyExtParams transfer{1, length, 0, 0, 0};
        if (full) {
            DataCopy(tile, source[offset], length);
        } else {
            DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
            DataCopyPad(tile, source[offset], transfer, padding);
        }
        queue.EnQue(tile);
        auto ready = queue.DeQue<uint8_t>();
        if (full) {
            DataCopy(destination[offset], ready, length);
        } else {
            DataCopyPad(destination[offset], ready, transfer);
        }
        queue.FreeTensor(ready);
    }
}

template <typename Bits>
__aicore__ inline void copyStrided(GM_ADDR sourcePtr, GM_ADDR outputPtr,
                                  int64_t width, int64_t stride) {
    auto source = reinterpret_cast<__gm__ Bits *>(sourcePtr);
    auto destination = reinterpret_cast<__gm__ Bits *>(outputPtr);
    for (int64_t column = 0; column < width; ++column) {
        destination[column] = source[column * stride];
    }
}

extern "C" __global__ __aicore__ void embedding_general(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, EmbeddingMeta meta) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t quotient = meta.rows / cores;
    const int64_t remainder = meta.rows % cores;
    const int64_t start = core * quotient + (core < remainder ? core : remainder);
    const int64_t end = start + quotient + (core < remainder ? 1 : 0);
    const int64_t rowBytes = meta.width * meta.elementBytes;
    TPipe pipe;
    CopyQueue queue;
    pipe.InitBuffer(queue, 1, kChunkBytes);
    for (int64_t position = start; position < end; ++position) {
        const int64_t offset = indexOffset(position, meta);
        const int64_t row = meta.indexBytes == 8
            ? reinterpret_cast<__gm__ int64_t *>(indices)[offset]
            : reinterpret_cast<__gm__ int32_t *>(indices)[offset];
        GM_ADDR source = weight + row * meta.rowStride * meta.elementBytes;
        GM_ADDR destination = output + position * rowBytes;
        if (meta.columnStride == 1) {
            copyContiguous(queue, source, destination, rowBytes);
        } else if (meta.elementBytes == 1) {
            copyStrided<uint8_t>(source, destination, meta.width, meta.columnStride);
        } else if (meta.elementBytes == 2) {
            copyStrided<uint16_t>(source, destination, meta.width, meta.columnStride);
        } else if (meta.elementBytes == 4) {
            copyStrided<uint32_t>(source, destination, meta.width, meta.columnStride);
        } else if (meta.elementBytes == 8) {
            copyStrided<uint64_t>(source, destination, meta.width, meta.columnStride);
        } else {
            for (int64_t column = 0; column < meta.width; ++column) {
                for (int32_t byte = 0; byte < meta.elementBytes; ++byte) {
                    destination[column * meta.elementBytes + byte] =
                        source[column * meta.columnStride * meta.elementBytes + byte];
                }
            }
        }
    }
}
