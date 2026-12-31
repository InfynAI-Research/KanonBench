#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void embedding_row_direct(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, int64_t rowBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 16384;
    constexpr int32_t event = 0;
    const int64_t row = *reinterpret_cast<__gm__ int64_t *>(indices);
    const int64_t offset = row * rowBytes;
    const uint32_t count = static_cast<uint32_t>(rowBytes);
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> destination;
    source.SetGlobalBuffer(weight + offset);
    destination.SetGlobalBuffer(output);
    LocalTensor<uint8_t> payload(TPosition::VECCALC, 0, capacity);
    DataCopy(payload, source, count);
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    DataCopy(destination, payload, count);
}

extern "C" __global__ __aicore__ void embedding_row_dma(
    GM_ADDR weight, GM_ADDR indices, GM_ADDR output, int64_t rowBytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileBytes = 16384;
    const int64_t row = *reinterpret_cast<__gm__ int64_t *>(indices);
    const int64_t units = rowBytes / 256;
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t begin = units * core / cores * 256;
    const int64_t end = units * (core + 1) / cores * 256;

    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> destination;
    source.SetGlobalBuffer(weight + row * rowBytes);
    destination.SetGlobalBuffer(output);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> queue;
    pipe.InitBuffer(queue, 1, tileBytes);
    for (int64_t offset = begin; offset < end; offset += tileBytes) {
        const uint32_t count = end - offset < tileBytes ? end - offset : tileBytes;
        auto payload = queue.AllocTensor<uint8_t>();
        DataCopy(payload, source[offset], count);
        queue.EnQue(payload);
        auto ready = queue.DeQue<uint8_t>();
        DataCopy(destination[offset], ready, count);
        queue.FreeTensor(ready);
    }
}
