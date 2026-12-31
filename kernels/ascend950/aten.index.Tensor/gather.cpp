#include "kernel_operator.h"
#include "tuning.h"

using namespace AscendC;

namespace {
struct Range {
    int64_t begin;
    int64_t count;
};

__aicore__ inline Range partition(int64_t total) {
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t base = total / cores;
    const int64_t extra = total % cores;
    return {core * base + (core < extra ? core : extra), base + (core < extra)};
}

class PayloadPipe {
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> output;
    int64_t previousOffset;
    uint32_t previousBytes = 0;

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR result, uint32_t capacity) {
        pipe.InitBuffer(queue, 2, capacity);
        source.SetGlobalBuffer((__gm__ uint8_t*)input);
        output.SetGlobalBuffer((__gm__ uint8_t*)result);
    }

    __aicore__ inline void Drain() {
        if (previousBytes == 0) return;
        auto ready = queue.DeQue<uint8_t>();
        DataCopy(output[previousOffset], ready, previousBytes);
        queue.FreeTensor(ready);
        previousBytes = 0;
    }

    __aicore__ inline void Push(int64_t from, int64_t to, uint32_t bytes) {
        auto buffer = queue.AllocTensor<uint8_t>();
        DataCopy(buffer, source[from], bytes);
        queue.EnQue(buffer);
        Drain();
        previousOffset = to;
        previousBytes = bytes;
    }
};

template <typename Index>
__aicore__ inline void gatherRows(GM_ADDR input, GM_ADDR indices, GM_ADDR result,
                                  int64_t extent, int64_t rows, int64_t rowBytes) {
    constexpr uint32_t capacity = 65536;
    constexpr uint32_t batch = 256;
    TPipe pipe;
    PayloadPipe payload;
    payload.Init(pipe, input, result, rowBytes < capacity ? (uint32_t)rowBytes : capacity);
    TQue<QuePosition::VECIN, 1> indexQueue;
    pipe.InitBuffer(indexQueue, 1, batch * sizeof(Index));
    GlobalTensor<Index> ids;
    ids.SetGlobalBuffer((__gm__ Index*)indices);
    const Range range = partition(rows);
    const int64_t end = range.begin + range.count;
    for (int64_t first = range.begin; first < end; first += batch) {
        const uint32_t length = end - first < batch ? (uint32_t)(end - first) : batch;
        auto local = indexQueue.AllocTensor<Index>();
        DataCopyExtParams params{1, (uint32_t)(length * sizeof(Index)), 0, 0, 0};
        DataCopyPadExtParams<Index> padding{false, 0, 0, 0};
        DataCopyPad(local, ids[first], params, padding);
        indexQueue.EnQue(local);
        auto cached = indexQueue.DeQue<Index>();
        for (uint32_t slot = 0; slot < length; ++slot) {
            int64_t index = cached.GetValue(slot);
            if (index < 0) index += extent;
            if (index < 0 || index >= extent) continue;
            const int64_t from = index * rowBytes;
            const int64_t to = (first + slot) * rowBytes;
            for (int64_t offset = 0; offset < rowBytes; offset += capacity) {
                const int64_t left = rowBytes - offset;
                payload.Push(from + offset, to + offset, left < capacity ? (uint32_t)left : capacity);
            }
        }
        indexQueue.FreeTensor(cached);
    }
    payload.Drain();
}
}

extern "C" __global__ __aicore__ void wide_gather(GM_ADDR input, GM_ADDR indices, GM_ADDR result,
                                                 int64_t extent, int64_t rows, int64_t rowBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int64_t tile = KANON_TUNE_TILE_BYTES;
    const int64_t perRow = 1 + (rowBytes - 1) / tile;
    const Range range = partition(rows * perRow);
    int64_t row = range.begin / perRow;
    int64_t offset = (range.begin - row * perRow) * tile;
    int64_t destination = row * rowBytes + offset;
    GlobalTensor<int64_t> ids;
    ids.SetGlobalBuffer((__gm__ int64_t*)indices);
    TPipe pipe;
    PayloadPipe payload;
    payload.Init(pipe, input, result, tile);
    int64_t remaining = range.count;
    while (remaining > 0) {
        int64_t index = ids.GetValue(row);
        if (index < 0) index += extent;
        if (index < 0 || index >= extent) break;
        const int64_t source = index * rowBytes;
        do {
            const int64_t left = rowBytes - offset;
            const uint32_t bytes = left < tile ? (uint32_t)left : (uint32_t)tile;
            payload.Push(source + offset, destination, bytes);
            destination += bytes;
            offset += bytes;
            --remaining;
        } while (offset < rowBytes && remaining > 0);
        ++row;
        offset = 0;
    }
    payload.Drain();
}

extern "C" __global__ __aicore__ void row_gather(GM_ADDR input, GM_ADDR indices, GM_ADDR result,
                                                int64_t extent, int64_t rows, int64_t rowBytes,
                                                int32_t indexBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (indexBytes == 8) {
        gatherRows<int64_t>(input, indices, result, extent, rows, rowBytes);
    } else {
        gatherRows<int32_t>(input, indices, result, extent, rows, rowBytes);
    }
}
