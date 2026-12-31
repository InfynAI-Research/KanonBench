#include "kernel_operator.h"
#include "config.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileBytes = KANON_TUNE_TILE_BYTES;

class SegmentStream {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR destination, uint32_t capacity = tileBytes) {
        output.SetGlobalBuffer(destination);
        chunkBytes = capacity;
        pipe.InitBuffer(queue, 2, capacity);
    }

    __aicore__ inline void Push(const GlobalTensor<uint8_t> &source, uint64_t sourceOffset,
                                uint64_t destinationOffset, uint64_t remaining) {
        const uint32_t length = remaining < tileBytes ? static_cast<uint32_t>(remaining) : tileBytes;
        uint32_t copied = 0;
        while (copied < length) {
            const uint32_t available = length - copied;
            const uint32_t count = available < chunkBytes ? available : chunkBytes;
            auto local = queue.AllocTensor<uint8_t>();
            DataCopy(local, source[sourceOffset + copied], count);
            Submit(local, destinationOffset + copied, count);
            copied += count;
        }
    }

    __aicore__ inline void PushRows(const GlobalTensor<uint8_t> &left,
                                    const GlobalTensor<uint8_t> &right, uint64_t destinationOffset,
                                    uint32_t firstBytes, uint32_t secondBytes, uint32_t firstPitch,
                                    uint32_t secondPitch, uint16_t rows) {
        auto local = queue.AllocTensor<uint8_t>();
        DataCopyParams firstCopy(rows, firstBytes / 32, (firstPitch - firstBytes) / 32, secondBytes / 32);
        DataCopyParams secondCopy(rows, secondBytes / 32, (secondPitch - secondBytes) / 32, firstBytes / 32);
        DataCopy(local, left, firstCopy);
        DataCopy(local[firstBytes], right, secondCopy);
        Submit(local, destinationOffset, rows * (firstBytes + secondBytes));
    }

    __aicore__ inline void Submit(LocalTensor<uint8_t> &local, uint64_t destinationOffset, uint32_t length) {
        queue.EnQue(local);
        if (pendingLength != 0) {
            Drain();
        }
        pendingOffset = destinationOffset;
        pendingLength = length;
    }

    __aicore__ inline void Drain() {
        auto local = queue.DeQue<uint8_t>();
        DataCopy(output[pendingOffset], local, pendingLength);
        queue.FreeTensor(local);
    }

private:
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    GlobalTensor<uint8_t> output;
    uint32_t chunkBytes = tileBytes;
    uint64_t pendingOffset = 0;
    uint32_t pendingLength = 0;
};
}

extern "C" __global__ __aicore__ void cat_stream(
    GM_ADDR first, GM_ADDR second, GM_ADDR destination, uint64_t firstBytes,
    uint64_t secondBytes, uint64_t groups, uint64_t firstPitch, uint64_t secondPitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SegmentStream stream;
    GlobalTensor<uint8_t> left, right;
    left.SetGlobalBuffer(first);
    right.SetGlobalBuffer(second);
    const uint64_t firstTiles = (firstBytes - 1) / tileBytes + 1;
    const uint64_t secondTiles = (secondBytes - 1) / tileBytes + 1;
    const bool append = secondTiles == 1;
    const uint64_t tilesPerGroup = firstTiles + (append ? 0 : secondTiles);
    const uint64_t totalTiles = groups * tilesPerGroup;
    const uint64_t step = GetBlockNum();
    if (GetBlockIdx() >= totalTiles) {
        return;
    }
    uint32_t capacity = tileBytes;
    if (firstPitch == firstBytes && secondPitch == secondBytes) {
        const uint64_t unassigned = totalTiles - GetBlockIdx();
        if (unassigned <= step) {
            capacity = tileBytes / 4;
        } else if (unassigned <= 3 * step) {
            capacity = tileBytes / 2;
        }
    }
    stream.Init(pipe, destination, capacity);
    for (uint64_t task = GetBlockIdx(); task < totalTiles; task += step) {
        const uint64_t group = task / tilesPerGroup;
        const uint64_t tile = task - group * tilesPerGroup;
        const uint64_t base = group * (firstBytes + secondBytes);
        if (tile < firstTiles) {
            const uint64_t offset = tile * tileBytes;
            stream.Push(left, group * firstPitch + offset, base + offset, firstBytes - offset);
            if (append && tile + 1 == firstTiles) {
                stream.Push(right, group * secondPitch, base + firstBytes, secondBytes);
            }
        } else {
            const uint64_t offset = (tile - firstTiles) * tileBytes;
            stream.Push(right, group * secondPitch + offset, base + firstBytes + offset,
                        secondBytes - offset);
        }
    }
    stream.Drain();
}

extern "C" __global__ __aicore__ void cat_rows(
    GM_ADDR first, GM_ADDR second, GM_ADDR destination, uint32_t firstBytes, uint32_t secondBytes,
    uint32_t firstPitch, uint32_t secondPitch, uint64_t runs, uint64_t runRows,
    uint64_t firstRunPitch, uint64_t secondRunPitch, uint32_t slabRows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SegmentStream stream;
    const uint32_t rowBytes = firstBytes + secondBytes;
    stream.Init(pipe, destination, slabRows * rowBytes);
    GlobalTensor<uint8_t> left, right;
    left.SetGlobalBuffer(first);
    right.SetGlobalBuffer(second);
    const uint64_t slabs = (runRows - 1) / slabRows + 1;
    const uint64_t tasks = runs * slabs;
    if (GetBlockIdx() >= tasks) {
        return;
    }
    for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint64_t run = task / slabs;
        const uint64_t row = (task - run * slabs) * slabRows;
        const uint16_t count = runRows - row < slabRows ? runRows - row : slabRows;
        stream.PushRows(left[run * firstRunPitch + row * firstPitch],
                        right[run * secondRunPitch + row * secondPitch],
                        (run * runRows + row) * rowBytes, firstBytes, secondBytes,
                        firstPitch, secondPitch, count);
    }
    stream.Drain();
}
