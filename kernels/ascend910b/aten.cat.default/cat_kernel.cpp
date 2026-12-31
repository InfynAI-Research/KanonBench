#include "kernel_operator.h"
#include "tuning.h"

using namespace AscendC;

namespace {
using CopyQueue = TQueBind<TPosition::VECIN, TPosition::VECOUT, 2>;

struct CopyStream {
    CopyQueue queue;
    GlobalTensor<uint8_t> output;
    uint64_t pendingOffset = 0;
    uint32_t pendingBytes = 0;

    __aicore__ inline void Init(TPipe &pipe, GM_ADDR dst, uint32_t capacity) {
        output.SetGlobalBuffer(dst);
        pipe.InitBuffer(queue, 2, capacity);
    }

    __aicore__ inline void Drain() {
        if (pendingBytes != 0) {
            auto buffer = queue.DeQue<uint8_t>();
            DataCopy(output[pendingOffset], buffer, pendingBytes);
            queue.FreeTensor(buffer);
            pendingBytes = 0;
        }
    }

    __aicore__ inline void Push(LocalTensor<uint8_t> &buffer, uint64_t offset, uint32_t bytes) {
        queue.EnQue(buffer);
        Drain();
        pendingOffset = offset;
        pendingBytes = bytes;
    }

    __aicore__ inline void Copy(GlobalTensor<uint8_t> &source, uint64_t srcOffset,
                                uint64_t dstOffset, uint32_t bytes) {
        auto buffer = queue.AllocTensor<uint8_t>();
        DataCopy(buffer, source[srcOffset], bytes);
        Push(buffer, dstOffset, bytes);
    }
};

template <uint32_t TileBytes>
__aicore__ inline void Append(GM_ADDR prefix, GM_ADDR suffix, GM_ADDR dst, uint64_t groups,
                              uint64_t prefixBytes, uint64_t appendBytes,
                              uint64_t prefixPitch, uint64_t appendPitch) {
    static_assert(TileBytes % 256 == 0 && TileBytes <= 65536);
    TPipe pipe;
    CopyStream stream;
    stream.Init(pipe, dst, TileBytes);
    GlobalTensor<uint8_t> first, second;
    second.SetGlobalBuffer(suffix);
    const uint64_t step = GetBlockNum();
    if (prefixBytes == 0) {
        for (uint64_t group = GetBlockIdx(); group < groups; group += step) {
            for (uint64_t offset = 0; offset < appendBytes; offset += TileBytes) {
                uint32_t bytes = appendBytes - offset < TileBytes ? appendBytes - offset : TileBytes;
                stream.Copy(second, group * appendPitch + offset, group * appendBytes + offset, bytes);
            }
        }
        stream.Drain();
        return;
    }
    first.SetGlobalBuffer(prefix);
    const uint64_t tiles = (prefixBytes - 1) / TileBytes + 1;
    const uint64_t jobs = groups * tiles;
    for (uint64_t job = GetBlockIdx(); job < jobs; job += step) {
        const uint64_t group = job / tiles;
        const uint64_t offset = (job - group * tiles) * TileBytes;
        const uint64_t base = group * (prefixBytes + appendBytes);
        const uint64_t remaining = prefixBytes - offset;
        stream.Copy(first, group * prefixPitch + offset, base + offset,
                    remaining < TileBytes ? remaining : TileBytes);
        if (remaining <= TileBytes) {
            for (uint64_t tail = 0; tail < appendBytes; tail += TileBytes) {
                uint32_t bytes = appendBytes - tail < TileBytes ? appendBytes - tail : TileBytes;
                stream.Copy(second, group * appendPitch + tail, base + prefixBytes + tail, bytes);
            }
        }
    }
    stream.Drain();
}

__aicore__ inline void JoinRows(GM_ADDR left, GM_ADDR right, GM_ADDR dst, uint64_t groups,
                                uint64_t rows, uint32_t leftBytes, uint32_t rightBytes,
                                uint64_t leftGroup, uint64_t rightGroup,
                                uint64_t leftPitch, uint64_t rightPitch, uint32_t tileRows) {
    TPipe pipe;
    CopyStream stream;
    const uint32_t width = leftBytes + rightBytes;
    stream.Init(pipe, dst, tileRows * width);
    GlobalTensor<uint8_t> first, second;
    first.SetGlobalBuffer(left);
    second.SetGlobalBuffer(right);
    const uint64_t tiles = (rows - 1) / tileRows + 1;
    const uint64_t jobs = groups * tiles;
    for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        const uint64_t group = job / tiles;
        const uint64_t row = (job - group * tiles) * tileRows;
        const uint16_t count = rows - row < tileRows ? rows - row : tileRows;
        auto buffer = stream.queue.AllocTensor<uint8_t>();
        DataCopyParams leftDesc(count, leftBytes / 32, (leftPitch - leftBytes) / 32, rightBytes / 32);
        DataCopyParams rightDesc(count, rightBytes / 32, (rightPitch - rightBytes) / 32, leftBytes / 32);
        DataCopy(buffer, first[group * leftGroup + row * leftPitch], leftDesc);
        DataCopy(buffer[leftBytes], second[group * rightGroup + row * rightPitch], rightDesc);
        stream.Push(buffer, (group * rows + row) * width, count * width);
    }
    stream.Drain();
}

__aicore__ inline void JoinExact(GM_ADDR left, GM_ADDR right, GM_ADDR dst, uint64_t groups,
                                 uint64_t rows, uint32_t leftBytes, uint32_t rightBytes,
                                 uint64_t leftGroup, uint64_t rightGroup,
                                 uint64_t leftPitch, uint64_t rightPitch) {
    TPipe pipe;
    CopyQueue queue;
    const uint32_t split = (leftBytes + 31) & ~31U;
    const uint32_t capacity = split + ((rightBytes + 31) & ~31U);
    pipe.InitBuffer(queue, 1, capacity);
    GlobalTensor<uint8_t> first, second, output;
    first.SetGlobalBuffer(left);
    second.SetGlobalBuffer(right);
    output.SetGlobalBuffer(dst);
    DataCopyExtParams leftDesc{1, leftBytes, 0, 0, 0};
    DataCopyExtParams rightDesc{1, rightBytes, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    for (uint64_t index = GetBlockIdx(); index < groups * rows; index += GetBlockNum()) {
        const uint64_t group = index / rows;
        const uint64_t row = index - group * rows;
        const uint64_t offset = index * (leftBytes + rightBytes);
        auto buffer = queue.AllocTensor<uint8_t>();
        DataCopyPad(buffer, first[group * leftGroup + row * leftPitch], leftDesc, pad);
        DataCopyPad(buffer[split], second[group * rightGroup + row * rightPitch], rightDesc, pad);
        queue.EnQue(buffer);
        auto ready = queue.DeQue<uint8_t>();
        DataCopyPad(output[offset], ready, leftDesc);
        DataCopyPad(output[offset + leftBytes], ready[split], rightDesc);
        queue.FreeTensor(ready);
    }
}
}

extern "C" __global__ __aicore__ void cat_append(GM_ADDR prefix, GM_ADDR suffix, GM_ADDR dst,
    uint64_t groups, uint64_t prefixBytes, uint64_t appendBytes, uint64_t prefixPitch, uint64_t appendPitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t denseTileBytes = 65536;
    const uint64_t blocks = GetBlockNum();
    if (prefixPitch == prefixBytes && prefixBytes != 0 && groups != 0 &&
        prefixBytes / denseTileBytes >= (blocks - 1) / groups + 1) {
        Append<denseTileBytes>(prefix, suffix, dst, groups, prefixBytes, appendBytes,
                               prefixPitch, appendPitch);
        return;
    }
    Append<KANON_TUNE_TILE_BYTES>(prefix, suffix, dst, groups, prefixBytes, appendBytes, prefixPitch, appendPitch);
}

extern "C" __global__ __aicore__ void cat_rows(GM_ADDR left, GM_ADDR right, GM_ADDR dst,
    uint64_t groups, uint64_t rows, uint32_t leftBytes, uint32_t rightBytes,
    uint64_t leftGroup, uint64_t rightGroup, uint64_t leftPitch, uint64_t rightPitch, uint32_t tileRows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tileRows != 0) {
        JoinRows(left, right, dst, groups, rows, leftBytes, rightBytes, leftGroup, rightGroup,
                 leftPitch, rightPitch, tileRows);
    } else {
        JoinExact(left, right, dst, groups, rows, leftBytes, rightBytes, leftGroup, rightGroup,
                  leftPitch, rightPitch);
    }
}
