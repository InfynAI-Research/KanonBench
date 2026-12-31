#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t headTile = 64;
constexpr uint32_t depthTile = 128;
constexpr uint32_t inputPitch = headTile + 8;
constexpr uint32_t elements = headTile * depthTile;
constexpr uint32_t gatherHeads = 32;

struct TileInfo {
    int64_t srcBase;
    int64_t dstBase;
    uint16_t validHeads;
    uint16_t validDepth;
};

struct TileLayout {
    int64_t channels, heads, rows, depth, headTiles, depthTiles;
    int64_t batchStride, channelStride, rowStride, depthStride;

    __aicore__ inline TileInfo Describe(int64_t index) const {
        const int64_t offset = index % depthTiles * depthTile;
        const int64_t head = index / depthTiles % headTiles * headTile;
        const int64_t row = index / depthTiles / headTiles % rows;
        const int64_t group = index / depthTiles / headTiles / rows;
        const int64_t srcBase = group / channels * batchStride + group % channels * channelStride +
                                row * rowStride + offset * depthStride + head;
        const int64_t dstBase = ((group * heads + head) * rows + row) * depth + offset;
        const uint16_t validHeads = heads - head < headTile ? heads - head : headTile;
        const uint16_t validDepth = depth - offset < depthTile ? depth - offset : depthTile;
        return {srcBase, dstBase, validHeads, validDepth};
    }
};

class NnPack {
    TQue<TPosition::VECIN, 2> inputQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> indexBuffer;
    GlobalTensor<float> input, packed;

public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR src, GM_ADDR dst) {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        packed.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        pipe.InitBuffer(inputQueue, 2, depthTile * inputPitch * sizeof(float));
        pipe.InitBuffer(outputQueue, 2, elements * sizeof(float));
        pipe.InitBuffer(indexBuffer, gatherHeads * depthTile * sizeof(uint32_t));
        auto indices = indexBuffer.Get<uint32_t>();
        for (uint32_t head = 0; head < gatherHeads; ++head) {
            for (uint32_t pos = 0; pos < depthTile; ++pos) {
                indices.SetValue(head * depthTile + pos, (pos * inputPitch + head) * sizeof(float));
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline void Load(const TileInfo &tile, int64_t srcPitch) {
        auto source = inputQueue.AllocTensor<float>();
        DataCopyParams load(tile.validDepth, tile.validHeads / 8, (srcPitch - tile.validHeads) / 8,
                            (inputPitch - tile.validHeads) / 8);
        DataCopy(source, input[tile.srcBase], load);
        inputQueue.EnQue(source);
    }

    __aicore__ inline void GatherTile(const TileInfo &tile) {
        auto local = inputQueue.DeQue<float>();
        auto transposed = outputQueue.AllocTensor<float>();
        auto indices = indexBuffer.Get<uint32_t>();
        for (uint32_t groupHead = 0; groupHead < tile.validHeads; groupHead += gatherHeads) {
            const uint32_t remaining = tile.validHeads - groupHead;
            const uint32_t groupSize = remaining < gatherHeads ? remaining : gatherHeads;
            Gather(transposed[groupHead * depthTile], local[groupHead], indices, 0,
                   groupSize * depthTile);
        }
        outputQueue.EnQue(transposed);
        inputQueue.FreeTensor(local);
    }

    __aicore__ inline void Store(const TileInfo &tile, int64_t dstPitch) {
        auto result = outputQueue.DeQue<float>();
        DataCopyParams store(tile.validHeads, tile.validDepth / 8, (depthTile - tile.validDepth) / 8,
                             (dstPitch - tile.validDepth) / 8);
        DataCopy(packed[tile.dstBase], result, store);
        outputQueue.FreeTensor(result);
    }
};
}

extern "C" __global__ __aicore__ void einsum_nn_pack(
    GM_ADDR src, GM_ADDR dst, int64_t batches, int64_t channels, int64_t heads,
    int64_t rows, int64_t depth, int64_t batchStride, int64_t channelStride,
    int64_t rowStride, int64_t depthStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    NnPack pack;
    pack.Init(pipe, src, dst);
    const int64_t headTiles = (heads + headTile - 1) / headTile;
    const int64_t depthTiles = (depth + depthTile - 1) / depthTile;
    const int64_t count = batches * channels * rows * headTiles * depthTiles;
    const int64_t first = GetBlockIdx();
    const int64_t step = GetBlockNum();
    if (first >= count) return;
    const TileLayout layout{channels, heads, rows, depth, headTiles, depthTiles,
                            batchStride, channelStride, rowStride, depthStride};
    const int64_t dstPitch = rows * depth;
    TileInfo previous = layout.Describe(first);
    pack.Load(previous, depthStride);
    int64_t index = first + step;
    if (index >= count) {
        pack.GatherTile(previous);
        pack.Store(previous, dstPitch);
        return;
    }
    TileInfo current = layout.Describe(index);
    pack.Load(current, depthStride);
    pack.GatherTile(previous);

    for (index += step; index < count; index += step) {
        const TileInfo next = layout.Describe(index);
        pack.Load(next, depthStride);
        pack.GatherTile(current);
        pack.Store(previous, dstPitch);
        previous = current;
        current = next;
    }

    pack.GatherTile(current);
    pack.Store(previous, dstPitch);
    pack.Store(current, dstPitch);
}
