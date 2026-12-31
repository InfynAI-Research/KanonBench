#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Synchronize() {
    auto eventId = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

template <typename Payload>
__aicore__ inline void LoadPacked(LocalTensor<Payload> local, GlobalTensor<Payload> global,
                                  uint32_t count) {
    uint32_t bytes = count * sizeof(Payload);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<Payload> padding{false, 0, 0, 0};
        DataCopyPad(local, global, params, padding);
    }
}

class RowGather {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> sourceQueue;
    TQue<QuePosition::VECIN, 2> indexQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> offsetBuffer;
    GlobalTensor<float> source;
    GlobalTensor<int64_t> indices;
    GlobalTensor<float> output;
    int64_t rows;
    uint32_t sourceWidth;
    uint32_t indexWidth;

    __aicore__ inline uint32_t TileRows(int64_t row) {
        return rows - row < 32 ? static_cast<uint32_t>(rows - row) : 32;
    }

    __aicore__ inline void Load(int64_t row) {
        uint32_t height = TileRows(row);
        auto localIndex = indexQueue.AllocTensor<int64_t>();
        auto localSource = sourceQueue.AllocTensor<float>();
        LoadPacked(localIndex, indices[row * indexWidth], height * indexWidth);
        indexQueue.EnQue(localIndex);
        LoadPacked(localSource, source[row * sourceWidth], height * sourceWidth);
        sourceQueue.EnQue(localSource);
    }

    __aicore__ inline void Compute(uint32_t height) {
        auto localIndex = indexQueue.DeQue<int64_t>();
        auto offsets = offsetBuffer.Get<uint32_t>();
        Synchronize<HardEvent::MTE2_S>();
        Synchronize<HardEvent::V_S>();
        uint32_t position = 0;
        for (uint32_t row = 0; row < height; ++row) {
            uint32_t base = row * sourceWidth;
            for (uint32_t column = 0; column < indexWidth; ++column) {
                int64_t selected = localIndex.GetValue(position);
                if (static_cast<uint64_t>(selected) >= sourceWidth) {
                    trap();
                    return;
                }
                offsets.SetValue(position, (base + static_cast<uint32_t>(selected)) * 4);
                ++position;
            }
        }
        Synchronize<HardEvent::S_V>();
        indexQueue.FreeTensor(localIndex);
        auto localSource = sourceQueue.DeQue<float>();
        auto localOutput = outputQueue.AllocTensor<float>();
        Gather(localOutput, localSource, offsets, 0u, position);
        outputQueue.EnQue(localOutput);
        sourceQueue.FreeTensor(localSource);
    }

    __aicore__ inline void Store(int64_t row) {
        auto localOutput = outputQueue.DeQue<float>();
        uint32_t count = TileRows(row) * indexWidth;
        auto destination = output[row * indexWidth];
        if ((count & 7) == 0) {
            DataCopy(destination, localOutput, count);
        } else {
            DataCopyExtParams params{1, count * 4, 0, 0, 0};
            DataCopyPad(destination, localOutput, params);
        }
        outputQueue.FreeTensor(localOutput);
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR idx, GM_ADDR dst, int64_t rowCount,
                               uint32_t srcWidth, uint32_t idxWidth) {
        rows = rowCount;
        sourceWidth = srcWidth;
        indexWidth = idxWidth;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src), rows * sourceWidth);
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(idx), rows * indexWidth);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst), rows * indexWidth);
        pipe.InitBuffer(sourceQueue, 2, 32 * sourceWidth * 4);
        pipe.InitBuffer(indexQueue, 2, 32 * indexWidth * 8);
        pipe.InitBuffer(outputQueue, 2, 32 * indexWidth * 4);
        pipe.InitBuffer(offsetBuffer, 256 * 4);
        int64_t tiles = (rows - 1) / 32 + 1;
        int64_t block = GetBlockIdx();
        int64_t blocks = GetBlockNum();
        int64_t first = tiles * block / blocks;
        int64_t end = tiles * (block + 1) / blocks;
        Load(first * 32);
        for (int64_t tile = first; tile < end; ++tile) {
            if (tile + 1 < end) Load((tile + 1) * 32);
            Compute(TileRows(tile * 32));
            Store(tile * 32);
        }
    }
};

extern "C" __global__ __aicore__ void gather_tiled(
    GM_ADDR source, GM_ADDR indices, GM_ADDR output, int64_t rows,
    uint32_t sourceWidth, uint32_t indexWidth) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RowGather kernel;
    kernel.Run(source, indices, output, rows, sourceWidth, indexWidth);
}
