#include "kernel_operator.h"
using namespace AscendC;

class PermutedPad {
    static constexpr uint32_t rows = 64;
    static constexpr uint32_t columns = 128;
    static constexpr uint32_t pitch = rows + 8;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inputQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> offsets;
    GlobalTensor<float> src;
    GlobalTensor<float> dst;

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, int64_t length,
                              int64_t expanded, int64_t width, int64_t batches) {
        src.SetGlobalBuffer((__gm__ float*)input);
        dst.SetGlobalBuffer((__gm__ float*)output);
        pipe.InitBuffer(inputQueue, 1, columns * pitch * sizeof(float));
        pipe.InitBuffer(outputQueue, 1, rows * columns * sizeof(float));
        pipe.InitBuffer(offsets, rows * columns * sizeof(uint32_t));
        auto indices = offsets.Get<uint32_t>();
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = 0; col < columns; ++col) {
                indices.SetValue(row * columns + col, (col * pitch + row) * sizeof(float));
            }
        }
        auto event = pipe.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        const int64_t rowTiles = (expanded + rows - 1) / rows;
        const int64_t colTiles = (width + columns - 1) / columns;
        const int64_t total = batches * rowTiles * colTiles;
        for (int64_t tile = GetBlockIdx(); tile < total; tile += GetBlockNum()) {
            const int64_t batch = tile / (rowTiles * colTiles);
            const int64_t row = tile / colTiles % rowTiles * rows;
            const int64_t col = tile % colTiles * columns;
            const uint32_t height = expanded - row < rows ? expanded - row : rows;
            const uint32_t span = width - col < columns ? width - col : columns;
            const uint32_t valid = row >= length ? 0 : (length - row < height ? length - row : height);
            auto result = outputQueue.AllocTensor<float>();
            if (valid) {
                auto strips = inputQueue.AllocTensor<float>();
                DataCopyExtParams load;
                load.blockCount = span;
                load.blockLen = valid * sizeof(float);
                load.srcStride = (length - valid) * sizeof(float);
                load.dstStride = (pitch - ((valid + 7) / 8) * 8) / 8;
                DataCopyPad(strips, src[(batch * width + col) * length + row],
                            load, DataCopyPadExtParams<float>{});
                inputQueue.EnQue(strips);
                auto loaded = inputQueue.DeQue<float>();
                Gather(result, loaded, indices, 0u, valid * columns);
                inputQueue.FreeTensor(loaded);
            }
            if (valid < height) {
                Duplicate(result[valid * columns], 0.0f, static_cast<int32_t>((height - valid) * columns));
            }
            outputQueue.EnQue(result);
            auto ready = outputQueue.DeQue<float>();
            DataCopyExtParams store;
            store.blockCount = height;
            store.blockLen = span * sizeof(float);
            store.srcStride = (columns - ((span + 7) / 8) * 8) / 8;
            store.dstStride = (width - span) * sizeof(float);
            DataCopyPad(dst[(batch * expanded + row) * width + col], ready, store);
            outputQueue.FreeTensor(ready);
        }
    }
};

extern "C" __global__ __aicore__ void permuted_pad(GM_ADDR input, GM_ADDR output,
    int64_t length, int64_t expanded, int64_t width, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PermutedPad kernel;
    kernel.Run(input, output, length, expanded, width, batches);
}
