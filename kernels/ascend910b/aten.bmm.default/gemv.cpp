#include "kernel_operator.h"
#include "tuning.h"

using namespace AscendC;

namespace {
constexpr int32_t Rows = KANON_TUNE_ROWS;
constexpr int32_t TileK = KANON_TUNE_TILE_K;
constexpr int32_t MaxK = 4096;
constexpr int32_t PartialPitch = 8;
constexpr int32_t PanelPitch = MaxK / TileK;
static_assert(Rows == 8 || Rows == 16);
static_assert(TileK == 256 || TileK == 512);
static_assert(Rows * PanelPitch * sizeof(float) <= 8192);

class BatchedGemv {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> matrixQueue;
    TQue<QuePosition::VECIN, 1> rhsQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> rhsBuffer;
    TBuf<QuePosition::VECCALC> productBuffer;
    TBuf<QuePosition::VECCALC> partialBuffer;
    TBuf<QuePosition::VECCALC> panelBuffer;
    TBuf<QuePosition::VECCALC> totalBuffer;
    GlobalTensor<bfloat16_t> matrix;
    GlobalTensor<bfloat16_t> rhs;
    GlobalTensor<bfloat16_t> output;
    int32_t width;

    __aicore__ inline void CacheRhs(int64_t batch) {
        auto input = rhsQueue.AllocTensor<bfloat16_t>();
        DataCopy(input, rhs[batch * width], width);
        rhsQueue.EnQue(input);
        auto ready = rhsQueue.DeQue<bfloat16_t>();
        PipeBarrier<PIPE_V>();
        Cast(rhsBuffer.Get<float>(), ready, RoundMode::CAST_NONE, width);
        rhsQueue.FreeTensor(ready);
    }

    __aicore__ inline void LoadPanel(int64_t rowBase, int32_t active, int32_t start) {
        const int32_t length = width - start < TileK ? width - start : TileK;
        auto input = matrixQueue.AllocTensor<bfloat16_t>();
        auto source = matrix[rowBase * width + start];
        if (length == width) {
            DataCopy(input, source, active * length);
        } else {
            DataCopyParams params{static_cast<uint16_t>(active),
                                  static_cast<uint16_t>(length / 16),
                                  static_cast<uint16_t>((width - length) / 16), 0};
            DataCopy(input, source, params);
        }
        matrixQueue.EnQue(input);
    }

    __aicore__ inline void ComputePanel(int32_t active, int32_t start) {
        const int32_t length = width - start < TileK ? width - start : TileK;
        const int32_t groups = (length + 63) / 64;
        const uint8_t rowStride = static_cast<uint8_t>(length / 8);
        auto input = matrixQueue.DeQue<bfloat16_t>();
        auto product = productBuffer.Get<float>();
        auto cached = rhsBuffer.Get<float>();
        auto partial = partialBuffer.Get<float>();
        auto panels = panelBuffer.Get<float>();
        PipeBarrier<PIPE_V>();
        Cast(product, input, RoundMode::CAST_NONE, active * length);
        matrixQueue.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams repeat{1, 1, 1, rowStride, rowStride, 0};
        for (int32_t offset = 0; offset < length; offset += 64) {
            const int32_t lanes = length - offset < 64 ? length - offset : 64;
            Mul(product[offset], product[offset], cached[start + offset],
                static_cast<uint64_t>(lanes), static_cast<uint8_t>(active), repeat);
        }
        PipeBarrier<PIPE_V>();
        if (length == 512) {
            WholeReduceSum(partial, product, 64, active * PartialPitch, 1, 1, 8);
        } else {
            for (int32_t group = 0; group < groups; ++group) {
                const int32_t offset = group * 64;
                const int32_t lanes = length - offset < 64 ? length - offset : 64;
                WholeReduceSum(partial[group], product[offset], lanes, active,
                               PartialPitch, 1, rowStride);
            }
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(panels[start / TileK], partial, groups, active, PanelPitch, 1, 1);
    }

    __aicore__ inline void StoreRows(int64_t rowBase, int32_t active, int32_t panelCount) {
        auto totals = totalBuffer.Get<float>();
        auto panels = panelBuffer.Get<float>();
        PipeBarrier<PIPE_V>();
        WholeReduceSum(totals, panels, panelCount, active, 1, 1, PanelPitch / 8);
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        PipeBarrier<PIPE_V>();
        Cast(result, totals, RoundMode::CAST_RINT, active);
        outputQueue.EnQue(result);
        auto ready = outputQueue.DeQue<bfloat16_t>();
        if (active == 16 && (rowBase & 15) == 0) {
            DataCopy(output[rowBase], ready, 16);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(active * 2), 0, 0, 0};
            DataCopyPad(output[rowBase], ready, params);
        }
        outputQueue.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                               int64_t batches, int64_t rows, int32_t contraction) {
        width = contraction;
        matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(left));
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(right));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(result));
        pipe.InitBuffer(matrixQueue, 2, Rows * TileK * sizeof(bfloat16_t));
        pipe.InitBuffer(rhsQueue, 1, MaxK * sizeof(bfloat16_t));
        pipe.InitBuffer(outputQueue, 2, 32);
        pipe.InitBuffer(rhsBuffer, MaxK * sizeof(float));
        pipe.InitBuffer(productBuffer, Rows * TileK * sizeof(float));
        pipe.InitBuffer(partialBuffer, Rows * PartialPitch * sizeof(float));
        pipe.InitBuffer(panelBuffer, Rows * PanelPitch * sizeof(float));
        pipe.InitBuffer(totalBuffer, Rows * sizeof(float));

        const int64_t tilesPerBatch = 1 + (rows - 1) / Rows;
        const int64_t tiles = batches * tilesPerBatch;
        const int64_t blocks = GetBlockNum();
        const int64_t block = GetBlockIdx();
        const int64_t regular = tiles / blocks;
        const int64_t extra = tiles % blocks;
        const int64_t begin = block * regular + (block < extra ? block : extra);
        const int64_t end = begin + regular + (block < extra ? 1 : 0);
        const int32_t panelCount = (width + TileK - 1) / TileK;
        int64_t cachedBatch = -1;
        for (int64_t tile = begin; tile < end; ++tile) {
            const int64_t batch = tile / tilesPerBatch;
            const int64_t row = (tile - batch * tilesPerBatch) * Rows;
            const int64_t rowBase = batch * rows + row;
            const int32_t active = rows - row < Rows ? static_cast<int32_t>(rows - row) : Rows;
            if (batch != cachedBatch) {
                CacheRhs(batch);
                cachedBatch = batch;
            }
            LoadPanel(rowBase, active, 0);
            for (int32_t start = 0; start < width; start += TileK) {
                if (start + TileK < width) {
                    LoadPanel(rowBase, active, start + TileK);
                }
                ComputePanel(active, start);
            }
            StoreRows(rowBase, active, panelCount);
        }
    }
};
}

extern "C" __global__ __aicore__ void bf16_gemv(GM_ADDR left, GM_ADDR right, GM_ADDR result,
                                               int64_t batches, int64_t rows, int32_t contraction) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    BatchedGemv kernel;
    kernel.Run(left, right, result, batches, rows, contraction);
}
