#include "kernel_operator.h"
#include "sub_dma.h"

extern "C" __global__ __aicore__ void sub_spans(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output,
                                                int64_t rows, int64_t width, int64_t stride,
                                                uint32_t broadcast) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> leftQueue, rightQueue;
    TQue<QuePosition::VECOUT, 2> resultQueue;
    pipe.InitBuffer(leftQueue, 2, TILE * sizeof(float));
    pipe.InitBuffer(rightQueue, 2, TILE * sizeof(float));
    pipe.InitBuffer(resultQueue, 2, TILE * sizeof(float));
    GlobalTensor<float> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lhs));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    int64_t tiles = (width + TILE - 1) / TILE;
    int64_t jobs = broadcast ? rows : rows * tiles;
    for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        int64_t row = broadcast ? job : job / tiles;
        int64_t first = broadcast ? 0 : (job % tiles) * TILE;
        float scalar = broadcast ? left.GetValue(row * stride) : 0.0f;
        for (int64_t column = first; column < width; column += TILE) {
            uint32_t count = width - column < TILE ? static_cast<uint32_t>(width - column) : TILE;
            int64_t offset = row * width + column;
            auto localRight = rightQueue.AllocTensor<float>();
            LoadTile(localRight, right[offset], count);
            rightQueue.EnQue(localRight);
            if (!broadcast) {
                auto localLeft = leftQueue.AllocTensor<float>();
                LoadTile(localLeft, left[row * stride + column], count);
                leftQueue.EnQue(localLeft);
            }
            auto operand = rightQueue.DeQue<float>();
            auto localResult = resultQueue.AllocTensor<float>();
            if (broadcast) {
                Duplicate(localResult, scalar, count);
                PipeBarrier<PIPE_V>();
                Sub(localResult, localResult, operand, count);
            } else {
                auto localLeft = leftQueue.DeQue<float>();
                Sub(localResult, localLeft, operand, count);
                leftQueue.FreeTensor(localLeft);
            }
            rightQueue.FreeTensor(operand);
            resultQueue.EnQue(localResult);
            auto ready = resultQueue.DeQue<float>();
            StoreTile(result[offset], ready, count);
            resultQueue.FreeTensor(ready);
            if (!broadcast) break;
        }
    }
}


