#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TileElements = 4096;

template <typename Element>
__aicore__ inline void StoreTile(GlobalTensor<Element> global, LocalTensor<Element> local, uint32_t count) {
    uint32_t bytes = count * sizeof(Element);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <typename Element>
__aicore__ inline void BroadcastRows(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                     int64_t rows, int64_t width, float alpha) {
    int64_t block = GetBlockIdx();
    int64_t begin = rows * block / GetBlockNum();
    int64_t end = rows * (block + 1) / GetBlockNum();
    GlobalTensor<Element> left, right, result;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(input));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(other));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(output));
    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> resultQueue;
    TBuf<QuePosition::VECCALC> expanded;
    pipe.InitBuffer(resultQueue, 1, TileElements * sizeof(Element));
    if constexpr (sizeof(Element) == 2) {
        pipe.InitBuffer(expanded, TileElements * sizeof(float));
    }
    for (int64_t row = begin; row < end; ++row) {
        float lhs, rhs;
        if constexpr (sizeof(Element) == 2) {
            lhs = AscendC::Cast(left.GetValue(row));
            rhs = AscendC::Cast(right.GetValue(row));
        } else {
            lhs = left.GetValue(row);
            rhs = right.GetValue(row);
        }
        float sum = lhs + rhs * alpha;
        for (int64_t column = 0; column < width; column += TileElements) {
            uint32_t count = width - column > TileElements ? TileElements : width - column;
            auto tile = resultQueue.template AllocTensor<Element>();
            if constexpr (sizeof(Element) == 2) {
                auto values = expanded.Get<float>();
                Duplicate(values, sum, count);
                PipeBarrier<PIPE_V>();
                Cast(tile, values, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
            } else {
                Duplicate(tile, sum, count);
            }
            resultQueue.EnQue(tile);
            auto ready = resultQueue.template DeQue<Element>();
            StoreTile(result[row * width + column], ready, count);
            resultQueue.FreeTensor(ready);
        }
    }
}

extern "C" __global__ __aicore__ void add_rows(GM_ADDR input, GM_ADDR other, GM_ADDR output,
                                            int64_t rows, int64_t width, float alpha, int32_t bf16) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (bf16) {
        BroadcastRows<bfloat16_t>(input, other, output, rows, width, alpha);
    } else {
        BroadcastRows<float>(input, other, output, rows, width, alpha);
    }
}
