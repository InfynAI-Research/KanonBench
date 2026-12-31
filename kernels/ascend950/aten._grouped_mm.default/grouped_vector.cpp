#include "kernel_operator.h"

using namespace AscendC;

class GroupedVector {
    static constexpr int Chunk = 2048;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> leftQueue, rightQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> leftFloat, rightFloat, products, scratch, partial;
    GlobalTensor<bfloat16_t> left, right, output;
    GlobalTensor<int32_t> ends;

    __aicore__ inline void Fetch(TQue<TPosition::VECIN, 2>& queue,
                                 GlobalTensor<bfloat16_t>& source, int64_t base,
                                 int64_t stride, int32_t count) {
        auto tile = queue.AllocTensor<bfloat16_t>();
        if (stride == 1) {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(bfloat16_t)),
                                   0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
            DataCopyPad(tile, source[base], copy, padding);
        } else {
            for (int32_t index = 0; index < count; ++index) {
                tile.SetValue(index, source.GetValue(base + index * stride));
            }
            const int32_t event = pipe.FetchEventID<HardEvent::S_V>();
            SetFlag<HardEvent::S_V>(event);
            WaitFlag<HardEvent::S_V>(event);
        }
        queue.EnQue(tile);
    }

    __aicore__ inline float Dot(int64_t leftBase, int64_t rightBase,
                                int64_t leftStep, int64_t rightStep, int64_t length) {
        auto lhs = leftFloat.Get<float>();
        auto rhs = rightFloat.Get<float>();
        auto product = products.Get<float>();
        auto temporary = scratch.Get<float>();
        auto sum = partial.Get<float>();
        float value = 0.0f;
        for (int64_t start = 0; start < length; start += Chunk) {
            const int32_t count = length - start < Chunk ? length - start : Chunk;
            Fetch(leftQueue, left, leftBase + start * leftStep, leftStep, count);
            Fetch(rightQueue, right, rightBase + start * rightStep, rightStep, count);
            auto leftTile = leftQueue.DeQue<bfloat16_t>();
            auto rightTile = rightQueue.DeQue<bfloat16_t>();
            Cast(lhs, leftTile, RoundMode::CAST_NONE, count);
            Cast(rhs, rightTile, RoundMode::CAST_NONE, count);
            leftQueue.FreeTensor(leftTile);
            rightQueue.FreeTensor(rightTile);
            PipeBarrier<PIPE_V>();
            Mul(product, lhs, rhs, count);
            PipeBarrier<PIPE_V>();
            ReduceSum(sum, product, temporary, count);
            const int32_t event = pipe.FetchEventID<HardEvent::V_S>();
            SetFlag<HardEvent::V_S>(event);
            WaitFlag<HardEvent::V_S>(event);
            value += sum.GetValue(0);
        }
        return value;
    }

    __aicore__ inline void Store(int64_t position, float value) {
        auto sum = partial.Get<float>();
        sum.SetValue(0, value);
        const int32_t event = pipe.FetchEventID<HardEvent::S_V>();
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        auto rounded = outputQueue.AllocTensor<bfloat16_t>();
        Cast(rounded, sum, RoundMode::CAST_RINT, 1);
        outputQueue.EnQue(rounded);
        auto result = outputQueue.DeQue<bfloat16_t>();
        DataCopyExtParams copy{1, 2, 0, 0, 0};
        DataCopyPad(output[position], result, copy);
        outputQueue.FreeTensor(result);
    }

public:
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR offsets, GM_ADDR out,
                               int64_t rows, int64_t cols, int64_t depth, int64_t groups,
                               int64_t mode, int64_t leftBatch, int64_t leftRow,
                               int64_t leftK, int64_t rightBatch, int64_t rightK,
                               int64_t rightCol, int64_t offsetStride) {
        left.SetGlobalBuffer((__gm__ bfloat16_t*)lhs);
        right.SetGlobalBuffer((__gm__ bfloat16_t*)rhs);
        output.SetGlobalBuffer((__gm__ bfloat16_t*)out);
        if (mode != 3) ends.SetGlobalBuffer((__gm__ int32_t*)offsets);
        pipe.InitBuffer(leftQueue, 2, Chunk * sizeof(bfloat16_t));
        pipe.InitBuffer(rightQueue, 2, Chunk * sizeof(bfloat16_t));
        pipe.InitBuffer(outputQueue, 1, 256);
        pipe.InitBuffer(leftFloat, Chunk * sizeof(float));
        pipe.InitBuffer(rightFloat, Chunk * sizeof(float));
        pipe.InitBuffer(products, Chunk * sizeof(float));
        pipe.InitBuffer(scratch, Chunk * sizeof(float));
        pipe.InitBuffer(partial, 256);
        int64_t previous = 0;
        int64_t assigned = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t end = mode == 3 ? depth : ends.GetValue(group * offsetStride);
            const int64_t bound = mode == 1 ? rows : (mode == 2 ? cols : depth);
            if (end < previous || end > bound) return;
            const int64_t rowStart = mode == 1 ? previous : 0;
            const int64_t colStart = mode == 2 ? previous : 0;
            const int64_t reductionStart = mode == 0 ? previous : 0;
            const int64_t groupRows = mode == 1 ? end - previous : rows;
            const int64_t groupCols = mode == 2 ? end - previous : cols;
            const int64_t length = mode == 0 ? end - previous : depth;
            const int64_t outputBase = (mode == 0 || mode == 3) ? group * rows * cols : 0;
            const int64_t elements = groupRows * groupCols;
            for (; assigned < elements; assigned += cores) {
                const int64_t row = rowStart + assigned / groupCols;
                const int64_t col = colStart + assigned % groupCols;
                const int64_t leftBase = group * leftBatch + row * leftRow + reductionStart * leftK;
                const int64_t rightBase = group * rightBatch + col * rightCol + reductionStart * rightK;
                Store(outputBase + row * cols + col, Dot(leftBase, rightBase, leftK, rightK, length));
            }
            assigned -= elements;
            if (mode != 3) previous = end;
        }
    }
};

extern "C" __global__ __aicore__ void grouped_vector(
    GM_ADDR left, GM_ADDR right, GM_ADDR offsets, GM_ADDR output,
    int64_t rows, int64_t cols, int64_t depth, int64_t groups, int64_t mode,
    int64_t leftBatch, int64_t leftRow, int64_t leftK, int64_t rightBatch,
    int64_t rightK, int64_t rightCol, int64_t offsetStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GroupedVector engine;
    engine.Run(left, right, offsets, output, rows, cols, depth, groups, mode,
               leftBatch, leftRow, leftK, rightBatch, rightK, rightCol, offsetStride);
}
