#include "kernel_operator.h"
#include "row.h"

extern "C" __global__ __aicore__ void rms_decode(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                 GM_ADDR rstd, int64_t rows,
                                                 uint32_t width, float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const bool paired = width <= 4 * 64 && rows >= 16;
    if (paired && rows % 4 == 0 && width % 64 == 0) {
        const uint32_t first = GetBlockIdx() * 4;
        const uint32_t elements = 4 * width;
        const uint32_t offset = first * width;
        GlobalTensor<float> input, weight, output, stats;
        input.SetGlobalBuffer((__gm__ float*)x + offset, elements);
        weight.SetGlobalBuffer((__gm__ float*)gamma, width);
        output.SetGlobalBuffer((__gm__ float*)y + offset, elements);
        stats.SetGlobalBuffer((__gm__ float*)rstd + first, 4);
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, (9 * width + 48) * sizeof(float));
        auto local = storage.Get<float>();
        auto localWeight = local[elements];
        auto result = local[5 * width];
        auto partial = local[9 * width];
        auto sums = partial[32];
        auto values = partial[40];
        DataCopy(local, input, elements);
        DataCopy(localWeight, weight, width);
        fence<HardEvent::MTE2_V>();
        Mul(result, local, local, elements);
        PipeBarrier<PIPE_V>();
        const uint32_t groups = width / 64;
        WholeReduceSum(partial, result, 64, groups, 1, 1, 8);
        WholeReduceSum(partial[8], result[width], 64, groups, 1, 1, 8);
        WholeReduceSum(partial[16], result[2 * width], 64, groups, 1, 1, 8);
        WholeReduceSum(partial[24], result[3 * width], 64, groups, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums, partial, groups, 4, 1, 1, 1);
        PipeBarrier<PIPE_V>();
        Muls(sums, sums, 1.0f / static_cast<float>(static_cast<int32_t>(width)), 4);
        PipeBarrier<PIPE_V>();
        Adds(sums, sums, epsilon, 4);
        PipeBarrier<PIPE_V>();
        Sqrt(sums, sums, 4);
        fence<HardEvent::V_S>();
        const float firstInverse = 1.0f / sums.GetValue(0);
        const float secondInverse = 1.0f / sums.GetValue(1);
        const float thirdInverse = 1.0f / sums.GetValue(2);
        const float fourthInverse = 1.0f / sums.GetValue(3);
        Muls(result, local, firstInverse, width);
        Muls(result[width], local[width], secondInverse, width);
        Muls(result[2 * width], local[2 * width], thirdInverse, width);
        Muls(result[3 * width], local[3 * width], fourthInverse, width);
        PipeBarrier<PIPE_V>();
        Mul(result, result, localWeight, width);
        Mul(result[width], result[width], localWeight, width);
        Mul(result[2 * width], result[2 * width], localWeight, width);
        Mul(result[3 * width], result[3 * width], localWeight, width);
        values.SetValue(0, firstInverse);
        values.SetValue(1, secondInverse);
        values.SetValue(2, thirdInverse);
        values.SetValue(3, fourthInverse);
        fence<HardEvent::V_MTE3>();
        DataCopy(output, result, elements);
        storeStats(stats, values, 4);
        return;
    }
    const uint32_t row = GetBlockIdx() * (paired ? 2 : 1);
    const uint32_t offset = row * width;
    if (paired && row + 1 < rows) {
        const uint32_t elements = 2 * width;
        GlobalTensor<float> input, weight, output, stats;
        input.SetGlobalBuffer((__gm__ float*)x + offset, elements);
        weight.SetGlobalBuffer((__gm__ float*)gamma, width);
        output.SetGlobalBuffer((__gm__ float*)y + offset, elements);
        stats.SetGlobalBuffer((__gm__ float*)rstd + row, 2);
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        pipe.InitBuffer(storage, (7 * width + 32) * sizeof(float));
        auto local = storage.Get<float>();
        auto localWeight = local[elements];
        auto result = local[3 * width];
        auto square = local[5 * width];
        auto partial = local[7 * width];
        auto sums = partial[16];
        auto values = partial[24];
        DataCopy(local, input, elements);
        DataCopy(localWeight, weight, width);
        fence<HardEvent::MTE2_V>();
        Mul(square, local, local, elements);
        PipeBarrier<PIPE_V>();
        const uint32_t full = width / 64;
        const uint32_t tail = width % 64;
        if (width <= 64) {
            WholeReduceSum(sums, square, width, 2, 1, 1, width / 8);
        } else {
            WholeReduceSum(partial, square, 64, full, 1, 1, 8);
            WholeReduceSum(partial[8], square[width], 64, full, 1, 1, 8);
            if (tail)
                WholeReduceSum(partial[full], square[full * 64], tail, 2, 8, 1, width / 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sums, partial, full + (tail != 0), 2, 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        Muls(sums, sums, 1.0f / static_cast<float>(static_cast<int32_t>(width)), 2);
        PipeBarrier<PIPE_V>();
        Adds(sums, sums, epsilon, 2);
        PipeBarrier<PIPE_V>();
        Sqrt(sums, sums, 2);
        fence<HardEvent::V_S>();
        const float firstInverse = 1.0f / sums.GetValue(0);
        const float secondInverse = 1.0f / sums.GetValue(1);
        Muls(result, local, firstInverse, width);
        Muls(result[width], local[width], secondInverse, width);
        PipeBarrier<PIPE_V>();
        Mul(result, result, localWeight, width);
        Mul(result[width], result[width], localWeight, width);
        values.SetValue(0, firstInverse);
        values.SetValue(1, secondInverse);
        fence<HardEvent::V_MTE3>();
        DataCopy(output, result, elements);
        storeStats(stats, values, 2);
        return;
    }
    GlobalTensor<float> input, weight, output, stats;
    input.SetGlobalBuffer((__gm__ float*)x + offset, width);
    weight.SetGlobalBuffer((__gm__ float*)gamma, width);
    output.SetGlobalBuffer((__gm__ float*)y + offset, width);
    stats.SetGlobalBuffer((__gm__ float*)rstd + row, 1);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (4 * width + 144) * sizeof(float));
    auto local = storage.Get<float>();
    auto localWeight = local[width];
    auto result = local[2 * width];
    auto square = local[3 * width];
    auto work = local[4 * width];
    auto value = work[136];
    DataCopy(local, input, width);
    DataCopy(localWeight, weight, width);
    fence<HardEvent::MTE2_V>();
    auto sum = squareSumUb(local, square, work, width);
    PipeBarrier<PIPE_V>();
    Muls(sum, sum, 1.0f / static_cast<float>(static_cast<int32_t>(width)), 1);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, epsilon, 1);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, 1);
    fence<HardEvent::V_S>();
    const float inverse = 1.0f / sum.GetValue(0);
    Muls(result, local, inverse, width);
    PipeBarrier<PIPE_V>();
    Mul(result, result, localWeight, width);
    value.SetValue(0, inverse);
    fence<HardEvent::V_MTE3>();
    DataCopy(output, result, width);
    storeStats(stats, value, 1);
}

extern "C" __global__ __aicore__ void rms_prefill(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                  GM_ADDR rstd, int64_t rows,
                                                  uint32_t width, float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t base = rows / cores;
    const int64_t extra = rows % cores;
    const int64_t first = core * base + (core < extra ? core : extra);
    const int64_t count = base + (core < extra);
    GlobalTensor<float> input, weight, output, stats;
    input.SetGlobalBuffer((__gm__ float*)x + first * width);
    weight.SetGlobalBuffer((__gm__ float*)gamma, width);
    output.SetGlobalBuffer((__gm__ float*)y + first * width);
    stats.SetGlobalBuffer((__gm__ float*)rstd + first);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(inputs, 2, width * sizeof(float));
    pipe.InitBuffer(outputs, 2, width * sizeof(float));
    pipe.InitBuffer(storage, (2 * width + 144) * sizeof(float));
    auto localWeight = storage.Get<float>();
    auto square = localWeight[width];
    auto work = localWeight[2 * width];
    auto values = work[136];
    DataCopy(localWeight, weight, width);
    auto initial = inputs.AllocTensor<float>();
    DataCopy(initial, input, width);
    inputs.EnQue(initial);
    uint32_t pending = 0;
    int64_t start = 0;
    uint32_t group = 8 - static_cast<uint32_t>(first % 8);
    for (int64_t row = 0; row < count; ++row) {
        if (row + 1 < count) {
            auto next = inputs.AllocTensor<float>();
            DataCopy(next, input[(row + 1) * width], width);
            inputs.EnQue(next);
        }
        auto current = inputs.DeQue<float>();
        auto result = outputs.AllocTensor<float>();
        const float inverse = normalizeRow(current, localWeight, result, square, work, width, epsilon);
        outputs.EnQue(result);
        inputs.FreeTensor(current);
        auto ready = outputs.DeQue<float>();
        DataCopy(output[row * width], ready, width);
        outputs.FreeTensor(ready);
        values.SetValue(pending++, inverse);
        if (pending == group || row + 1 == count) {
            storeStats(stats[start], values, pending);
            start += pending;
            pending = 0;
            group = 8;
            if (row + 1 < count) fence<HardEvent::MTE3_S>();
        }
    }
}
