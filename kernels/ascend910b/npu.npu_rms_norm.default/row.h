#pragma once
#include "kernel_operator.h"

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void fence() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline LocalTensor<float> squareSumUb(LocalTensor<float> input, LocalTensor<float> square,
                                                LocalTensor<float> work, uint32_t width) {
    Mul(square, input, input, width);
    PipeBarrier<PIPE_V>();
    const uint32_t full = width / 64;
    const uint32_t tail = width % 64;
    if (full) WholeReduceSum(work, square, 64, full, 1, 1, 8);
    if (tail) WholeReduceSum(work[full], square[full * 64], tail, 1, 1, 1, 8);
    const uint32_t count = full + (tail != 0);
    if (count == 1) return work;
    PipeBarrier<PIPE_V>();
    if (count <= 64) {
        WholeReduceSum(work[128], work, count, 1, 1, 1, 8);
    } else {
        WholeReduceSum(work[104], work, 64, 1, 1, 1, 8);
        WholeReduceSum(work[105], work[64], count - 64, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(work[128], work[104], 2, 1, 1, 1, 8);
    }
    return work[128];
}

__aicore__ inline float squareSum(LocalTensor<float> input, LocalTensor<float> square,
                                  LocalTensor<float> work, uint32_t width) {
    auto sum = squareSumUb(input, square, work, width);
    fence<HardEvent::V_S>();
    return sum.GetValue(0);
}

__aicore__ inline float inverseRms(LocalTensor<float> work, float meanSquare, float epsilon) {
    auto scalar = work[112];
    scalar.SetValue(0, meanSquare + epsilon);
    fence<HardEvent::S_V>();
    Sqrt(scalar, scalar, 1);
    fence<HardEvent::V_S>();
    return 1.0f / scalar.GetValue(0);
}

__aicore__ inline float normalizeRow(LocalTensor<float> input, LocalTensor<float> gamma,
                                    LocalTensor<float> output, LocalTensor<float> square,
                                    LocalTensor<float> work, uint32_t width, float epsilon) {
    const float sum = squareSum(input, square, work, width);
    const float inverse = inverseRms(work, sum / static_cast<float>(static_cast<int32_t>(width)), epsilon);
    Muls(output, input, inverse, width);
    PipeBarrier<PIPE_V>();
    Mul(output, output, gamma, width);
    return inverse;
}

__aicore__ inline void storeStats(GlobalTensor<float> stats, LocalTensor<float> values,
                                  uint32_t count) {
    fence<HardEvent::S_MTE3>();
    if (count == 8) {
        DataCopy(stats, values, 8);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(stats, values, params);
    }
}
