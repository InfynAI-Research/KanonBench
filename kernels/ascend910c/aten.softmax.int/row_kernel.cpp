#include "kernel_operator.h"

#define KANON_TUNE_REDUCE_UNROLL 1

using namespace AscendC;

template <bool Maximum>
__aicore__ inline void ReduceVectors(LocalTensor<float> destination, LocalTensor<float> source,
                                     int32_t repeats, int32_t step) {
    if constexpr (Maximum) {
        WholeReduceMax(destination, source, 64, repeats, 2 * step, 1, 8 * step,
                       ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        WholeReduceSum(destination, source, 64, repeats, 2 * step, 1, 8 * step);
    }
}

template <bool Maximum, int Unroll>
__aicore__ inline float ReduceRow(LocalTensor<float> source, LocalTensor<float> partials,
                                  LocalTensor<float> result, int32_t repeats) {
    const int32_t groups = repeats / Unroll;
    if (groups > 0) {
        #pragma unroll
        for (int32_t lane = 0; lane < Unroll; ++lane) {
            ReduceVectors<Maximum>(partials[2 * lane], source[64 * lane], groups, Unroll);
        }
    }
    if constexpr (Unroll > 1) {
        const int32_t processed = groups * Unroll;
        if (processed < repeats) {
            ReduceVectors<Maximum>(partials[2 * processed], source[64 * processed],
                                   repeats - processed, 1);
        }
    }
    PipeBarrier<PIPE_V>();
    uint64_t mask[2] = {0x5555555555555555ULL & ((1ULL << (2 * repeats)) - 1ULL), 0};
    if constexpr (Maximum) {
        WholeReduceMax(result, partials, mask, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    } else {
        WholeReduceSum(result, partials, mask, 1, 1, 1, 8);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return result.GetValue(0);
}

template <int Depth, int Unroll>
class RowSoftmax {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR input, GM_ADDR output, int32_t width) {
        length = width;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        pipe.InitBuffer(inputQueue, Depth, width * sizeof(bfloat16_t));
        pipe.InitBuffer(outputQueue, Depth, width * sizeof(float));
        pipe.InitBuffer(logitBuffer, width * sizeof(float));
        pipe.InitBuffer(expBuffer, width * sizeof(float));
        pipe.InitBuffer(reductionBuffer, 320);
    }

    __aicore__ inline void Load(int64_t row) {
        auto input = inputQueue.template AllocTensor<bfloat16_t>();
        DataCopy(input, inputGm[row * length], length);
        inputQueue.EnQue(input);
    }

    __aicore__ inline void Compute() {
        auto input = inputQueue.template DeQue<bfloat16_t>();
        auto logits = logitBuffer.Get<float>();
        auto exponentials = expBuffer.Get<float>();
        auto partials = reductionBuffer.Get<float>();
        Cast(logits, input, RoundMode::CAST_NONE, length);
        inputQueue.FreeTensor(input);
        PipeBarrier<PIPE_V>();
        const float maximum = ReduceRow<true, Unroll>(logits, partials, partials[64], length / 64);
        Adds(logits, logits, -maximum, length);
        PipeBarrier<PIPE_V>();
        Exp(exponentials, logits, length);
        PipeBarrier<PIPE_V>();
        const float sum = ReduceRow<false, Unroll>(exponentials, partials, partials[72], length / 64);
        auto output = outputQueue.template AllocTensor<float>();
        Muls(output, exponentials, 1.0f / sum, length);
        outputQueue.EnQue(output);
    }

    __aicore__ inline void Store(int64_t row) {
        auto output = outputQueue.template DeQue<float>();
        DataCopy(outputGm[row * length], output, length);
        outputQueue.FreeTensor(output);
    }

private:
    int32_t length;
    GlobalTensor<bfloat16_t> inputGm;
    GlobalTensor<float> outputGm;
    TQue<QuePosition::VECIN, Depth> inputQueue;
    TQue<QuePosition::VECOUT, Depth> outputQueue;
    TBuf<QuePosition::VECCALC> logitBuffer;
    TBuf<QuePosition::VECCALC> expBuffer;
    TBuf<QuePosition::VECCALC> reductionBuffer;
};

extern "C" __global__ __aicore__ void softmax_single(GM_ADDR input, GM_ADDR output, int32_t width) {
    constexpr uint32_t inputBytes = 2048;
    constexpr uint32_t vectorBytes = 4096;
    constexpr uint32_t scratchBytes = 320;
    constexpr uint32_t logitOffset = inputBytes;
    constexpr uint32_t expOffset = logitOffset + vectorBytes;
    constexpr uint32_t outputOffset = expOffset + vectorBytes;
    constexpr uint32_t scratchOffset = outputOffset + vectorBytes;
    GlobalTensor<bfloat16_t> inputGm;
    GlobalTensor<float> outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    LocalTensor<bfloat16_t> inputUb(TPosition::VECIN, 0, inputBytes / sizeof(bfloat16_t));
    LocalTensor<float> logits(TPosition::VECCALC, logitOffset, vectorBytes / sizeof(float));
    LocalTensor<float> exponentials(TPosition::VECCALC, expOffset, vectorBytes / sizeof(float));
    LocalTensor<float> outputUb(TPosition::VECOUT, outputOffset, vectorBytes / sizeof(float));
    LocalTensor<float> partials(TPosition::VECCALC, scratchOffset, scratchBytes / sizeof(float));

    DataCopy(inputUb, inputGm, width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(logits, inputUb, RoundMode::CAST_NONE, width);
    PipeBarrier<PIPE_V>();
    const float maximum = ReduceRow<true, 1>(logits, partials, partials[64], width / 64);
    Adds(logits, logits, -maximum, width);
    PipeBarrier<PIPE_V>();
    Exp(exponentials, logits, width);
    PipeBarrier<PIPE_V>();
    const float sum = ReduceRow<false, 1>(exponentials, partials, partials[72], width / 64);
    Muls(outputUb, exponentials, 1.0f / sum, width);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(outputGm, outputUb, width);
}

extern "C" __global__ __aicore__ void softmax_batched(GM_ADDR input, GM_ADDR output,
                                                       int32_t width, int64_t rows) {
    TPipe pipe;
    RowSoftmax<2, 1> kernel;
    kernel.Init(pipe, input, output, width);
    const int64_t block = GetBlockIdx();
    const int64_t blocks = GetBlockNum();
    const int64_t perBlock = rows / blocks;
    const int64_t extra = rows % blocks;
    const int64_t begin = block * perBlock + (block < extra ? block : extra);
    const int64_t end = begin + perBlock + (block < extra ? 1 : 0);
    if (begin >= end) return;
    kernel.Load(begin);
    for (int64_t row = begin; row < end; ++row) {
        if (row + 1 < end) kernel.Load(row + 1);
        kernel.Compute();
        kernel.Store(row);
    }
}
