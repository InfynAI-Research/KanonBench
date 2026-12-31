#include "kernel_operator.h"

using namespace AscendC;

class MergeStates {
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<float> records;
    GlobalTensor<bfloat16_t> result;

public:
    __aicore__ inline void Run(TPipe &pipe, GM_ADDR partials, GM_ADDR destination,
                               int64_t rows, int32_t width, int32_t splits) {
        const int32_t pitch = width + 8;
        records.SetGlobalBuffer((__gm__ float *)partials);
        result.SetGlobalBuffer((__gm__ bfloat16_t *)destination);
        pipe.InitBuffer(input, 1, splits * pitch * sizeof(float));
        pipe.InitBuffer(output, 1, width * sizeof(bfloat16_t));
        pipe.InitBuffer(scratch, (2 * width + 8) * sizeof(float));
        LocalTensor<float> numerator = scratch.Get<float>();
        LocalTensor<float> term = numerator[width];
        LocalTensor<float> factors = numerator[2 * width];
        for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            auto staging = input.AllocTensor<float>();
            DataCopy(staging, records[row * splits * pitch], splits * pitch);
            input.EnQue(staging);
            auto states = input.DeQue<float>();
            PipeBarrier<PIPE_ALL>();
            float maximum = 0.0f;
            bool valid = false;
            for (int32_t part = 0; part < splits; ++part) {
                const int32_t offset = part * pitch;
                if (states.GetValue(offset + 1) > 0.0f) {
                    float score = states.GetValue(offset);
                    if (!valid || score > maximum) maximum = score;
                    valid = true;
                }
            }
            for (int32_t part = 0; part < splits; ++part) {
                const int32_t offset = part * pitch;
                factors.SetValue(part, states.GetValue(offset + 1) > 0.0f
                    ? states.GetValue(offset) - maximum : 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Exp(factors, factors, splits);
            Duplicate(numerator, 0.0f, width);
            PipeBarrier<PIPE_ALL>();
            float denominator = 0.0f;
            for (int32_t part = 0; part < splits; ++part) {
                const int32_t offset = part * pitch;
                float mass = states.GetValue(offset + 1);
                if (mass <= 0.0f) continue;
                float factor = factors.GetValue(part);
                denominator += mass * factor;
                Muls(term, states[offset + 8], factor, width);
                PipeBarrier<PIPE_V>();
                Add(numerator, numerator, term, width);
                PipeBarrier<PIPE_V>();
            }
            input.FreeTensor(states);
            if (valid) {
                Muls(numerator, numerator, 1.0f / denominator, width);
                PipeBarrier<PIPE_V>();
            }
            auto converted = output.AllocTensor<bfloat16_t>();
            Cast(converted, numerator, RoundMode::CAST_RINT, width);
            output.EnQue(converted);
            auto ready = output.DeQue<bfloat16_t>();
            DataCopy(result[row * width], ready, width);
            output.FreeTensor(ready);
        }
    }
};

extern "C" __global__ __aicore__ void attention_merge(GM_ADDR partials, GM_ADDR destination,
                                                    int64_t rows, int32_t width, int32_t splits) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    MergeStates kernel;
    kernel.Run(pipe, partials, destination, rows, width, splits);
}
