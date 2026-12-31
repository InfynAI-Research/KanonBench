#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void linear_bias(GM_ADDR src, GM_ADDR bias, GM_ADDR dst,
                                                  int64_t rows, int64_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int Tile = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> valuesBuf, biasBuf, wideBuf, outputBuf;
    pipe.InitBuffer(valuesBuf, Tile * sizeof(float));
    pipe.InitBuffer(biasBuf, Tile * sizeof(bfloat16_t));
    pipe.InitBuffer(wideBuf, Tile * sizeof(float));
    pipe.InitBuffer(outputBuf, Tile * sizeof(bfloat16_t));
    auto values = valuesBuf.Get<float>();
    auto narrow = biasBuf.Get<bfloat16_t>();
    auto wide = wideBuf.Get<float>();
    auto result = outputBuf.Get<bfloat16_t>();
    GlobalTensor<float> partial;
    GlobalTensor<bfloat16_t> offsets, output;
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src), rows * cols);
    offsets.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias), cols);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst), rows * cols);
    for (int64_t col = 0; col < cols; col += Tile) {
        int count = cols - col < Tile ? cols - col : Tile;
        DataCopy(narrow, offsets[col], count);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(wide, narrow, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            int64_t base = row * cols + col;
            DataCopy(values, partial[base], count);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Add(values, values, wide, count);
            PipeBarrier<PIPE_V>();
            Cast(result, values, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(output[base], result, count);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
