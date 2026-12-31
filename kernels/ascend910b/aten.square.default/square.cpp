#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t tileSize = 1856;

extern "C" __global__ __aicore__ void square_bf16(GM_ADDR input, GM_ADDR output, uint32_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(inputQueue, 1, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, tileSize * sizeof(bfloat16_t));
    pipe.InitBuffer(scratch, tileSize * sizeof(float));
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    auto wide = scratch.Get<float>();
    for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        auto inbound = inputQueue.AllocTensor<bfloat16_t>();
        DataCopy(inbound, src[tile * tileSize], tileSize);
        inputQueue.EnQue(inbound);
        auto values = inputQueue.DeQue<bfloat16_t>();
        Cast(wide, values, RoundMode::CAST_NONE, tileSize);
        inputQueue.FreeTensor(values);
        PipeBarrier<PIPE_V>();
        Mul(wide, wide, wide, tileSize);
        PipeBarrier<PIPE_V>();
        auto outbound = outputQueue.AllocTensor<bfloat16_t>();
        Cast(outbound, wide, RoundMode::CAST_RINT, tileSize);
        PipeBarrier<PIPE_V>();
        outputQueue.EnQue(outbound);
        auto rounded = outputQueue.DeQue<bfloat16_t>();
        DataCopy(dst[tile * tileSize], rounded, tileSize);
        outputQueue.FreeTensor(rounded);
    }
}

extern "C" void launch_square(void *stream, uint8_t *input, uint8_t *output, uint32_t tiles, uint32_t blocks) {
    square_bf16<<<blocks, nullptr, stream>>>(input, output, tiles);
}
