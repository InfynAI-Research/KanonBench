#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE = 8192;
constexpr uint32_t GROUP = 128;

__aicore__ inline void LoadTile(LocalTensor<bfloat16_t> local,
                                GlobalTensor<bfloat16_t> global, uint32_t count) {
    if ((count & 15) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, count * 2, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
        DataCopyPad(local, global, params, padding);
    }
}

__aicore__ inline void StoreTile(GlobalTensor<bfloat16_t> global,
                                 LocalTensor<bfloat16_t> local, uint32_t count) {
    if ((count & 15) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, count * 2, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

__aicore__ inline void SquareTile(LocalTensor<bfloat16_t> output,
                                  LocalTensor<bfloat16_t> input,
                                  LocalTensor<float> scratch, uint32_t count) {
    Cast(scratch, input, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Mul(scratch, scratch, scratch, count);
    PipeBarrier<PIPE_V>();
    Cast(output, scratch, RoundMode::CAST_RINT, count);
}

extern "C" __global__ __aicore__ void square_small(GM_ADDR input, GM_ADDR output,
                                                    uint32_t numel, uint32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t core = GetBlockIdx();
    constexpr uint32_t CHUNK = 2048;
    uint32_t start, capacity;
    if (numel <= 48u * CHUNK) {
        start = core * CHUNK;
        capacity = CHUNK;
    } else {
        const uint32_t groups = (numel + GROUP - 1) / GROUP;
        const uint32_t quotient = groups / blocks;
        const uint32_t remainder = groups % blocks;
        start = (core * quotient + (core < remainder ? core : remainder)) * GROUP;
        capacity = (quotient + (core < remainder)) * GROUP;
    }
    const uint32_t count = numel - start < capacity ? numel - start : capacity;
    GlobalTensor<bfloat16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + start, count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + start, count);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, TILE);
    LocalTensor<bfloat16_t> localOutput(TPosition::VECOUT, TILE * sizeof(bfloat16_t), TILE);
    LocalTensor<float> scratch(TPosition::VECCALC, 2 * TILE * sizeof(bfloat16_t), TILE);
    if (numel <= 48u * CHUNK && count == CHUNK) {
        DataCopy(localInput, source, CHUNK);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SquareTile(localOutput, localInput, scratch, CHUNK);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(destination, localOutput, CHUNK);
        return;
    }
    LoadTile(localInput, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SquareTile(localOutput, localInput, scratch, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTile(destination, localOutput, count);
}

extern "C" __global__ __aicore__ void square_stream(GM_ADDR input, GM_ADDR output,
                                                     int64_t numel, uint32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t core = GetBlockIdx();
    const int64_t tiles = (numel - 1) / TILE + 1;
    const int64_t quotient = tiles / blocks;
    const int64_t remainder = tiles % blocks;
    const int64_t first = core * quotient + (core < remainder ? core : remainder);
    const int64_t end = first + quotient + (core < remainder);
    GlobalTensor<bfloat16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scratchBuffer;
    pipe.InitBuffer(inputQueue, 2, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(scratchBuffer, TILE * sizeof(float));
    auto scratch = scratchBuffer.Get<float>();
    for (int64_t tile = first; tile < end; ++tile) {
        const int64_t offset = tile * TILE;
        const uint32_t count = numel - offset < TILE ? numel - offset : TILE;
        auto loaded = inputQueue.AllocTensor<bfloat16_t>();
        LoadTile(loaded, source[offset], count);
        inputQueue.EnQue(loaded);
        auto localInput = inputQueue.DeQue<bfloat16_t>();
        auto localOutput = outputQueue.AllocTensor<bfloat16_t>();
        SquareTile(localOutput, localInput, scratch, count);
        PipeBarrier<PIPE_V>();
        inputQueue.FreeTensor(localInput);
        outputQueue.EnQue(localOutput);
        auto result = outputQueue.DeQue<bfloat16_t>();
        StoreTile(destination[offset], result, count);
        outputQueue.FreeTensor(result);
    }
}
