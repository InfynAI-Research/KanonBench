#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void cat_packed(TPipe &pipe, GM_ADDR first, GM_ADDR second,
                                  GM_ADDR destination, uint32_t firstBytes,
                                  uint32_t secondBytes, uint64_t rows) {
    constexpr uint32_t batch = 256;
    constexpr uint32_t seedRows = 8;
    const uint32_t rowBytes = firstBytes + secondBytes;
    const uint32_t lanes = rowBytes / 2;
    const uint32_t secondBase = batch * firstBytes;
    const uint32_t tileBytes = batch * rowBytes;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> offsetBuffer, deltaBuffer;
    pipe.InitBuffer(inputQueue, 1, tileBytes);
    pipe.InitBuffer(outputQueue, 1, tileBytes);
    pipe.InitBuffer(offsetBuffer, tileBytes * 2);
    pipe.InitBuffer(deltaBuffer, tileBytes);
    auto offsets = offsetBuffer.Get<int32_t>();
    auto deltas = deltaBuffer.Get<int32_t>();
    GlobalTensor<uint8_t> left, right, output;
    left.SetGlobalBuffer(first);
    right.SetGlobalBuffer(second);
    output.SetGlobalBuffer(destination);
    DataCopyPadExtParams<uint8_t> padding(false, 0, 0, 0);
    const uint64_t start = static_cast<uint64_t>(GetBlockIdx()) * batch;
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * batch;
    for (uint64_t row = start; row < rows; row += step) {
        const uint32_t count = rows - row < batch ? rows - row : batch;
        auto input = inputQueue.AllocTensor<uint8_t>();
        DataCopyPad(input, left[row * firstBytes],
                    DataCopyExtParams(1, count * firstBytes, 0, 0, 0), padding);
        DataCopyPad(input[secondBase], right[row * secondBytes],
                    DataCopyExtParams(1, count * secondBytes, 0, 0, 0), padding);
        inputQueue.EnQue(input);
        if (row == start) {
            for (uint32_t seed = 0; seed < seedRows; ++seed) {
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    const uint32_t column = lane * 2;
                    const bool fromLeft = column < firstBytes;
                    const uint32_t width = fromLeft ? firstBytes : secondBytes;
                    const uint32_t base = fromLeft ? column : secondBase + column - firstBytes;
                    offsets.SetValue(seed * lanes + lane, base + seed * width);
                    deltas.SetValue(seed * lanes + lane, seedRows * width);
                }
            }
            const auto event = pipe.FetchEventID<HardEvent::S_V>();
            SetFlag<HardEvent::S_V>(event);
            WaitFlag<HardEvent::S_V>(event);
            for (uint32_t span = seedRows; span < count; span *= 2) {
                const uint32_t length = span * lanes;
                Add(offsets[length], offsets, deltas, length);
                if (span * 2 < count) {
                    PipeBarrier<PIPE_V>();
                    Add(deltas[length], deltas, deltas, length);
                    PipeBarrier<PIPE_V>();
                    Adds(deltas, deltas[length], static_cast<int32_t>(0), length);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        auto ready = inputQueue.DeQue<uint8_t>();
        auto packed = outputQueue.AllocTensor<uint16_t>();
        Gather(packed, ready.ReinterpretCast<uint16_t>(), offsets.ReinterpretCast<uint32_t>(),
               0u, count * lanes);
        outputQueue.EnQue(packed);
        inputQueue.FreeTensor(ready);
        auto result = outputQueue.DeQue<uint16_t>();
        DataCopyPad(output[row * rowBytes], result.ReinterpretCast<uint8_t>(),
                    DataCopyExtParams(1, count * rowBytes, 0, 0, 0));
        outputQueue.FreeTensor(result);
    }
}

extern "C" __global__ __aicore__ void cat_compact(
    GM_ADDR first, GM_ADDR second, GM_ADDR destination, uint32_t firstBytes,
    uint32_t secondBytes, uint64_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    const uint32_t rowBytes = firstBytes + secondBytes;
    if (rows > 1 && rowBytes <= 32 && ((firstBytes | secondBytes) & 1) == 0) {
        cat_packed(pipe, first, second, destination, firstBytes, secondBytes, rows);
        return;
    }
    const uint32_t largest = firstBytes > secondBytes ? firstBytes : secondBytes;
    const uint32_t padded = (largest + 31) / 32 * 32;
    const uint32_t batch = rows == 1 ? 1 : (padded <= 384 ? 256 : 98304 / padded);
    pipe.InitBuffer(queue, 2, batch * padded);
    GlobalTensor<uint8_t> left, right, output;
    left.SetGlobalBuffer(first);
    right.SetGlobalBuffer(second);
    output.SetGlobalBuffer(destination);
    DataCopyPadExtParams<uint8_t> padding(false, 0, 0, 0);
    const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * batch;
    for (uint64_t row = static_cast<uint64_t>(GetBlockIdx()) * batch; row < rows; row += step) {
        const uint16_t count = rows - row < batch ? rows - row : batch;
        auto firstLocal = queue.AllocTensor<uint8_t>();
        DataCopyPad(firstLocal, left[row * firstBytes],
                    DataCopyExtParams(count, firstBytes, 0, 0, 0), padding);
        queue.EnQue(firstLocal);
        auto secondLocal = queue.AllocTensor<uint8_t>();
        DataCopyPad(secondLocal, right[row * secondBytes],
                    DataCopyExtParams(count, secondBytes, 0, 0, 0), padding);
        queue.EnQue(secondLocal);
        auto firstReady = queue.DeQue<uint8_t>();
        DataCopyPad(output[row * rowBytes], firstReady,
                    DataCopyExtParams(count, firstBytes, 0, secondBytes, 0));
        queue.FreeTensor(firstReady);
        auto secondReady = queue.DeQue<uint8_t>();
        DataCopyPad(output[row * rowBytes + firstBytes], secondReady,
                    DataCopyExtParams(count, secondBytes, 0, firstBytes, 0));
        queue.FreeTensor(secondReady);
    }
}
