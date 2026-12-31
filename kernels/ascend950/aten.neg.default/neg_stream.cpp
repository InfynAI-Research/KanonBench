#include "kernel_operator.h"
#include "neg_vector.h"

using namespace AscendC;
using namespace NegVector;

extern "C" __global__ __aicore__ void neg_stream(
    GM_ADDR source, GM_ADDR destination, int64_t rows, int64_t width,
    int64_t groupRows, int64_t pitch, int64_t outerSize, int64_t outerStride, int64_t batchStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t baseRows = rows / cores;
    const int64_t remainder = rows % cores;
    int64_t row = core * baseRows + (core < remainder ? core : remainder);
    const int64_t end = row + baseRows + (core < remainder);
    const int64_t tileRows = tileBytes / (2 * width);
    GlobalTensor<uint16_t> input;
    GlobalTensor<uint16_t> output;
    input.SetGlobalBuffer((__gm__ uint16_t*)source);
    output.SetGlobalBuffer((__gm__ uint16_t*)destination);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> maskBuffer;
    pipe.InitBuffer(inputQueue, 2, tileBytes);
    pipe.InitBuffer(outputQueue, 2, tileBytes);
    pipe.InitBuffer(maskBuffer, 256);
    auto signs = maskBuffer.Get<uint16_t>();
    InitSign(signs);
    while (row < end) {
        const int64_t group = row / groupRows;
        const int64_t within = row % groupRows;
        int64_t offset = within * pitch;
        if (outerSize > 0) {
            offset += (group % outerSize) * outerStride + (group / outerSize) * batchStride;
        }
        int64_t remaining = groupRows - within;
        if (remaining > end - row) remaining = end - row;
        while (remaining > 0) {
            const uint32_t assigned = remaining < tileRows ? remaining : tileRows;
            const uint32_t count = assigned * width;
            auto packed = inputQueue.AllocTensor<uint16_t>();
            DataCopyParams params(assigned, width / 16, (pitch - width) / 16, 0);
            DataCopy(packed, input[offset], params);
            inputQueue.EnQue(packed);
            auto ready = inputQueue.DeQue<uint16_t>();
            auto result = outputQueue.AllocTensor<uint16_t>();
            ToggleSign(result, ready, signs, count);
            outputQueue.EnQue(result);
            inputQueue.FreeTensor(ready);
            auto completed = outputQueue.DeQue<uint16_t>();
            DataCopy(output[row * width], completed, count);
            outputQueue.FreeTensor(completed);
            row += assigned;
            remaining -= assigned;
            offset += assigned * pitch;
        }
    }
}
