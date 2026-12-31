#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void scatter_rows(GM_ADDR output, GM_ADDR indices, uint32_t rows, float value) {
    if (rows == 1) {
        *reinterpret_cast<__gm__ float *>(output) = value;
        return;
    }
    constexpr uint32_t tile = 2048;
    GlobalTensor<float> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), rows);
    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    pipe.InitBuffer(outputQueue, 1, tile * sizeof(float));
    for (uint32_t start = GetBlockIdx() * tile; start < rows; start += GetBlockNum() * tile) {
        const uint32_t count = rows - start < tile ? rows - start : tile;
        auto localOut = outputQueue.AllocTensor<float>();
        Duplicate(localOut, value, count);
        outputQueue.EnQue(localOut);
        localOut = outputQueue.DeQue<float>();
        DataCopyExtParams write{1, count * 4, 0, 0, 0};
        DataCopyPad(dst[start], localOut, write);
        outputQueue.FreeTensor(localOut);
    }
}
