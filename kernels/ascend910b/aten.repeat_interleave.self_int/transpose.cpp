#include "kernel_operator.h"
using namespace AscendC;

// A 16-bit column-major matrix is transposed in 16x16 register groups.
// The two queues own disjoint 64x64 tiles; at most 32 KiB is live in UB.
extern "C" __global__ __aicore__ void replicate_transpose(
    GM_ADDR input, GM_ADDR output, int64_t length, int64_t planes, int64_t inner,
    int64_t axisStride, int64_t suffixStride, int64_t copies, int64_t batches) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    pipe.InitBuffer(inputs, 2, 64 * 64 * sizeof(uint16_t));
    pipe.InitBuffer(outputs, 2, 64 * 64 * sizeof(uint16_t));
    GlobalTensor<uint16_t> source, target;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    const int64_t rowTiles = (length - 1) / 64 + 1;
    const int64_t colTiles = (inner - 1) / 64 + 1;
    const int64_t work = rowTiles * colTiles * planes * batches;
    const int64_t pitch = planes * copies * inner;
    for (int64_t item = GetBlockIdx(); item < work; item += GetBlockNum()) {
        const int64_t row = item % rowTiles * 64;
        const int64_t column = item / rowTiles % colTiles * 64;
        const int64_t layer = item / rowTiles / colTiles;
        const int64_t plane = layer % planes;
        const int64_t batch = layer / planes;
        const uint16_t height = length - row < 64 ? length - row : 64;
        const uint16_t columns = inner - column < 64 ? inner - column : 64;
        const uint8_t groups = static_cast<uint8_t>((height + 15) / 16);
        const int64_t offset = batch * length * planes * inner + plane * axisStride +
                               column * suffixStride + row;
        auto tile = inputs.AllocTensor<uint16_t>();
        const DataCopyExtParams read{columns, uint32_t(height * 2),
            uint32_t((suffixStride - height) * 2), uint32_t(4 - groups), 0};
        const DataCopyPadExtParams<uint16_t> pad{
            true, 0, static_cast<uint8_t>(16 * groups - height), 0};
        DataCopyPad(tile, source[offset], read, pad);
        inputs.EnQue(tile);
        auto loaded = inputs.DeQue<uint16_t>();
        auto transposed = outputs.AllocTensor<uint16_t>();
        LocalTensor<uint16_t> sourceList[16];
        LocalTensor<uint16_t> targetList[16];
        // With one repeat the strides become initial offsets, so both are zero.
        const TransDataTo5HDParams params{false, false, groups,
            static_cast<uint8_t>(groups > 1 ? 64 : 0), static_cast<uint8_t>(groups > 1 ? 1 : 0)};
        for (uint32_t group = 0; group < columns; group += 16) {
            for (uint32_t lane = 0; lane < 16; ++lane) {
                sourceList[lane] = loaded[(group + lane) * 64];
                targetList[lane] = transposed[lane * 64 + group];
            }
            TransDataTo5HD<uint16_t>(targetList, sourceList, params);
        }
        outputs.EnQue(transposed);
        inputs.FreeTensor(loaded);
        auto ready = outputs.DeQue<uint16_t>();
        const DataCopyExtParams write{height, uint32_t(columns * 2),
            uint32_t(4 - columns / 16), uint32_t((pitch - columns) * 2), 0};
        const int64_t base = (batch * length + row) * pitch + plane * copies * inner + column;
        for (int64_t copy = 0; copy < copies; ++copy) {
            DataCopyPad(target[base + copy * inner], ready, write);
        }
        outputs.FreeTensor(ready);
    }
}
