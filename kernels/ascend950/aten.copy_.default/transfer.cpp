#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t slotBytes = 98304;

extern "C" __global__ __aicore__ void pitched_copy(
    GM_ADDR source, GM_ADDR destination, int64_t batches, int64_t heads,
    int64_t sequences, int64_t rowBytes, int64_t srcBatch, int64_t srcHead,
    int64_t srcSequence, int64_t dstBatch, int64_t dstHead, int64_t dstSequence,
    int64_t tileRows, int64_t headGroup) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, slotBytes);
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    const int64_t sequenceTiles = (sequences - 1) / tileRows + 1;
    const int64_t groups = (heads - 1) / headGroup + 1;
    const int64_t tasks = batches * groups * sequenceTiles;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t firstRow = task % sequenceTiles * tileRows;
        const int64_t groupIndex = task / sequenceTiles;
        const int64_t batch = groupIndex / groups;
        const int64_t firstHead = groupIndex % groups * headGroup;
        const int64_t endHead = firstHead + headGroup < heads ? firstHead + headGroup : heads;
        const uint16_t rows = static_cast<uint16_t>(
            sequences - firstRow < tileRows ? sequences - firstRow : tileRows);
        const int64_t srcBase = batch * srcBatch + firstHead * srcHead + firstRow * srcSequence;
        const int64_t dstBase = batch * dstBatch + firstRow * dstSequence;
        for (int64_t column = 0; column < rowBytes; column += slotBytes) {
            const int64_t width = rowBytes - column < slotBytes ? rowBytes - column : slotBytes;
            const uint16_t blocks = static_cast<uint16_t>(width / 32);
            const uint16_t srcGap = rows == 1 ? 0 : static_cast<uint16_t>((srcSequence - width) / 32);
            const uint16_t dstGap = rows == 1 ? 0 : static_cast<uint16_t>((dstSequence - width) / 32);
            auto loaded = queue.AllocTensor<uint8_t>();
            DataCopy(loaded, input[srcBase + column], DataCopyParams(rows, blocks, srcGap, 0));
            queue.EnQue(loaded);
            auto packed = queue.DeQue<uint8_t>();
            for (int64_t head = firstHead; head < endHead; ++head) {
                DataCopy(output[dstBase + head * dstHead + column], packed,
                         DataCopyParams(rows, blocks, 0, dstGap));
            }
            queue.FreeTensor(packed);
        }
    }
}
