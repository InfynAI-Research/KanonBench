#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void copy_rows(
    GM_ADDR source, GM_ADDR destination, int64_t tasks, int64_t heads,
    int64_t sequence, int64_t width, int64_t rowsPerTile, int64_t tiles,
    int64_t srcBatch, int64_t srcHead, int64_t srcSequence,
    int64_t dstBatch, int64_t dstHead, int64_t dstSequence,
    int64_t groups, uint32_t tileBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, tileBytes);
    GlobalTensor<uint16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination));
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t regular = tasks / cores;
    const int64_t extra = tasks % cores;
    const int64_t begin = core * regular + (core < extra ? core : extra);
    const int64_t end = begin + regular + (core < extra);
    const uint16_t length = static_cast<uint16_t>(width / 16);
    const uint16_t inGap = static_cast<uint16_t>((srcSequence - width) / 16);
    const uint16_t outGap = static_cast<uint16_t>((dstSequence - width) / 16);
    int64_t pendingOffset = 0;
    int64_t pendingHeads = 0;
    uint16_t pendingRows = 0;
    for (int64_t task = begin; task <= end; ++task) {
        int64_t writeOffset = 0;
        int64_t writeHeads = 0;
        uint16_t rows = 0;
        if (task < end) {
            const int64_t outer = task / tiles;
            const int64_t batch = outer / groups;
            const int64_t group = outer % groups;
            const int64_t firstHead = group * heads / groups;
            const int64_t row = (task % tiles) * rowsPerTile;
            const int64_t remaining = sequence - row;
            rows = static_cast<uint16_t>(remaining < rowsPerTile ? remaining : rowsPerTile);
            const int64_t readOffset = batch * srcBatch + firstHead * srcHead + row * srcSequence;
            writeOffset = batch * dstBatch + firstHead * dstHead + row * dstSequence;
            writeHeads = (group + 1) * heads / groups - firstHead;
            LocalTensor<uint16_t> buffer = queue.AllocTensor<uint16_t>();
            if (inGap == 0) {
                DataCopy(buffer, input[readOffset], static_cast<uint32_t>(rows * width));
            } else {
                DataCopy(buffer, input[readOffset], DataCopyParams(rows, length, inGap, 0));
            }
            queue.EnQue(buffer);
        }
        if (task != begin) {
            LocalTensor<uint16_t> buffer = queue.DeQue<uint16_t>();
            const DataCopyParams params(pendingRows, length, 0, outGap);
            for (int64_t head = 0; head < pendingHeads; ++head) {
                DataCopy(output[pendingOffset + head * dstHead], buffer, params);
            }
            queue.FreeTensor(buffer);
        }
        pendingOffset = writeOffset;
        pendingHeads = writeHeads;
        pendingRows = rows;
    }
}
