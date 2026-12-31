#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void slab_copy(
    GM_ADDR source, GM_ADDR destination, int64_t slabs, int64_t bytes,
    int64_t srcPitch, int64_t dstPitch, int64_t chunk) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, chunk);
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    const int64_t pieces = (bytes - 1) / chunk + 1;
    for (int64_t task = GetBlockIdx(); task < slabs * pieces; task += GetBlockNum()) {
        const int64_t slab = task / pieces;
        const int64_t column = task % pieces * chunk;
        const uint32_t length = bytes - column < chunk ? bytes - column : chunk;
        const int64_t srcOffset = slab * srcPitch + column;
        const int64_t dstOffset = slab * dstPitch + column;
        const bool aligned = ((reinterpret_cast<uint64_t>(source + srcOffset) |
                               reinterpret_cast<uint64_t>(destination + dstOffset) | length) & 31) == 0;
        DataCopyExtParams exact(1, length, 0, 0, 0);
        auto loaded = queue.AllocTensor<uint8_t>();
        if (aligned) DataCopy(loaded, input[srcOffset], length);
        else DataCopyPad(loaded, input[srcOffset], exact, DataCopyPadExtParams<uint8_t>{});
        queue.EnQue(loaded);
        auto packed = queue.DeQue<uint8_t>();
        if (aligned) DataCopy(output[dstOffset], packed, length);
        else DataCopyPad(output[dstOffset], packed, exact);
        queue.FreeTensor(packed);
    }
}
