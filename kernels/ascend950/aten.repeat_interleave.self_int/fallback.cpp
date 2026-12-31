#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void repeat_generic(
    GM_ADDR source, GM_ADDR destination, GM_ADDR metadata, int64_t rank,
    int64_t elements, int64_t inner, int64_t repeats, int64_t itemBytes, int64_t run) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int64_t capacity = 8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, capacity);
    auto tile = buffer.Get<uint8_t>();
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    const int64_t runBytes = run * itemBytes;
    const int64_t chunks = (runBytes - 1) / capacity + 1;
    const int64_t tasks = elements / run * chunks;
    const int64_t step = GetBlockNum();
    for (int64_t task = GetBlockIdx(); task < tasks; task += step) {
        const int64_t logical = task / chunks * run;
        const int64_t offset = task % chunks * capacity;
        const uint32_t length = runBytes - offset < capacity ? runBytes - offset : capacity;
        int64_t physical = logical;
        if (rank != 0) {
            int64_t remaining = logical;
            physical = 0;
            for (int64_t dim = rank - 1; dim >= 0; --dim) {
                const int64_t extent = meta[dim];
                physical += (remaining % extent) * meta[rank + dim];
                remaining /= extent;
            }
        }
        const int64_t base = (logical / inner * repeats * inner + logical % inner) * itemBytes + offset;
        DataCopyExtParams transfer{1, length, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padding{false, 0, 0, 0};
        DataCopyPad(tile, input[physical * itemBytes + offset], transfer, padding);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        for (int64_t copy = 0; copy < repeats; ++copy) {
            DataCopyPad(output[base + copy * inner * itemBytes], tile, transfer);
        }
        if (tasks - task > step) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
