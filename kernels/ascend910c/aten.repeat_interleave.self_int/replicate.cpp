#include "kernel_operator.h"
#include "repeat_tile.h"
using namespace AscendC;

// One resident slab, broadcast through a strided write for each replica.
// Rows and replicas are independent. No destination is ever read.
extern "C" __global__ __aicore__ void repeat_resident(
    GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t bytes, uint32_t copies) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint8_t> source, target;
    source.SetGlobalBuffer(input);
    target.SetGlobalBuffer(output);
    LocalTensor<uint8_t> local(TPosition::VECIN, 0, kRepeatBytes);
    DataCopy(local, source, rows * bytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    const uint32_t rowBlocks = bytes / 32;
    const DataCopyParams store{static_cast<uint16_t>(rows), static_cast<uint16_t>(rowBlocks),
                               0, static_cast<uint16_t>((copies - 1u) * rowBlocks)};
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    for (uint32_t copy = 0; copy < copies; ++copy) {
        DataCopy(target[copy * bytes], local, store);
    }
}

// Narrow rows share a padded slab. Wider rows use independent stripes.
// GM addresses and row strides remain in bytes. UB stride is in 32-byte blocks.
extern "C" __global__ __aicore__ void repeat_packed(
    GM_ADDR input, GM_ADDR output, int64_t rows, int64_t rowBytes, int64_t copies,
    int64_t strips, int64_t group, int64_t work) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint8_t> source, target;
    source.SetGlobalBuffer(input);
    target.SetGlobalBuffer(output);
    LocalTensor<uint8_t> local(TPosition::VECIN, 0, kRepeatBytes);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const int64_t step = GetBlockNum();
    for (int64_t item = GetBlockIdx(); item < work; item += step) {
        const int64_t slab = item / strips;
        const int64_t row = slab * group;
        const int64_t column = (item - slab * strips) * kRepeatBytes;
        const uint32_t bytes = rowBytes - column < kRepeatBytes ? rowBytes - column : kRepeatBytes;
        const uint16_t active = rows - row < group ? rows - row : group;
        const DataCopyExtParams load{active, bytes, 0, 0, 0};
        DataCopyPad(local, source[row * rowBytes + column], load, pad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        const uint32_t gap = active > 1 ? static_cast<uint32_t>((copies - 1) * rowBytes) : 0;
        const DataCopyExtParams write{active, bytes, 0, gap, 0};
        const int64_t base = row * copies * rowBytes + column;
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        for (int64_t copy = 0; copy < copies; ++copy) {
            DataCopyPad(target[base + copy * rowBytes], local, write);
        }
        if (item + step < work) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
