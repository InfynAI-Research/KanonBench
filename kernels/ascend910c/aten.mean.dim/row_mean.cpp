#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void row_mean(GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t width, uint32_t tile, float scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float *)input);
    dst.SetGlobalBuffer((__gm__ float *)output);
    const uint32_t id = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t base = rows / cores;
    const uint32_t extra = rows % cores;
    const uint32_t row = id * base + (id < extra ? id : extra);
    const uint32_t localRows = base + (id < extra ? 1U : 0U);
    if (localRows == 0) {
        return;
    }
    const uint32_t scratch = ((tile / 64 + 7) / 8) * 8;
    if (localRows == 1) {
        pipe.InitBuffer(arena, (tile + scratch + 16) * sizeof(float));
        auto values = arena.Get<float>();
        auto work = values[tile];
        auto partial = values[tile + scratch];
        auto packed = values[tile + scratch + 8];
        DataCopy(values, src[row * width], width);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ReduceSum<float>(partial, values, work, static_cast<int32_t>(width));
        PipeBarrier<PIPE_V>();
        Muls(packed, partial, scale, 1);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams transfer{1, sizeof(float), 0, 0, 0};
        DataCopyPad(dst[row], packed, transfer);
        return;
    }
    const uint32_t capacity = 16384U / tile;
    const uint32_t batch = capacity < 8U ? capacity : 8U;
    const uint32_t slot = batch * tile;
    pipe.InitBuffer(arena, (2 * slot + scratch + 128) * sizeof(float));
    auto values = arena.Get<float>();
    auto work = values[2 * slot];
    auto partial = values[2 * slot + scratch];
    auto packed = values[2 * slot + scratch + 64];
    const uint32_t end = row + localRows;
    uint32_t first = row;
    uint32_t current = 0;
    uint32_t count = localRows < batch ? localRows : batch;
    DataCopy(values, src[first * width], count * width);
    while (first < end) {
        const uint32_t next = first + count;
        const uint32_t remaining = end - next;
        const uint32_t nextCount = remaining < batch ? remaining : batch;
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (remaining != 0) {
            if (first != row) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            DataCopy(values[slot - current], src[next * width], nextCount * width);
        }
        for (uint32_t lane = 0; lane < count; ++lane) {
            ReduceSum<float>(partial[lane * 8], values[current + lane * width],
                             work, static_cast<int32_t>(width));
            PipeBarrier<PIPE_V>();
        }
        if (remaining > batch) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        if (first != row) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        UnaryRepeatParams strides{1, 1, 1, 1};
        Muls<float>(packed, partial, scale, static_cast<uint64_t>(1),
                    static_cast<uint8_t>(count), strides);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams transfer{static_cast<uint16_t>(count), sizeof(float), 0, 0, 0};
        DataCopyPad(dst[first], packed, transfer);
        if (remaining != 0) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        current = slot - current;
        first = next;
        count = nextCount;
    }
}
