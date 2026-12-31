#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline int64_t stridedOffset(int64_t linear, __gm__ int64_t* sizes,
                                       __gm__ int64_t* strides, int64_t rank) {
    int64_t offset = 0;
    while (rank > 0) {
        --rank;
        const int64_t size = sizes[rank];
        offset += (linear % size) * strides[rank];
        linear /= size;
    }
    return offset;
}

extern "C" __global__ __aicore__ void mask_positions(GM_ADDR mask, GM_ADDR positions,
    GM_ADDR count, GM_ADDR layout, int64_t rank, int64_t groups, int64_t dense) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<TPosition::VECOUT, 1> queue;
    constexpr uint32_t capacity = 1024;
    pipe.InitBuffer(queue, 1, capacity * sizeof(int64_t));
    GlobalTensor<int64_t> selected, result;
    selected.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions));
    result.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(count));
    auto sizes = reinterpret_cast<__gm__ int64_t*>(layout);
    auto values = reinterpret_cast<__gm__ uint8_t*>(mask);
    int64_t written = 0;
    uint32_t used = 0;
    auto local = queue.AllocTensor<int64_t>();
    for (int64_t group = 0; group < groups; ++group) {
        const int64_t offset = dense ? group : stridedOffset(group, sizes, sizes + rank, rank);
        if (values[offset] != 0) {
            local.SetValue(used++, group);
            if (used == capacity) {
                queue.EnQue(local);
                auto ready = queue.DeQue<int64_t>();
                DataCopy(selected[written], ready, capacity);
                queue.FreeTensor(ready);
                written += capacity;
                used = 0;
                local = queue.AllocTensor<int64_t>();
            }
        }
    }
    queue.EnQue(local);
    auto tail = queue.DeQue<int64_t>();
    if (used != 0) {
        DataCopyExtParams params{1, static_cast<uint32_t>(used * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(selected[written], tail, params);
    }
    queue.FreeTensor(tail);
    auto summary = queue.AllocTensor<int64_t>();
    summary.SetValue(0, written + used);
    summary.SetValue(1, 0);
    summary.SetValue(2, 0);
    summary.SetValue(3, 0);
    queue.EnQue(summary);
    auto ready = queue.DeQue<int64_t>();
    DataCopy(result, ready, 4);
    queue.FreeTensor(ready);
}

__aicore__ inline bool sourceOffset(__gm__ int64_t* meta, int64_t linear, int64_t& offset) {
    const int64_t rank = meta[0];
    const int64_t start = meta[1];
    const int64_t advancedRank = meta[2];
    const int64_t indexCount = meta[3];
    auto sizes = meta + 4;
    auto strides = sizes + rank;
    auto record = strides + rank;
    offset = stridedOffset(linear, sizes, strides, rank);
    for (int64_t axis = rank; axis > start + advancedRank; --axis) linear /= sizes[axis - 1];
    for (int64_t index = 0; index < indexCount; ++index) {
        const int64_t position = stridedOffset(linear, sizes + start, record + 6, advancedRank);
        const int64_t extent = record[2];
        int64_t value;
        if (record[1] == 0) {
            const int64_t run = record[5];
            auto selected = reinterpret_cast<__gm__ int64_t*>(record[0]);
            const int64_t logical = selected[position / run] * run + position % run;
            value = (logical / record[4]) % extent;
        } else if (record[1] == 8) {
            value = reinterpret_cast<__gm__ int64_t*>(record[0])[position];
        } else {
            value = reinterpret_cast<__gm__ int32_t*>(record[0])[position];
        }
        if (value < -extent || value >= extent) return false;
        if (value < 0) value += extent;
        offset += value * record[3];
        record += 6 + advancedRank;
    }
    return true;
}

extern "C" __global__ __aicore__ void advanced_copy(GM_ADDR source, GM_ADDR output, GM_ADDR layout,
    int64_t rows, int64_t rowBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> queue;
    constexpr uint32_t capacity = 16384;
    pipe.InitBuffer(queue, 1, capacity);
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(source);
    dst.SetGlobalBuffer(output);
    auto meta = reinterpret_cast<__gm__ int64_t*>(layout);
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    const int64_t base = rows / cores;
    const int64_t extra = rows % cores;
    const int64_t first = core * base + (core < extra ? core : extra);
    const int64_t end = first + base + (core < extra);
    for (int64_t row = first; row < end; ++row) {
        int64_t offset;
        if (!sourceOffset(meta, row, offset)) return;
        for (int64_t part = 0; part < rowBytes; part += capacity) {
            const int64_t left = rowBytes - part;
            const uint32_t bytes = left < capacity ? static_cast<uint32_t>(left) : capacity;
            auto slot = queue.AllocTensor<uint8_t>();
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            if ((bytes & 31) == 0) {
                DataCopy(slot, src[offset + part], bytes);
            } else {
                DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
                DataCopyPad(slot, src[offset + part], params, pad);
            }
            queue.EnQue(slot);
            auto ready = queue.DeQue<uint8_t>();
            if ((bytes & 31) == 0) {
                DataCopy(dst[row * rowBytes + part], ready, bytes);
            } else {
                DataCopyPad(dst[row * rowBytes + part], ready, params);
            }
            queue.FreeTensor(ready);
        }
    }
}
