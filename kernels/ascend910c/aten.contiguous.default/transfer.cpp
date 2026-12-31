#include "kernel_operator.h"
#include "strided_copy.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void broadcast_single_row(
    GM_ADDR input, GM_ADDR output, int64_t rowStride, uint32_t repeats, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t row = GetBlockIdx();
    const int64_t offset = row * rowStride;
    const int64_t base = row * repeats * width;
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    // A single row per core, no queue or UB recycling needed.
    LocalTensor<uint16_t> local(TPosition::VECCALC, 0, 32768);
    constexpr auto ready = EVENT_ID0;
    DataCopy(local, source[offset], width);
    SetFlag<HardEvent::MTE2_MTE3>(ready);
    WaitFlag<HardEvent::MTE2_MTE3>(ready);
    for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
        DataCopy(destination[base + repeat * width], local, width);
    }
}

extern "C" __global__ __aicore__ void broadcast_rows(
    GM_ADDR input, GM_ADDR output, int64_t rows, int64_t sequence,
    int64_t batchStride, int64_t sequenceStride, uint32_t repeats, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, width * sizeof(uint16_t));
    auto local = buffer.Get<uint16_t>();
    const auto ready = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
    const auto reusable = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    const int64_t step = GetBlockNum();
    for (int64_t row = GetBlockIdx(); row < rows; row += step) {
        const int64_t batch = row / sequence;
        const int64_t offset = batch * batchStride + (row - batch * sequence) * sequenceStride;
        DataCopy(local, source[offset], width);
        SetFlag<HardEvent::MTE2_MTE3>(ready);
        WaitFlag<HardEvent::MTE2_MTE3>(ready);
        const int64_t base = row * repeats * width;
        for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
            DataCopy(destination[base + repeat * width], local, width);
        }
        if (row + step < rows) {
            SetFlag<HardEvent::MTE3_MTE2>(reusable);
            WaitFlag<HardEvent::MTE3_MTE2>(reusable);
        }
    }
}

extern "C" __global__ __aicore__ void swap_dense_axes(
    GM_ADDR input, GM_ADDR output, int64_t tasks, int64_t sequence,
    int64_t heads, uint32_t width, uint32_t tileRows, int64_t sequenceTiles)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> queue;
    pipe.InitBuffer(queue, 2, tileRows * width * sizeof(uint16_t));
    const uint16_t rowBlocks = static_cast<uint16_t>(width / 16);
    const uint16_t gap = static_cast<uint16_t>((heads - 1) * rowBlocks);
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t slab = task / sequenceTiles;
        const int64_t start = (task - slab * sequenceTiles) * tileRows;
        const int64_t batch = slab / heads;
        const int64_t head = slab - batch * heads;
        const uint16_t count = static_cast<uint16_t>(
            sequence - start < tileRows ? sequence - start : tileRows);
        const int64_t src = (slab * sequence + start) * width;
        const int64_t dst = ((batch * sequence + start) * heads + head) * width;
        auto loaded = queue.AllocTensor<uint16_t>();
        DataCopy(loaded, source[src], static_cast<uint32_t>(count) * width);
        queue.EnQue(loaded);
        auto stored = queue.DeQue<uint16_t>();
        DataCopy(destination[dst], stored, DataCopyParams{count, rowBlocks, 0, gap});
        queue.FreeTensor(stored);
    }
}


__aicore__ inline int64_t SourceOffset(const StridedCopyLayout& layout, int64_t index)
{
    int64_t offset = 0;
    for (uint32_t axis = 0; axis < layout.rank; ++axis) {
        const int64_t span = layout.sizes[axis];
        const int64_t outer = index / span;
        offset += (index - outer * span) * layout.strides[axis];
        index = outer;
    }
    return offset;
}

// Use byte operations for arbitrary element widths and unaligned source views.
// Ascend stores low bytes first, so two's complement carry runs toward high bytes.
__aicore__ inline void Gather(GM_ADDR input, LocalTensor<uint8_t> local,
                              const StridedCopyLayout& layout, int64_t start, uint32_t count)
{
    const uint32_t bytes = layout.bytes;
    for (uint32_t element = 0; element < count; ++element) {
        const int64_t offset = SourceOffset(layout, start + element) * bytes;
        uint32_t carry = layout.integerNegate;
        for (uint32_t lane = 0; lane < bytes; ++lane) {
            uint32_t value = input[offset + lane];
            if (layout.integerNegate) {
                value = (value ^ 255u) + carry;
                carry = value >> 8;
            } else if (layout.signBits & (1u << lane)) {
                value ^= 128u;
            }
            local.SetValue(element * bytes + lane, static_cast<uint8_t>(value));
        }
    }
}

extern "C" __global__ __aicore__ void strided_materialize(
    GM_ADDR input, GM_ADDR output, StridedCopyLayout layout)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t bytes = layout.bytes;
    const int64_t elements = layout.elements;
    GlobalTensor<uint8_t> source, destination;
    source.SetGlobalBuffer(input);
    destination.SetGlobalBuffer(output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    constexpr uint32_t capacity = StridedTileBytes;
    pipe.InitBuffer(buffer, capacity);
    auto local = buffer.Get<uint8_t>();
    const int64_t tile = capacity / bytes;
    const bool dense = layout.strides[0] == 1 && !layout.signBits && !layout.integerNegate;
    const int64_t run = dense ? layout.sizes[0] : elements;
    const int64_t tilesPerRun = (run - 1) / tile + 1;
    const int64_t tasks = (elements / run) * tilesPerRun;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t row = task / tilesPerRun;
        const int64_t within = (task - row * tilesPerRun) * tile;
        const int64_t start = row * run + within;
        const uint32_t count = static_cast<uint32_t>(run - within < tile ? run - within : tile);
        const uint32_t length = count * bytes;
        const DataCopyExtParams transfer{1, length, 0, 0, 0};
        if (dense) {
            const int64_t offset = SourceOffset(layout, start) * bytes;
            DataCopyPad(local, source[offset], transfer, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
        } else {
            Gather(input, local, layout, start, count);
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
        }
        DataCopyPad(destination[start * bytes], local, transfer);
        if (task + GetBlockNum() < tasks) {
            if (dense) {
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            } else {
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
        }
    }
}
