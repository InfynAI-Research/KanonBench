#include "kernel_operator.h"
#include "config.h"


using namespace AscendC;

namespace {
constexpr uint32_t denseTile = KANON_TUNE_TILE_ELEMS;
constexpr uint32_t compactTile = 4096;
static_assert(denseTile <= 6144 && denseTile % 64 == 0);

__aicore__ inline int64_t boundary(int64_t count, int64_t unit, int64_t block) {
    int64_t units = (count + unit - 1) / unit;
    int64_t blocks = GetBlockNum();
    int64_t extra = units % blocks;
    int64_t offset = (units / blocks * block + (block < extra ? block : extra)) * unit;
    return offset < count ? offset : count;
}

template<class Value>
__aicore__ inline void loadTile(LocalTensor<Value> local, GlobalTensor<Value> global, uint32_t count) {
    uint32_t bytes = count * sizeof(Value);
    if (bytes % 32 == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<Value> padding{false, 0, 0, 0};
        DataCopyPad(local, global, params, padding);
    }
}

template<class Value>
__aicore__ inline void storeTile(GlobalTensor<Value> global, LocalTensor<Value> local, uint32_t count) {
    uint32_t bytes = count * sizeof(Value);
    if (bytes % 32 == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

class DenseAdd {
    TBuf<QuePosition::VECIN> leftBuffer, rightBuffer;
    TBuf<QuePosition::VECOUT> outputBuffer;
    GlobalTensor<float> left, right, output;
    TEventID loaded[2], inputFree[2], ready[2], outputFree[2];

    __aicore__ inline void prefetch(uint32_t slot, int64_t offset, uint32_t count) {
        uint32_t base = slot * denseTile;
        WaitFlag<HardEvent::V_MTE2>(inputFree[slot]);
        loadTile(leftBuffer.Get<float>()[base], left[offset], count);
        loadTile(rightBuffer.Get<float>()[base], right[offset], count);
        SetFlag<HardEvent::MTE2_V>(loaded[slot]);
    }

    __aicore__ inline void process(uint32_t slot, int64_t offset, uint32_t count) {
        uint32_t base = slot * denseTile;
        auto lhs = leftBuffer.Get<float>()[base];
        auto rhs = rightBuffer.Get<float>()[base];
        auto result = outputBuffer.Get<float>()[base];
        WaitFlag<HardEvent::MTE2_V>(loaded[slot]);
        WaitFlag<HardEvent::MTE3_V>(outputFree[slot]);
        Add(result, lhs, rhs, count);
        SetFlag<HardEvent::V_MTE2>(inputFree[slot]);
        SetFlag<HardEvent::V_MTE3>(ready[slot]);
        WaitFlag<HardEvent::V_MTE3>(ready[slot]);
        storeTile(output[offset], result, count);
        SetFlag<HardEvent::MTE3_V>(outputFree[slot]);
    }

public:
    __aicore__ inline void run(TPipe &pipe, GM_ADDR first, GM_ADDR second, GM_ADDR dest, int64_t count) {
        int64_t begin = static_cast<int64_t>(GetBlockIdx()) * denseTile;
        if (begin >= count) return;
        const int64_t stride = static_cast<int64_t>(GetBlockNum()) * denseTile;
        left.SetGlobalBuffer((__gm__ float *)first);
        right.SetGlobalBuffer((__gm__ float *)second);
        output.SetGlobalBuffer((__gm__ float *)dest);
        pipe.InitBuffer(leftBuffer, 2 * denseTile * sizeof(float));
        pipe.InitBuffer(rightBuffer, 2 * denseTile * sizeof(float));
        pipe.InitBuffer(outputBuffer, 2 * denseTile * sizeof(float));
        for (uint32_t slot = 0; slot < 2; ++slot) {
            loaded[slot] = pipe.AllocEventID<HardEvent::MTE2_V>();
            inputFree[slot] = pipe.AllocEventID<HardEvent::V_MTE2>();
            ready[slot] = pipe.AllocEventID<HardEvent::V_MTE3>();
            outputFree[slot] = pipe.AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::V_MTE2>(inputFree[slot]);
            SetFlag<HardEvent::MTE3_V>(outputFree[slot]);
        }
        uint32_t current = 0;
        prefetch(current, begin, count - begin < denseTile ? count - begin : denseTile);
        while (count - begin > stride) {
            int64_t next = begin + stride;
            prefetch(current ^ 1, next, count - next < denseTile ? count - next : denseTile);
            process(current, begin, denseTile);
            current ^= 1;
            begin = next;
        }
        process(current, begin, count - begin < denseTile ? count - begin : denseTile);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::V_MTE2>(inputFree[slot]);
            WaitFlag<HardEvent::MTE3_V>(outputFree[slot]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(loaded[slot]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(inputFree[slot]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(ready[slot]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(outputFree[slot]);
        }
    }
};
}

extern "C" __global__ __aicore__ void dense_add(GM_ADDR first, GM_ADDR second, GM_ADDR dest, int64_t count) {
    constexpr uint32_t shortTile = 512;
    if (count <= static_cast<int64_t>(shortTile) * KANON_TUNE_MAX_CORES) {
        const uint32_t offset = GetBlockIdx() * shortTile;
        if (offset >= count) return;
        const uint32_t length = count - offset < shortTile ? count - offset : shortTile;
        GlobalTensor<float> left, right, output;
        left.SetGlobalBuffer((__gm__ float *)first + offset, length);
        right.SetGlobalBuffer((__gm__ float *)second + offset, length);
        output.SetGlobalBuffer((__gm__ float *)dest + offset, length);
        LocalTensor<float> lhs(TPosition::VECIN, 0, shortTile);
        LocalTensor<float> rhs(TPosition::VECIN, 4 * shortTile, shortTile);
        LocalTensor<float> sum(TPosition::VECOUT, 8 * shortTile, shortTile);
        loadTile(lhs, left, length);
        loadTile(rhs, right, length);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(sum, lhs, rhs, length);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        storeTile(output, sum, length);
        return;
    }
    TPipe pipe;
    DenseAdd kernel;
    kernel.run(pipe, first, second, dest, count);
}

extern "C" __global__ __aicore__ void scalar_add(GM_ADDR first, GM_ADDR dest, int64_t count, float value) {
    // A single FP32 vector including sub-block lengths. Use no scalar GM loads or stores.
    if (count <= 64) {
        GlobalTensor<float> input, output;
        input.SetGlobalBuffer((__gm__ float*)first, count);
        output.SetGlobalBuffer((__gm__ float*)dest, count);
        LocalTensor<float> x(TPosition::VECIN, 0, 64);
        LocalTensor<float> y(TPosition::VECOUT, 256, 64);
        const uint32_t n = static_cast<uint32_t>(count);
        const DataCopyExtParams transfer{1, n * 4, 0, 0, 0};
        DataCopyPad(x, input, transfer, DataCopyPadExtParams<float>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Adds(y, x, value, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(output, y, transfer);
        return;
    }
    int64_t begin = boundary(count, 64, GetBlockIdx());
    int64_t end = boundary(count, 64, GetBlockIdx() + 1);
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float *)first);
    output.SetGlobalBuffer((__gm__ float *)dest);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    pipe.InitBuffer(inputQueue, 1, compactTile * sizeof(float));
    pipe.InitBuffer(outputQueue, 1, compactTile * sizeof(float));
    for (int64_t offset = begin; offset < end; offset += compactTile) {
        uint32_t length = end - offset < compactTile ? end - offset : compactTile;
        auto tile = inputQueue.AllocTensor<float>();
        loadTile(tile, input[offset], length);
        inputQueue.EnQue(tile);
        auto source = inputQueue.DeQue<float>();
        auto result = outputQueue.AllocTensor<float>();
        Adds(result, source, value, length);
        outputQueue.EnQue(result);
        inputQueue.FreeTensor(source);
        auto ready = outputQueue.DeQue<float>();
        storeTile(output[offset], ready, length);
        outputQueue.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void dense_bf16_add(GM_ADDR first, GM_ADDR second, GM_ADDR dest, uint32_t count) {
    constexpr uint32_t tile = KANON_TUNE_TILE_ELEMENTS;
    uint32_t offset = GetBlockIdx() * tile;
    uint32_t length = count - offset < tile ? count - offset : tile;
    GlobalTensor<bfloat16_t> left, right, output;
    left.SetGlobalBuffer((__gm__ bfloat16_t *)first + offset, length);
    right.SetGlobalBuffer((__gm__ bfloat16_t *)second + offset, length);
    output.SetGlobalBuffer((__gm__ bfloat16_t *)dest + offset, length);
    LocalTensor<bfloat16_t> lhs(TPosition::VECIN,0,tile);
    LocalTensor<bfloat16_t> rhs(TPosition::VECIN,2*tile,tile);
    LocalTensor<float> sum(TPosition::VECCALC,4*tile,tile);
    LocalTensor<float> other(TPosition::VECCALC,8*tile,tile);
    LocalTensor<bfloat16_t> result(TPosition::VECOUT,12*tile,tile);
    loadTile(lhs, left, length);
    loadTile(rhs, right, length);
    constexpr auto loaded = EVENT_ID0;
    SetFlag<HardEvent::MTE2_V>(loaded);
    WaitFlag<HardEvent::MTE2_V>(loaded);
    Cast(sum, lhs, RoundMode::CAST_NONE, length);
    Cast(other, rhs, RoundMode::CAST_NONE, length);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, other, length);
    PipeBarrier<PIPE_V>();
    Cast(result, sum, RoundMode::CAST_RINT, length);
    constexpr auto ready = EVENT_ID0;
    SetFlag<HardEvent::V_MTE3>(ready);
    WaitFlag<HardEvent::V_MTE3>(ready);
    storeTile(output, result, length);
}

extern "C" __global__ __aicore__ void compact_add(GM_ADDR first, GM_ADDR second, GM_ADDR dest, int64_t count, int64_t columns) {
    int64_t unit = columns == 1 ? 64 : 1;
    int64_t begin = boundary(count, unit, GetBlockIdx());
    int64_t end = boundary(count, unit, GetBlockIdx() + 1);
    GlobalTensor<bfloat16_t> left, right, output;
    left.SetGlobalBuffer((__gm__ bfloat16_t *)first);
    right.SetGlobalBuffer((__gm__ bfloat16_t *)second);
    output.SetGlobalBuffer((__gm__ bfloat16_t *)dest);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> leftQueue, rightQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> leftWork, rightWork;
    pipe.InitBuffer(leftQueue, 1, compactTile * sizeof(bfloat16_t));
    pipe.InitBuffer(rightQueue, 1, compactTile * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, compactTile * sizeof(bfloat16_t));
    pipe.InitBuffer(leftWork, compactTile * sizeof(float));
    pipe.InitBuffer(rightWork, compactTile * sizeof(float));
    auto sum = leftWork.Get<float>();
    auto other = rightWork.Get<float>();
    for (int64_t offset = begin; offset < end; offset += compactTile) {
        uint32_t length = end - offset < compactTile ? end - offset : compactTile;
        auto lhs = leftQueue.AllocTensor<bfloat16_t>();
        auto rhs = rightQueue.AllocTensor<bfloat16_t>();
        loadTile(lhs, left[offset], length);
        loadTile(rhs, right[offset], length);
        leftQueue.EnQue(lhs);
        rightQueue.EnQue(rhs);
        auto leftReady = leftQueue.DeQue<bfloat16_t>();
        auto rightReady = rightQueue.DeQue<bfloat16_t>();
        Cast(sum, leftReady, RoundMode::CAST_NONE, length);
        Cast(other, rightReady, RoundMode::CAST_NONE, length);
        leftQueue.FreeTensor(leftReady);
        rightQueue.FreeTensor(rightReady);
        PipeBarrier<PIPE_V>();
        Add(sum, sum, other, length);
        PipeBarrier<PIPE_V>();
        if (columns == 1) {
            auto result = outputQueue.AllocTensor<bfloat16_t>();
            Cast(result, sum, RoundMode::CAST_RINT, length);
            outputQueue.EnQue(result);
            auto ready = outputQueue.DeQue<bfloat16_t>();
            storeTile(output[offset], ready, length);
            outputQueue.FreeTensor(ready);
        } else {
            auto rounded = other.ReinterpretCast<bfloat16_t>();
            Cast(rounded, sum, RoundMode::CAST_RINT, length);
            auto event = pipe.FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(event);
            WaitFlag<HardEvent::V_S>(event);
            auto bits = rounded.ReinterpretCast<uint16_t>();
            for (uint32_t row = 0; row < length; ++row) {
                uint16_t value = bits.GetValue(row);
                for (int64_t column = 0; column < columns; column += compactTile) {
                    uint32_t width = columns - column < compactTile ? columns - column : compactTile;
                    auto result = outputQueue.AllocTensor<bfloat16_t>();
                    Duplicate(result.ReinterpretCast<uint16_t>(), value, width);
                    outputQueue.EnQue(result);
                    auto ready = outputQueue.DeQue<bfloat16_t>();
                    storeTile(output[(offset + row) * columns + column], ready, width);
                    outputQueue.FreeTensor(ready);
                }
            }
            auto done = pipe.FetchEventID(HardEvent::S_V);
            SetFlag<HardEvent::S_V>(done);
            WaitFlag<HardEvent::S_V>(done);
        }
        PipeBarrier<PIPE_V>();
    }
}

// The host routes only whole aligned float tiles here. Do not allocate a
// TPipe for a dense stripe, or run an input queue and a tail test per tile.
extern "C" __global__ __aicore__ void add_stripes(GM_ADDR first, GM_ADDR second,
                                                   GM_ADDR dest, uint32_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 4096;
    constexpr uint32_t slots = 3;
    constexpr uint32_t span = tile * slots;
    const uint32_t rank = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t work = (tiles - 1) / cores + 1;
    const uint32_t grid = work * cores;
    const uint32_t vectors = tiles * (tile / 64);
    const uint32_t perBlock = vectors / grid;
    const uint32_t extra = vectors - perBlock * grid;
    GlobalTensor<float> left, right, output;
    left.SetGlobalBuffer((__gm__ float*)first);
    right.SetGlobalBuffer((__gm__ float*)second);
    output.SetGlobalBuffer((__gm__ float*)dest);
    LocalTensor<float> lhs(TPosition::VECIN, 0, span);
    LocalTensor<float> rhs(TPosition::VECIN, 4 * span, span);
    LocalTensor<float> sum(TPosition::VECOUT, 8 * span, span);
    SetMaskNorm();
    SetVectorMask<float>(0, ~uint64_t{0});
    const BinaryRepeatParams repeat{1, 1, 1, 8, 8, 8};
    // The three slots have independent MTE2, vector and MTE3 dependencies.
    for (uint32_t i = 0; i < work; ++i) {
        const uint32_t slot = i % slots;
        const uint32_t local = slot * tile;
        const uint32_t index = i * cores + rank;
        const uint32_t repeats = perBlock + (index < extra ? 1u : 0u);
        const uint32_t length = repeats * 64;
        const uint32_t offset = (index * perBlock + (index < extra ? index : extra)) * 64;
        const TEventID event = static_cast<TEventID>(slot);
        if (i >= slots) WaitFlag<HardEvent::V_MTE2>(event);
        DataCopy(lhs[local], left[offset], length);
        DataCopy(rhs[local], right[offset], length);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        if (i >= slots) WaitFlag<HardEvent::MTE3_V>(event);
        Add<float, false>(sum[local], lhs[local], rhs[local], uint64_t(64), uint8_t(repeats), repeat);
        if (i + slots < work) SetFlag<HardEvent::V_MTE2>(event);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output[offset], sum[local], length);
        if (i + slots < work) SetFlag<HardEvent::MTE3_V>(event);
    }
    ResetMask();
}

// For two zero-stride columns each row needs exactly one actual sum.
// Broadcast rounded BF16 bits without a scalar UB round trip per row.
extern "C" __global__ __aicore__ void add_columns(GM_ADDR first, GM_ADDR second, GM_ADDR dest,
                                                  uint32_t rows, uint32_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t offset = GetBlockIdx() * rows;
    GlobalTensor<bfloat16_t> left, right, output;
    left.SetGlobalBuffer((__gm__ bfloat16_t*)first + offset, rows);
    right.SetGlobalBuffer((__gm__ bfloat16_t*)second + offset, rows);
    output.SetGlobalBuffer((__gm__ bfloat16_t*)dest + offset * columns, rows * columns);
    LocalTensor<bfloat16_t> l(TPosition::VECIN, 0, 64);
    LocalTensor<bfloat16_t> r(TPosition::VECIN, 128, 64);
    LocalTensor<float> a(TPosition::VECCALC, 256, 64);
    LocalTensor<float> b(TPosition::VECCALC, 512, 64);
    LocalTensor<bfloat16_t> sum(TPosition::VECCALC, 768, 64);
    LocalTensor<bfloat16_t> expanded(TPosition::VECOUT, 1024, 64 * 128);
    DataCopy(l, left, rows);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(r, right, rows);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(a, l, RoundMode::CAST_NONE, rows);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast(b, r, RoundMode::CAST_NONE, rows);
    PipeBarrier<PIPE_V>();
    Add(a, a, b, rows);
    PipeBarrier<PIPE_V>();
    Cast(sum, a, RoundMode::CAST_RINT, rows);
    PipeBarrier<PIPE_V>();
    // Each Brcb repeat fills one 32-byte block in each of eight rows.
    const uint8_t stride = columns / 16;
    for (uint32_t i = 0; i < stride; ++i) {
        Brcb(expanded[i * 16].ReinterpretCast<half>(), sum.ReinterpretCast<half>(),
             static_cast<uint8_t>(rows / 8), {stride, static_cast<uint8_t>(8 * stride)});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, expanded, rows * columns);
}
