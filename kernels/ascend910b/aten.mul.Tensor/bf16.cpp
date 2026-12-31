#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t rowTile = 2048;

__aicore__ inline void readBf16(LocalTensor<bfloat16_t> dest, GlobalTensor<bfloat16_t> source,
                              uint32_t count) {
    if ((count & 15) == 0) {
        DataCopy(dest, source, count);
    } else {
        DataCopyExtParams params{1, count * 2, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> pad{};
        DataCopyPad(dest, source, params, pad);
    }
}

class VectorRows {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> sharedQueue;
    TQue<TPosition::VECIN, 1> rowQueue;
    TQue<TPosition::VECOUT, 1> resultQueue;
    TBuf<TPosition::VECCALC> scratch;
    GlobalTensor<bfloat16_t> rows;
    GlobalTensor<bfloat16_t> shared;
    GlobalTensor<bfloat16_t> result;

public:
    __aicore__ inline void run(GM_ADDR source, GM_ADDR vector, GM_ADDR output, int64_t rowCount,
                               int64_t width, int64_t rowStride, uint32_t laneStride) {
        rows.SetGlobalBuffer((__gm__ bfloat16_t*)source);
        shared.SetGlobalBuffer((__gm__ bfloat16_t*)vector);
        result.SetGlobalBuffer((__gm__ bfloat16_t*)output);
        const uint32_t capacity = width < rowTile ? ((width + 127) / 128) * 128 : rowTile;
        pipe.InitBuffer(sharedQueue, 1, capacity * 2);
        pipe.InitBuffer(rowQueue, 1, capacity * 2 * laneStride);
        pipe.InitBuffer(resultQueue, 1, capacity * 2);
        pipe.InitBuffer(scratch, capacity * 10);
        auto sharedFloat = scratch.Get<float>();
        auto rowFloat = sharedFloat[capacity];
        auto packed = scratch.Get<bfloat16_t>()[capacity * 4];
        const int64_t core = GetBlockIdx();
        const int64_t cores = GetBlockNum();
        const int64_t first = rowCount * core / cores;
        const int64_t last = rowCount * (core + 1) / cores;
        for (int64_t column = 0; column < width; column += rowTile) {
            const uint32_t count = width - column < rowTile ? width - column : rowTile;
            auto vectorInput = sharedQueue.AllocTensor<bfloat16_t>();
            readBf16(vectorInput, shared[column], count);
            sharedQueue.EnQue(vectorInput);
            auto vectorLocal = sharedQueue.DeQue<bfloat16_t>();
            Cast(sharedFloat, vectorLocal, RoundMode::CAST_NONE, count);
            sharedQueue.FreeTensor(vectorLocal);
            PipeBarrier<PIPE_V>();
            const uint32_t span = (count - 1) * laneStride + 1;
            for (int64_t row = first; row < last; ++row) {
                auto incoming = rowQueue.AllocTensor<bfloat16_t>();
                readBf16(incoming, rows[row * rowStride + column * laneStride], span);
                rowQueue.EnQue(incoming);
                auto sourceLocal = rowQueue.DeQue<bfloat16_t>();
                if (laneStride == 2) {
                    uint64_t selected = 0;
                    GatherMask(packed.ReinterpretCast<uint16_t>(), sourceLocal.ReinterpretCast<uint16_t>(),
                               static_cast<uint8_t>(1), true, span, {1, 1, 8, 0}, selected);
                    PipeBarrier<PIPE_V>();
                    Cast(rowFloat, packed, RoundMode::CAST_NONE, count);
                } else {
                    Cast(rowFloat, sourceLocal, RoundMode::CAST_NONE, count);
                }
                rowQueue.FreeTensor(sourceLocal);
                PipeBarrier<PIPE_V>();
                Mul(rowFloat, rowFloat, sharedFloat, count);
                PipeBarrier<PIPE_V>();
                auto dest = resultQueue.AllocTensor<bfloat16_t>();
                Cast(dest, rowFloat, RoundMode::CAST_RINT, count);
                resultQueue.EnQue(dest);
                auto outgoing = resultQueue.DeQue<bfloat16_t>();
                const int64_t offset = row * width + column;
                if ((count & 15) == 0) {
                    DataCopy(result[offset], outgoing, count);
                } else {
                    DataCopyExtParams params{1, count * 2, 0, 0, 0};
                    DataCopyPad(result[offset], outgoing, params);
                }
                resultQueue.FreeTensor(outgoing);
                PipeBarrier<PIPE_V>();
            }
        }
    }
};
}

extern "C" __global__ __aicore__ void bf16_pairs(GM_ADDR source, GM_ADDR vector, GM_ADDR output,
    uint32_t rowCount, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 4 * 64;
    constexpr uint32_t slot = capacity * sizeof(bfloat16_t);
    static_assert(slot % 32 == 0 && 11 * slot <= 157280 && capacity / 8 <= 255);
    const uint32_t first = GetBlockIdx() * 2;
    const uint8_t repeats = first + 1 < rowCount ? 2 : 1;
    const uint32_t count = width * repeats;
    const uint32_t offset = first * width;
    GlobalTensor<bfloat16_t> rows, shared, result;
    rows.SetGlobalBuffer((__gm__ bfloat16_t*)source + offset, count);
    shared.SetGlobalBuffer((__gm__ bfloat16_t*)vector, width);
    result.SetGlobalBuffer((__gm__ bfloat16_t*)output + offset, count);
    LocalTensor<bfloat16_t> vectorInput(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> incoming(TPosition::VECIN, slot, 2 * capacity);
    LocalTensor<float> sharedFloat(TPosition::VECCALC, 3 * slot, capacity);
    LocalTensor<float> rowFloat(TPosition::VECCALC, 5 * slot, 2 * capacity);
    LocalTensor<bfloat16_t> dest(TPosition::VECOUT, 9 * slot, 2 * capacity);
    DataCopy(vectorInput, shared, width);
    DataCopy(incoming, rows, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(sharedFloat, vectorInput, RoundMode::CAST_NONE, width);
    Cast(rowFloat, incoming, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    const uint8_t step = width / 8;
    for (uint32_t col = 0; col < width; col += 64) {
        Mul(rowFloat[col], rowFloat[col], sharedFloat[col], uint64_t(64), repeats,
            {1, 1, 1, step, step, 0});
    }
    PipeBarrier<PIPE_V>();
    Cast(dest, rowFloat, RoundMode::CAST_RINT, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(result, dest, count);
}

extern "C" __global__ __aicore__ void bf16_rows(GM_ADDR source, GM_ADDR vector, GM_ADDR output,
    int64_t rowCount, int64_t width, int64_t rowStride, uint32_t laneStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (rowCount == GetBlockNum() && laneStride == 1 && width <= rowTile && !(width & 15)) {
        const int64_t core = GetBlockIdx();
        const uint32_t count = width;
        GlobalTensor<bfloat16_t> rows, shared, result;
        rows.SetGlobalBuffer((__gm__ bfloat16_t*)source + core * rowStride, count);
        shared.SetGlobalBuffer((__gm__ bfloat16_t*)vector, count);
        result.SetGlobalBuffer((__gm__ bfloat16_t*)output + core * width, count);

        constexpr uint32_t slot = rowTile * sizeof(bfloat16_t);
        static_assert(slot % 32 == 0 && 7 * slot <= 157280);
        LocalTensor<bfloat16_t> vectorInput(TPosition::VECIN, 0, rowTile);
        LocalTensor<bfloat16_t> incoming(TPosition::VECIN, slot, rowTile);
        LocalTensor<float> sharedFloat(TPosition::VECCALC, 2 * slot, rowTile);
        LocalTensor<float> rowFloat(TPosition::VECCALC, 4 * slot, rowTile);
        LocalTensor<bfloat16_t> dest(TPosition::VECOUT, 6 * slot, rowTile);

        DataCopy(vectorInput, shared, count);
        DataCopy(incoming, rows, count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(sharedFloat, vectorInput, RoundMode::CAST_NONE, count);
        Cast(rowFloat, incoming, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(rowFloat, rowFloat, sharedFloat, count);
        PipeBarrier<PIPE_V>();
        Cast(dest, rowFloat, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(result, dest, count);
        return;
    }
    constexpr uint32_t capacity = (157280 / (9 * sizeof(bfloat16_t))) & ~15u;
    if (laneStride == 2 && rowCount == GetBlockNum() && width > 0 && width <= capacity && !(width & 15)) {
        const int64_t core = GetBlockIdx();
        const uint32_t count = width;
        const uint32_t span = 2 * count - 1;
        GlobalTensor<bfloat16_t> rows, shared, result;
        rows.SetGlobalBuffer((__gm__ bfloat16_t*)source + core * rowStride, span);
        shared.SetGlobalBuffer((__gm__ bfloat16_t*)vector, count);
        result.SetGlobalBuffer((__gm__ bfloat16_t*)output + core * width, count);

        constexpr uint32_t slot = capacity * sizeof(bfloat16_t);
        static_assert(slot % 32 == 0 && 9 * slot <= 157280);
        LocalTensor<bfloat16_t> vectorInput(TPosition::VECIN, 0, capacity);
        LocalTensor<bfloat16_t> incoming(TPosition::VECIN, slot, 2 * capacity);
        LocalTensor<bfloat16_t> packed(TPosition::VECCALC, 3 * slot, capacity);
        LocalTensor<float> sharedFloat(TPosition::VECCALC, 4 * slot, capacity);
        LocalTensor<float> rowFloat(TPosition::VECCALC, 6 * slot, capacity);
        LocalTensor<bfloat16_t> dest(TPosition::VECOUT, 8 * slot, capacity);

        DataCopy(vectorInput, shared, count);
        readBf16(incoming, rows, span);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t selected = 0;
        GatherMask(packed.ReinterpretCast<uint16_t>(), incoming.ReinterpretCast<uint16_t>(),
                   static_cast<uint8_t>(1), true, span, {1, 1, 8, 0}, selected);
        Cast(sharedFloat, vectorInput, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Cast(rowFloat, packed, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(rowFloat, rowFloat, sharedFloat, count);
        PipeBarrier<PIPE_V>();
        Cast(dest, rowFloat, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(result, dest, count);
        return;
    }
    VectorRows kernel;
    kernel.run(source, vector, output, rowCount, width, rowStride, laneStride);
}
