#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t tileRows = 64;
constexpr uint32_t blockFloats = 32 / sizeof(float);

template<HardEvent event>
__aicore__ inline void syncDivision() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}


// Prime the broadcast as soon as the single divisor becomes visible. The
// numerator DMA runs against the Brcb instruction, not against the division.
extern "C" __global__ __aicore__ void div_decode(GM_ADDR values, GM_ADDR divisors, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> matrix, column;
    matrix.SetGlobalBuffer((__gm__ float*)values, width);
    column.SetGlobalBuffer((__gm__ float*)divisors, 1);
    LocalTensor<float> num(TPosition::VECCALC, 0, 64);
    LocalTensor<float> compact(TPosition::VECCALC, 256, 8);
    LocalTensor<float> repeated(TPosition::VECCALC, 288, 64);
    DataCopyExtParams rowCopy{1, width * 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(compact, column, DataCopyExtParams{1, 4, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopyPad(num, matrix, rowCopy, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(repeated, compact, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Div(num, num, repeated, static_cast<int32_t>(width));
    syncDivision<HardEvent::V_MTE3>();
    DataCopyPad(matrix, num, rowCopy);
}

// The DMA engine rounds each short row up to one 32-byte UB block.
extern "C" __global__ __aicore__ void div_generic(GM_ADDR values, GM_ADDR divisors,
                                                  uint32_t rows, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> matrix, column;
    matrix.SetGlobalBuffer((__gm__ float*)values);
    column.SetGlobalBuffer((__gm__ float*)divisors);
    LocalTensor<float> numerator(TPosition::VECCALC, 0, 512);
    LocalTensor<float> denominator(TPosition::VECCALC, 2048, 64);
    LocalTensor<float> scale(TPosition::VECCALC, 2304, 512);
    for (uint64_t first = GetBlockIdx() * tileRows; first < rows; first += GetBlockNum() * tileRows) {
        const uint32_t count = rows - first < tileRows ? rows - first : tileRows;
        DataCopyExtParams rowCopy{static_cast<uint16_t>(count), width * 4, 0, 0, 0};
        DataCopyExtParams scalarCopy{1, count * 4, 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(numerator, matrix[first * width], rowCopy, pad);
        DataCopyPad(denominator, column[first], scalarCopy, pad);
        syncDivision<HardEvent::MTE2_V>();
        Brcb(scale, denominator, static_cast<uint8_t>((count + 7) / 8), {1, 8});
        PipeBarrier<PIPE_V>();
        Div(numerator, numerator, scale, static_cast<int32_t>(count * blockFloats));
        syncDivision<HardEvent::V_MTE3>();
        DataCopyPad(matrix[first * width], numerator, rowCopy);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void div_wide(GM_ADDR values, GM_ADDR divisors,
                                               uint32_t rows, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 2048;
    GlobalTensor<float> matrix, column;
    matrix.SetGlobalBuffer((__gm__ float*)values);
    column.SetGlobalBuffer((__gm__ float*)divisors);
    LocalTensor<float> numerator(TPosition::VECCALC, 0, tile);
    LocalTensor<float> scale(TPosition::VECCALC, tile * 4, tile);
    for (uint64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        LocalTensor<float> divisor(TPosition::VECIN, tile * 8, 8);
        DataCopyPad(divisor, column[row], DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{});
        syncDivision<HardEvent::MTE2_S>();
        const float value = divisor.GetValue(0);
        Duplicate(scale, value, static_cast<int32_t>(width < tile ? width : tile));
        PipeBarrier<PIPE_V>();
        for (uint64_t start = 0; start < width; start += tile) {
            const uint32_t count = width - start < tile ? width - start : tile;
            const uint64_t index = row * width + start;
            DataCopyExtParams copy{1, count * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(numerator, matrix[index], copy, pad);
            syncDivision<HardEvent::MTE2_V>();
            Div(numerator, numerator, scale, static_cast<int32_t>(count));
            syncDivision<HardEvent::V_MTE3>();
            DataCopyPad(matrix[index], numerator, copy);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_div_rows(void* stream, uint8_t* values, uint8_t* divisors,
                                uint32_t rows, uint32_t width, uint32_t specialize) {
    if (width > blockFloats) {
        div_wide<<<rows < 40 ? rows : 40, nullptr, stream>>>(values, divisors, rows, width);
    } else if (specialize && rows == 1) {
        div_decode<<<1, nullptr, stream>>>(values, divisors, width);
    } else {
        const uint32_t tiles = 1 + (rows - 1) / tileRows;
        div_generic<<<tiles < 40 ? tiles : 40, nullptr, stream>>>(values, divisors, rows, width);
    }
}
#endif
