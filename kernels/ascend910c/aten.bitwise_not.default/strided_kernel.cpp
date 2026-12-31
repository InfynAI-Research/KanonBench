#include "kernel_operator.h"

#include "invert_layout.h"
using namespace AscendC;

__aicore__ inline void InvertContiguousWords(GM_ADDR input, GM_ADDR output, uint32_t bytes) {
    constexpr uint32_t capacity = 32768;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(input, bytes);
    dst.SetGlobalBuffer(output, bytes);
    LocalTensor<uint8_t> raw(TPosition::VECIN, 0, capacity);
    LocalTensor<uint8_t> result(TPosition::VECOUT, capacity, capacity);
    const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> padding{true, 0, static_cast<uint8_t>(bytes & 1U), 0};
    DataCopyPad(raw, src, transfer, padding);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto words = raw.ReinterpretCast<uint16_t>();
    auto inverted = result.ReinterpretCast<uint16_t>();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Not(inverted, words, (bytes + 1U) >> 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, result, transfer);
}

template<typename Value, bool Logical>
__aicore__ inline void InvertRun(GM_ADDR input, GM_ADDR output, int64_t inOffset,
                                 int64_t outOffset, int64_t inStride, int64_t outStride,
                                 int64_t length, bool negative) {
    auto src = reinterpret_cast<__gm__ Value*>(input) + inOffset;
    auto dst = reinterpret_cast<__gm__ Value*>(output) + outOffset;
    if (inStride == 1 && outStride == 1) {
        for (int64_t index = 0; index < length; ++index) {
            Value value = src[index];
            dst[index] = Logical ? static_cast<Value>(value == 0) :
                negative ? static_cast<Value>(static_cast<uint64_t>(value) - 1u) : static_cast<Value>(~value);
        }
    } else {
        for (int64_t index = 0; index < length; ++index) {
            Value value = src[index * inStride];
            dst[index * outStride] = Logical ? static_cast<Value>(value == 0) :
                negative ? static_cast<Value>(static_cast<uint64_t>(value) - 1u) : static_cast<Value>(~value);
        }
    }
}

extern "C" __global__ __aicore__ void strided_not(
    GM_ADDR input, GM_ADDR output, int64_t count, InvertLayout layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t rank = layout.rank, width = layout.width;
    const int64_t inner = layout.axes[0];
    const int64_t inStride = layout.axes[1];
    const int64_t outStride = layout.axes[2];
    // For a logical negative integer view, ~(-x) == x - 1 modulo the
    // element width. Unsigned arithmetic also handles the signed minimum.
    const bool negative = layout.negative != 0;
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t base = count / cores;
    const int64_t extra = count % cores;
    int64_t position = core * base + (core < extra ? core : extra);
    const int64_t end = position + base + (core < extra);
    if (!negative && rank == 1 && width != 0 && inStride == 1 && outStride == 1 &&
        position < end && end - position <= 32768U / width) {
        const uint64_t byteOffset = static_cast<uint64_t>(position) * width;
        const uint32_t bytes = static_cast<uint32_t>(end - position) * width;
        InvertContiguousWords(input + byteOffset, output + byteOffset, bytes);
        return;
    }
    while (position < end) {
        const int64_t column = position % inner;
        int64_t row = position / inner;
        int64_t inOffset = column * inStride;
        int64_t outOffset = column * outStride;
        for (uint32_t axis = 1; axis < rank; ++axis) {
            const uint32_t slot = 3 * axis;
            const int64_t size = layout.axes[slot];
            const int64_t coordinate = row % size;
            row /= size;
            inOffset += coordinate * (layout.axes[slot + 1]);
            outOffset += coordinate * (layout.axes[slot + 2]);
        }
        const int64_t length = inner - column < end - position ? inner - column : end - position;
        switch (width) {
            case 0: InvertRun<uint8_t, true>(input, output, inOffset, outOffset, inStride, outStride, length, negative); break;
            case 1: InvertRun<uint8_t, false>(input, output, inOffset, outOffset, inStride, outStride, length, negative); break;
            case 2: InvertRun<uint16_t, false>(input, output, inOffset, outOffset, inStride, outStride, length, negative); break;
            case 4: InvertRun<uint32_t, false>(input, output, inOffset, outOffset, inStride, outStride, length, negative); break;
            case 8: InvertRun<uint64_t, false>(input, output, inOffset, outOffset, inStride, outStride, length, negative); break;
        }
        position += length;
    }
}
