#include "kernel_operator.h"

using namespace AscendC;

template <uint32_t Repeats>
__aicore__ inline void RepeatSingleGroup(GM_ADDR source, GM_ADDR destination,
                                        uint32_t width, uint32_t group) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 2048);
    auto tile = buffer.Get<uint8_t>();
    const uint32_t groupBytes = group * width;
    const uint32_t inputOffset = static_cast<uint32_t>(GetBlockIdx()) * groupBytes;
    const uint32_t outputOffset = inputOffset * Repeats;
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source + inputOffset, groupBytes);
    output.SetGlobalBuffer(destination + outputOffset, groupBytes * Repeats);
    DataCopy(tile, input, groupBytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    const uint16_t blockLen = static_cast<uint16_t>(width / 32);
    const uint16_t dstStride = static_cast<uint16_t>((Repeats - 1) * blockLen);
    DataCopyParams params{static_cast<uint16_t>(group), blockLen, 0, dstStride};
    #pragma unroll
    for (uint32_t copy = 0; copy < Repeats; ++copy) {
        DataCopy(output[copy * width], tile, params);
    }
}

extern "C" __global__ __aicore__ void repeat_grouped_two(
    GM_ADDR source, GM_ADDR destination, uint32_t width, uint32_t group) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RepeatSingleGroup<2>(source, destination, width, group);
}

extern "C" __global__ __aicore__ void repeat_grouped_three(
    GM_ADDR source, GM_ADDR destination, uint32_t width, uint32_t group) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RepeatSingleGroup<3>(source, destination, width, group);
}

extern "C" __global__ __aicore__ void repeat_grouped(
    GM_ADDR source, GM_ADDR destination, int64_t slices, int64_t width,
    int64_t repeats, int64_t group) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 2048);
    auto tile = buffer.Get<uint8_t>();
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source, slices * width);
    output.SetGlobalBuffer(destination, slices * width * repeats);
    const int64_t step = GetBlockNum() * group;
    const uint16_t blockLen = static_cast<uint16_t>(width / 32);
    const uint16_t dstStride = static_cast<uint16_t>((repeats - 1) * blockLen);
    for (int64_t first = GetBlockIdx() * group; first < slices; first += step) {
        const int64_t count = slices - first < group ? slices - first : group;
        DataCopy(tile, input[first * width], static_cast<uint32_t>(count * width));
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyParams params{static_cast<uint16_t>(count), blockLen, 0, dstStride};
        for (int64_t copy = 0; copy < repeats; ++copy) {
            DataCopy(output[(first * repeats + copy) * width], tile, params);
        }
        if (slices - first > step) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

template <int Count>
__aicore__ inline void StoreCopies(GlobalTensor<uint8_t>& output,
                                   const LocalTensor<uint8_t>& tile,
                                   int64_t base, int64_t width, uint32_t length) {
    #pragma unroll
    for (int copy = 0; copy < Count; ++copy) {
        DataCopy(output[base + copy * width], tile, length);
    }
}

extern "C" __global__ __aicore__ void repeat_dense(
    GM_ADDR source, GM_ADDR destination, int64_t slices, int64_t width, int64_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t chunkBytes = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, chunkBytes);
    auto tile = buffer.Get<uint8_t>();
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source, slices * width);
    output.SetGlobalBuffer(destination, slices * width * repeats);
    const int64_t chunks = (width - 1) / chunkBytes + 1;
    const int64_t tasks = slices * chunks;
    const int64_t step = GetBlockNum();
    for (int64_t task = GetBlockIdx(); task < tasks; task += step) {
        const int64_t slice = chunks == 1 ? task : task / chunks;
        const int64_t offset = (task - slice * chunks) * chunkBytes;
        const uint32_t length = width - offset < chunkBytes ? width - offset : chunkBytes;
        const int64_t base = slice * repeats * width + offset;
        DataCopy(tile, input[slice * width + offset], length);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        switch (repeats) {
            case 2: StoreCopies<2>(output, tile, base, width, length); break;
            case 3: StoreCopies<3>(output, tile, base, width, length); break;
            case 4: StoreCopies<4>(output, tile, base, width, length); break;
            case 6: StoreCopies<6>(output, tile, base, width, length); break;
            case 8: StoreCopies<8>(output, tile, base, width, length); break;
            default:
                for (int64_t copy = 0; copy < repeats; ++copy) {
                    DataCopy(output[base + copy * width], tile, length);
                }
        }
        if (tasks - task > step) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
