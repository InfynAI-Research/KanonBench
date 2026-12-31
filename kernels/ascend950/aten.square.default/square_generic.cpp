#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t capacity = 4096;

template <typename Value>
__aicore__ inline void scalarSquare(GM_ADDR input, GM_ADDR output, int64_t source, int64_t destination) {
    const Value value = reinterpret_cast<__gm__ Value *>(input)[source];
    if constexpr (sizeof(Value) < 4) {
        reinterpret_cast<__gm__ Value *>(output)[destination] = static_cast<uint32_t>(value) * value;
    } else {
        reinterpret_cast<__gm__ Value *>(output)[destination] = value * value;
    }
}

template <typename Value>
__aicore__ inline void complexSquare(GM_ADDR input, GM_ADDR output, int64_t source,
                                     int64_t destination, int64_t conjugate) {
    auto values = reinterpret_cast<__gm__ Value *>(input) + 2 * source;
    auto result = reinterpret_cast<__gm__ Value *>(output) + 2 * destination;
    const Value real = values[0];
    const Value imag = conjugate ? -values[1] : values[1];
    result[0] = real * real - imag * imag;
    result[1] = real * imag + imag * real;
}

template <typename Value>
__aicore__ inline void vectorRun(GM_ADDR input, GM_ADDR output, int64_t source, int64_t destination,
                                 int64_t stride, uint32_t count, LocalTensor<Value> local,
                                 LocalTensor<float> work) {
    GlobalTensor<Value> values, result;
    values.SetGlobalBuffer(reinterpret_cast<__gm__ Value *>(input) + source);
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Value *>(output) + destination);
    DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(Value)), 0, 0, 0};
    if (stride == 1) {
        DataCopyPadExtParams<Value> padding{};
        DataCopyPad(local, values, transfer, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        for (uint32_t index = 0; index < count; ++index)
            local.SetValue(index, values.GetValue(index * stride));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    if constexpr (sizeof(Value) == 4) {
        Mul(local, local, local, count);
    } else {
        Cast(work, local, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(work, work, work, count);
        PipeBarrier<PIPE_V>();
        Cast(local, work, RoundMode::CAST_RINT, count);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(result, local, transfer);
    PipeBarrier<PIPE_ALL>();
}
}

extern "C" __global__ __aicore__ void square_generic(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
    int64_t numel, int64_t mode, int64_t conjugate, int64_t rank, int64_t size0, int64_t stride0,
    int64_t size1, int64_t stride1, int64_t size2, int64_t stride2, int64_t size3, int64_t stride3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t args[8] = {size0, stride0, size1, stride1, size2, stride2, size3, stride3};
    auto extra = reinterpret_cast<__gm__ int64_t *>(metadata);
    const int64_t inner = rank == 0 ? 1 : (rank <= 4 ? size0 : extra[0]);
    const int64_t stride = rank == 0 ? 1 : (rank <= 4 ? stride0 : extra[1]);
    const int64_t groups = (numel - 1) / 128 + 1;
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t begin = groups * core / cores * 128;
    const int64_t limit = groups * (core + 1) / cores * 128;
    const int64_t end = limit < numel ? limit : numel;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buffer, temporary;
    pipe.InitBuffer(buffer, capacity * sizeof(float));
    pipe.InitBuffer(temporary, capacity * sizeof(float));
    auto work = temporary.Get<float>();
    for (int64_t position = begin; position < end;) {
        int64_t remaining = position;
        int64_t source = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t extent = rank <= 4 ? args[2 * axis] : extra[2 * axis];
            const int64_t step = rank <= 4 ? args[2 * axis + 1] : extra[2 * axis + 1];
            source += remaining % extent * step;
            remaining /= extent;
        }
        int64_t length = inner - position % inner;
        if (length > end - position) length = end - position;
        const uint32_t count = length > capacity ? capacity : static_cast<uint32_t>(length);
        if (mode == 5) {
            vectorRun(input, output, source, position, stride, count, buffer.Get<half>(), work);
        } else if (mode == 6) {
            vectorRun(input, output, source, position, stride, count, buffer.Get<bfloat16_t>(), work);
        } else if (mode == 7) {
            vectorRun(input, output, source, position, stride, count, buffer.Get<float>(), work);
        } else {
            for (uint32_t index = 0; index < count; ++index) {
                const int64_t offset = source + index * stride;
                const int64_t destination = position + index;
                switch (mode) {
                    case 0: reinterpret_cast<__gm__ int64_t *>(output)[destination] = input[offset] != 0; break;
                    case 1: scalarSquare<uint8_t>(input, output, offset, destination); break;
                    case 2: scalarSquare<uint16_t>(input, output, offset, destination); break;
                    case 3: scalarSquare<uint32_t>(input, output, offset, destination); break;
                    case 4: scalarSquare<uint64_t>(input, output, offset, destination); break;
                    case 8: complexSquare<float>(input, output, offset, destination, conjugate); break;
                }
            }
        }
        position += count;
    }
    if (mode >= 5 && mode <= 7) return;
    // Write back scalar stores. DMA-only paths do not need a cache clean.
    GlobalTensor<uint8_t> written;
    written.SetGlobalBuffer(output);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(written);
}
