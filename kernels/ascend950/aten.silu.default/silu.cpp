#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileSize = 4096;
enum LoadPolicy { Contiguous, StrideTwo, PaddedRows, Irregular };

struct Range {
    int64_t begin;
    int64_t end;
};

__aicore__ inline Range Partition(int64_t count) {
    const int64_t block = GetBlockIdx();
    const int64_t blocks = GetBlockNum();
    const int64_t vectors = (count - 1) / 64 + 1;
    const int64_t base = vectors / blocks;
    const int64_t extra = vectors % blocks;
    const int64_t first = (block * base + (block < extra ? block : extra)) * 64;
    const int64_t last = first + (base + (block < extra ? 1 : 0)) * 64;
    return {first, last < count ? last : count};
}

__aicore__ inline int64_t Offset(int64_t index, __gm__ int64_t* meta, int32_t rank) {
    int64_t offset = 0;
    for (int32_t axis = 0; axis < rank; ++axis) {
        const int64_t size = meta[2 * axis];
        offset += (index % size) * meta[2 * axis + 1];
        index /= size;
    }
    return rank == 0 ? index : offset;
}

template <typename T>
__aicore__ inline void Load(LocalTensor<T> local, GlobalTensor<T> global, uint32_t count) {
    const uint32_t bytes = count * sizeof(T);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(((32 - (bytes & 31)) & 31) / sizeof(T)), 0};
        DataCopyPad(local, global, params, pad);
    }
}

template <typename T>
__aicore__ inline void Store(GlobalTensor<T> global, LocalTensor<T> local, uint32_t count) {
    const uint32_t bytes = count * sizeof(T);
    if ((bytes & 31) == 0 && (reinterpret_cast<uint64_t>(global.GetPhyAddr()) & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

__aicore__ inline void SiluFloat(LocalTensor<float> result, LocalTensor<float> values,
                                LocalTensor<float> denominator, uint32_t count) {
    Muls(denominator, values, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(denominator, denominator, count);
    PipeBarrier<PIPE_V>();
    Adds(denominator, denominator, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(result, values, denominator, count);
}

template <typename T, uint32_t capacity>
__aicore__ inline void ComputePart(LocalTensor<T> target, LocalTensor<T> source,
                                   uint32_t offset, uint32_t length) {
    constexpr uint32_t dataBytes = capacity * sizeof(T);
    constexpr uint32_t floatBytes = capacity * sizeof(float);
    LocalTensor<float> denominator(TPosition::VECCALC, 2 * dataBytes, capacity);
    if constexpr (sizeof(T) == sizeof(float)) {
        SiluFloat(target[offset], source[offset], denominator[offset], length);
    } else {
        LocalTensor<float> values(TPosition::VECCALC, 2 * dataBytes + floatBytes, capacity);
        LocalTensor<float> result(TPosition::VECCALC, 2 * dataBytes + 2 * floatBytes, capacity);
        Cast(values[offset], source[offset], RoundMode::CAST_NONE, length);
        PipeBarrier<PIPE_V>();
        SiluFloat(result[offset], values[offset], denominator[offset], length);
        PipeBarrier<PIPE_V>();
        Cast(target[offset], result[offset], RoundMode::CAST_RINT, length);
    }
}

template <typename T, bool aligned = false>
__aicore__ inline void SingleTile(GM_ADDR src, GM_ADDR dst, uint32_t count,
                                  uint32_t base, uint32_t extra) {
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = (block * base + (block < extra ? block : extra)) * 64;
    uint32_t length = (base + (block < extra ? 1u : 0u)) * 64;
    if constexpr (!aligned) {
        if (begin >= count) return;
        if (length > count - begin) length = count - begin;
    }
    GlobalTensor<T> input;
    GlobalTensor<T> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src) + begin, length);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst) + begin, length);

    constexpr uint32_t capacity = __is_same(T, bfloat16_t) ? 8192 : tileSize;
    constexpr uint32_t dataBytes = capacity * sizeof(T);
    LocalTensor<T> source(TPosition::VECIN, 0, capacity);
    LocalTensor<T> target(TPosition::VECOUT, dataBytes, capacity);
    const uint32_t first = length > capacity / 2 ? (length / 128) * 64 : length;
    const uint32_t second = length - first;
    if constexpr (aligned) DataCopy(source, input, first);
    else Load(source, input, first);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (second != 0) {
        if constexpr (aligned) DataCopy(source[first], input[first], second);
        else Load(source[first], input[first], second);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputePart<T, capacity>(target, source, 0, first);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (aligned) DataCopy(output, target, first);
    else Store(output, target, first);
    if (second != 0) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        ComputePart<T, capacity>(target, source, first, second);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        if constexpr (aligned) DataCopy(output[first], target[first], second);
        else Store(output[first], target[first], second);
    }
}

template <typename T, LoadPolicy policy, int depth>
class SiluKernel {
    TPipe pipe;
    TQue<QuePosition::VECIN, depth> inputQueue;
    TQue<QuePosition::VECOUT, depth> outputQueue;
    TBuf<QuePosition::VECCALC> work;
    TBuf<QuePosition::VECCALC> packed;
    GlobalTensor<T> input;
    GlobalTensor<T> output;

    __aicore__ inline void Compute(uint32_t count) {
        auto source = inputQueue.template DeQue<T>();
        auto target = outputQueue.template AllocTensor<T>();
        auto scratch = work.Get<float>();
        if constexpr (sizeof(T) == 4) {
            SiluFloat(target, source, scratch, count);
        } else {
            auto values = scratch[tileSize];
            auto result = scratch[2 * tileSize];
            if constexpr (policy == StrideTwo) {
                auto compact = packed.Get<T>();
                uint64_t retained = 0;
                GatherMask(compact, source, static_cast<uint8_t>(1), true, 2 * count - 1,
                           GatherMaskParams{1, 1, 8, 0}, retained);
                PipeBarrier<PIPE_V>();
                Cast(values, compact, RoundMode::CAST_NONE, count);
            } else {
                Cast(values, source, RoundMode::CAST_NONE, count);
            }
            PipeBarrier<PIPE_V>();
            SiluFloat(result, values, scratch, count);
            PipeBarrier<PIPE_V>();
            Cast(target, result, RoundMode::CAST_RINT, count);
        }
        outputQueue.EnQue(target);
        inputQueue.FreeTensor(source);
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR dst, int64_t count, int64_t width = 0,
                               int64_t pitch = 0, __gm__ int64_t* meta = nullptr, int32_t rank = 0) {
        const auto range = Partition(count);
        if (range.begin >= range.end) return;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst), count);
        constexpr uint32_t inputSize = policy == StrideTwo ? 2 * tileSize : tileSize;
        pipe.InitBuffer(inputQueue, depth, inputSize * sizeof(T));
        pipe.InitBuffer(outputQueue, depth, tileSize * sizeof(T));
        pipe.InitBuffer(work, (sizeof(T) == 4 ? 1 : 3) * tileSize * sizeof(float));
        if constexpr (policy == StrideTwo) pipe.InitBuffer(packed, tileSize * sizeof(T));
        int64_t position = range.begin;
        while (position < range.end) {
            const int64_t remaining = range.end - position;
            uint32_t length = remaining < tileSize ? static_cast<uint32_t>(remaining) : tileSize;
            auto local = inputQueue.template AllocTensor<T>();
            if constexpr (policy == StrideTwo) {
                Load(local, input[position * 2], 2 * length - 1);
            } else if constexpr (policy == PaddedRows) {
                const int64_t column = position % width;
                const int64_t available = width - column;
                if (available < length) length = static_cast<uint32_t>(available);
                Load(local, input[(position / width) * pitch + column], length);
            } else if constexpr (policy == Irregular) {
                if (rank > 0 && meta[1] == 1) {
                    const int64_t available = meta[0] - position % meta[0];
                    if (available < length) length = static_cast<uint32_t>(available);
                    Load(local, input[Offset(position, meta, rank)], length);
                } else {
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t lane = 0; lane < length; ++lane) {
                        local.SetValue(lane, input.GetValue(Offset(position + lane, meta, rank)));
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                Load(local, input[position], length);
            }
            inputQueue.EnQue(local);
            Compute(length);
            auto result = outputQueue.template DeQue<T>();
            Store(output[position], result, length);
            outputQueue.FreeTensor(result);
            position += length;
        }
    }
};

template <typename T>
__aicore__ inline void Dense(GM_ADDR src, GM_ADDR dst, int64_t count) {
    if (count <= 56 * tileSize) {
        SiluKernel<T, Contiguous, 1> kernel;
        kernel.Run(src, dst, count);
    } else {
        SiluKernel<T, Contiguous, 2> kernel;
        kernel.Run(src, dst, count);
    }
}

template <typename T>
__aicore__ inline void General(GM_ADDR src, GM_ADDR dst, GM_ADDR metadata, int64_t count, int32_t rank) {
    SiluKernel<T, Irregular, 1> kernel;
    kernel.Run(src, dst, count, 0, 0, reinterpret_cast<__gm__ int64_t*>(metadata), rank);
}

}

extern "C" __global__ __aicore__ void silu_stride(GM_ADDR src, GM_ADDR dst, int64_t count,
                                                int64_t width, int64_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SiluKernel<bfloat16_t, StrideTwo, 1> kernel;
    kernel.Run(src, dst, count, width, pitch);
}

extern "C" __global__ __aicore__ void silu_rows(GM_ADDR src, GM_ADDR dst, int64_t count,
                                              int64_t width, int64_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SiluKernel<bfloat16_t, PaddedRows, 1> kernel;
    kernel.Run(src, dst, count, width, pitch);
}

extern "C" __global__ __aicore__ void silu_single_bf16(GM_ADDR src, GM_ADDR dst, uint32_t count,
                                                     uint32_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<bfloat16_t>(src, dst, count, base, extra);
}

extern "C" __global__ __aicore__ void silu_single_fp32(GM_ADDR src, GM_ADDR dst, uint32_t count,
                                                     uint32_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<float>(src, dst, count, base, extra);
}

extern "C" __global__ __aicore__ void silu_aligned_bf16(GM_ADDR src, GM_ADDR dst,
                                                      uint32_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<bfloat16_t, true>(src, dst, 0, base, extra);
}

extern "C" __global__ __aicore__ void silu_aligned_fp32(GM_ADDR src, GM_ADDR dst,
                                                      uint32_t base, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SingleTile<float, true>(src, dst, 0, base, extra);
}

extern "C" __global__ __aicore__ void silu_dense(GM_ADDR src, GM_ADDR dst, int64_t count, int32_t type) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (type == 0) Dense<bfloat16_t>(src, dst, count);
    else if (type == 1) Dense<half>(src, dst, count);
    else Dense<float>(src, dst, count);
}

extern "C" __global__ __aicore__ void silu_general(GM_ADDR src, GM_ADDR dst, GM_ADDR metadata,
                                                 int64_t count, int32_t rank, int32_t type) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (type == 0) General<bfloat16_t>(src, dst, metadata, count, rank);
    else if (type == 1) General<half>(src, dst, metadata, count, rank);
    else General<float>(src, dst, metadata, count, rank);
}
