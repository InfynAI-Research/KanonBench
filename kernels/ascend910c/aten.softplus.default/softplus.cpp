#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileSize = 4096;

template<class T>
__aicore__ inline void Load(LocalTensor<T> local, GlobalTensor<T> global, uint32_t count) {
    if ((count * sizeof(T)) % 32 == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(local, global, params, padding);
    }
}

template<class T>
__aicore__ inline void Store(GlobalTensor<T> global, LocalTensor<T> local, uint32_t count) {
    if ((count * sizeof(T)) % 32 == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

__aicore__ inline void Softplus(LocalTensor<float> result, LocalTensor<float> input,
                               LocalTensor<float> work, LocalTensor<uint8_t> mask, uint32_t count) {
    Mins(work, input, 20.0f, count);
    Compares(mask, input, 20.0f, CMPMODE::LE, (count + 63u) & ~63u);
    PipeBarrier<PIPE_V>();
    Exp(work, work, count);
    PipeBarrier<PIPE_V>();
    Adds(work, work, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Ln(work, work, count);
    PipeBarrier<PIPE_V>();
    Select(result, mask, work, input, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
}

template<class T>
__aicore__ inline void Compute(LocalTensor<T> output, LocalTensor<T> input,
                              LocalTensor<float> promoted, LocalTensor<float> work,
                              LocalTensor<float> selected, LocalTensor<uint8_t> mask, uint32_t count) {
    if constexpr (sizeof(T) == sizeof(float)) {
        Softplus(output, input, work, mask, count);
    } else {
        Cast(promoted, input, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Softplus(selected, promoted, work, mask, count);
        PipeBarrier<PIPE_V>();
        Cast(output, selected, RoundMode::CAST_RINT, count);
    }
}

template<class T, uint32_t capacity>
__aicore__ inline void Single(GlobalTensor<T> source, GlobalTensor<T> destination, uint32_t count) {
    constexpr uint32_t bytes = capacity * sizeof(T);
    constexpr uint32_t floatBytes = capacity * sizeof(float);
    LocalTensor<T> input(TPosition::VECIN, 0, capacity);
    LocalTensor<T> output(TPosition::VECOUT, bytes, capacity);
    LocalTensor<float> work(TPosition::VECCALC, 2 * bytes, capacity);
    LocalTensor<float> promoted(TPosition::VECCALC, 2 * bytes + floatBytes, capacity);
    LocalTensor<float> selected(TPosition::VECCALC, 2 * bytes + 2 * floatBytes, capacity);
    LocalTensor<uint8_t> mask(TPosition::VECCALC, 2 * bytes + 3 * floatBytes,
                              (capacity + 255) / 256 * 32);
    Load(input, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compute(output, input, promoted, work, selected, mask, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Store(destination, output, count);
}

template<class T>
__aicore__ inline void Stream(GlobalTensor<T> source, GlobalTensor<T> destination, uint64_t count) {
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, tileSize * sizeof(T));
    pipe.InitBuffer(outputs, 2, tileSize * sizeof(T));
    pipe.InitBuffer(scratch, 3 * tileSize * sizeof(float) + tileSize / 8);
    auto promoted = scratch.Get<float>();
    auto work = promoted[tileSize];
    auto selected = promoted[2 * tileSize];
    auto mask = scratch.Get<uint8_t>()[3 * tileSize * sizeof(float)];
    for (uint64_t offset = 0; offset < count; offset += tileSize) {
        uint32_t valid = count - offset < tileSize ? count - offset : tileSize;
        auto incoming = inputs.AllocTensor<T>();
        Load(incoming, source[offset], valid);
        inputs.EnQue(incoming);
        auto input = inputs.DeQue<T>();
        auto output = outputs.AllocTensor<T>();
        Compute(output, input, promoted, work, selected, mask, valid);
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(input);
        outputs.EnQue(output);
        auto outgoing = outputs.DeQue<T>();
        Store(destination[offset], outgoing, valid);
        outputs.FreeTensor(outgoing);
    }
}

template<class T>
__aicore__ inline void Contiguous(GM_ADDR input, GM_ADDR output, uint64_t count) {
    uint64_t block = GetBlockIdx();
    uint64_t blocks = GetBlockNum();
    uint64_t vectors = (count + 63) / 64;
    uint64_t start = vectors * block / blocks * 64;
    uint64_t end = vectors * (block + 1) / blocks * 64;
    if (end > count) end = count;
    if (start >= end) return;
    GlobalTensor<T> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + start, end - start);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output) + start, end - start);
    if (end - start <= tileSize) {
        Single<T, tileSize>(source, destination, end - start);
    } else {
        Stream(source, destination, end - start);
    }
}
}

extern "C" __global__ __aicore__ void softplus_tiny_aligned(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 64;
    constexpr uint32_t bytes = capacity * sizeof(float);
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), count);
    LocalTensor<float> incoming(TPosition::VECIN, 0, capacity);
    LocalTensor<float> outgoing(TPosition::VECOUT, bytes, capacity);
    LocalTensor<float> work(TPosition::VECCALC, 2 * bytes, capacity);
    LocalTensor<uint8_t> mask(TPosition::VECCALC, 3 * bytes, 32);
    DataCopy(incoming, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Softplus(outgoing, incoming, work, mask, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(destination, outgoing, count);
}

extern "C" __global__ __aicore__ void softplus_tiny(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), count);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), count);
    Single<float, 64>(source, destination, count);
}

extern "C" __global__ __aicore__ void softplus_float(GM_ADDR input, GM_ADDR output, uint64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Contiguous<float>(input, output, count);
}

extern "C" __global__ __aicore__ void softplus_bfloat(GM_ADDR input, GM_ADDR output, uint64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Contiguous<bfloat16_t>(input, output, count);
}

extern "C" __global__ __aicore__ void softplus_half(GM_ADDR input, GM_ADDR output, uint64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Contiguous<half>(input, output, count);
}

namespace {
__aicore__ inline uint64_t PhysicalOffset(uint64_t index, __gm__ int64_t* meta, uint32_t rank) {
    if (!rank) return index;
    uint64_t offset = 0;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        uint64_t extent = meta[2 * axis];
        offset += (index % extent) * meta[2 * axis + 1];
        index /= extent;
    }
    return offset;
}

constexpr uint32_t genericTile = 1024;

__aicore__ inline void GeneralMath(LocalTensor<float> result, LocalTensor<float> input,
                                  float beta, float threshold, uint32_t count) {
    LocalTensor<float> scaled(TPosition::VECCALC, 16384, genericTile);
    LocalTensor<float> exponential(TPosition::VECCALC, 20480, genericTile);
    LocalTensor<float> sum(TPosition::VECCALC, 24576, genericTile);
    LocalTensor<float> correction(TPosition::VECCALC, 28672, genericTile);
    LocalTensor<float> positive(TPosition::VECCALC, 32768, genericTile);
    LocalTensor<uint8_t> mask(TPosition::VECCALC, 36864, genericTile / 8);
    Muls(scaled, input, beta, count);
    PipeBarrier<PIPE_V>();
    Compares(mask, scaled, threshold, CMPMODE::GT, (count + 63u) & ~63u);
    Abs(exponential, scaled, count);
    Maxs(positive, scaled, 0.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(exponential, exponential, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(exponential, exponential, count);
    PipeBarrier<PIPE_V>();
    Adds(sum, exponential, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(correction, sum, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Sub(correction, exponential, correction, count);
    Ln(sum, sum, count);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, correction, count);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, positive, count);
    Duplicate(exponential, beta, count);
    PipeBarrier<PIPE_V>();
    Div(sum, sum, exponential, count);
    PipeBarrier<PIPE_V>();
    Select(result, mask, input, sum, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
}

template<class T>
__aicore__ inline void Generic(GM_ADDR input, GM_ADDR output, GM_ADDR metadata, uint64_t count,
                              uint64_t inner, uint32_t rank, float beta, float threshold) {
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    GlobalTensor<T> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output), count);
    LocalTensor<T> incoming(TPosition::VECIN, 0, genericTile);
    LocalTensor<T> outgoing(TPosition::VECOUT, 4096, genericTile);
    LocalTensor<float> promoted(TPosition::VECCALC, 8192, genericTile);
    LocalTensor<float> result(TPosition::VECCALC, 12288, genericTile);
    uint64_t vectors = (count + 63) / 64;
    uint64_t start = vectors * GetBlockIdx() / GetBlockNum() * 64;
    uint64_t end = vectors * (GetBlockIdx() + 1) / GetBlockNum() * 64;
    if (end > count) end = count;
    for (uint64_t offset = start; offset < end;) {
        uint32_t valid = end - offset < genericTile ? end - offset : genericTile;
        if (inner) {
            uint64_t remaining = inner - offset % inner;
            if (remaining < valid) valid = remaining;
            Load(incoming, source[PhysicalOffset(offset, meta, rank)], valid);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            for (uint32_t lane = 0; lane < valid; ++lane) {
                incoming.SetValue(lane, source.GetValue(PhysicalOffset(offset + lane, meta, rank)));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if constexpr (sizeof(T) == sizeof(float)) {
            GeneralMath(outgoing, incoming, beta, threshold, valid);
        } else {
            Cast(promoted, incoming, RoundMode::CAST_NONE, valid);
            PipeBarrier<PIPE_V>();
            GeneralMath(result, promoted, beta, threshold, valid);
            PipeBarrier<PIPE_V>();
            Cast(outgoing, result, RoundMode::CAST_RINT, valid);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Store(destination[offset], outgoing, valid);
        PipeBarrier<PIPE_ALL>();
        offset += valid;
    }
}
}

extern "C" __global__ __aicore__ void softplus_generic(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
    uint64_t count, uint64_t inner, uint32_t rank, uint32_t type, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (type == 0) Generic<float>(input, output, metadata, count, inner, rank, beta, threshold);
    else if (type == 1) Generic<bfloat16_t>(input, output, metadata, count, inner, rank, beta, threshold);
    else Generic<half>(input, output, metadata, count, inner, rank, beta, threshold);
}
