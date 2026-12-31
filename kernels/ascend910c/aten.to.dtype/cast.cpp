#include "kernel_operator.h"
using namespace AscendC;

template<class T>
__aicore__ inline void read_span(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
    if ((n & 15u) == 0) DataCopy(dst, src, n);
    else DataCopyPad(dst, src, DataCopyExtParams{1, uint32_t(n * sizeof(T)), 0, 0, 0},
                     DataCopyPadExtParams<T>{});
}

template<class T>
__aicore__ inline void write_span(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
    if ((n & 15u) == 0) DataCopy(dst, src, n);
    else DataCopyPad(dst, src, DataCopyExtParams{1, uint32_t(n * sizeof(T)), 0, 0, 0});
}

template<class Source, class Dest, RoundMode rounding>
__aicore__ inline void dense_cast(GM_ADDR source, GM_ADDR dest, uint32_t first, uint32_t count) {
    constexpr uint32_t tile = 8192;
    constexpr uint32_t capacity = 2 * tile;
    GlobalTensor<Source> input;
    GlobalTensor<Dest> output;
    input.SetGlobalBuffer((__gm__ Source*)source + first, count);
    output.SetGlobalBuffer((__gm__ Dest*)dest + first, count);
    if (count <= capacity) {
        LocalTensor<Source> loaded(TPosition::VECIN, 0, capacity);
        LocalTensor<Dest> converted(TPosition::VECOUT, capacity * sizeof(Source), capacity);
        read_span(loaded, input, count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(converted, loaded, rounding, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        write_span(output, converted, count);
        return;
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(inQueue, 2, tile * sizeof(Source));
    pipe.InitBuffer(outQueue, 2, tile * sizeof(Dest));
    if constexpr (sizeof(Source) == 4 && sizeof(Dest) == 2) {
        const uint32_t last = ((count - 1) / tile) * tile;
        const uint32_t tail = count - last;
        const UnaryRepeatParams strides{1, 1, 4, 8};
        auto firstInput = inQueue.AllocTensor<Source>();
        DataCopy(firstInput, input, tile);
        inQueue.EnQue(firstInput);
        auto secondInput = inQueue.AllocTensor<Source>();
        DataCopy(secondInput, input[tile], tile);
        inQueue.EnQue(secondInput);
        SetMaskNorm();
        SetVectorMask<float>(0, ~uint64_t{0});
        auto firstLoaded = inQueue.DeQue<Source>();
        auto firstOutput = outQueue.AllocTensor<Dest>();
        Cast<Dest, Source, false>(firstOutput, firstLoaded, rounding, uint64_t(64), uint8_t(tile / 64), strides);
        outQueue.EnQue(firstOutput);
        inQueue.FreeTensor(firstLoaded);
        for (uint32_t offset = tile; offset < last; offset += tile) {
            auto next = inQueue.AllocTensor<Source>();
            if (offset + tile == last) read_span(next, input[last], tail);
            else DataCopy(next, input[offset + tile], tile);
            inQueue.EnQue(next);
            auto loaded = inQueue.DeQue<Source>();
            auto converted = outQueue.AllocTensor<Dest>();
            Cast<Dest, Source, false>(converted, loaded, rounding, uint64_t(64), uint8_t(tile / 64), strides);
            outQueue.EnQue(converted);
            inQueue.FreeTensor(loaded);
            auto previous = outQueue.DeQue<Dest>();
            DataCopy(output[offset - tile], previous, tile);
            outQueue.FreeTensor(previous);
        }
        auto finalInput = inQueue.DeQue<Source>();
        auto finalOutput = outQueue.AllocTensor<Dest>();
        Cast(finalOutput, finalInput, rounding, tail);
        outQueue.EnQue(finalOutput);
        inQueue.FreeTensor(finalInput);
        auto previous = outQueue.DeQue<Dest>();
        DataCopy(output[last - tile], previous, tile);
        outQueue.FreeTensor(previous);
        auto ready = outQueue.DeQue<Dest>();
        write_span(output[last], ready, tail);
        outQueue.FreeTensor(ready);
        return;
    }
    for (uint32_t offset = 0; offset < count; offset += tile) {
        uint32_t size = count - offset < tile ? count - offset : tile;
        auto staging = inQueue.AllocTensor<Source>();
        read_span(staging, input[offset], size);
        inQueue.EnQue(staging);
        auto loaded = inQueue.DeQue<Source>();
        auto converted = outQueue.AllocTensor<Dest>();
        Cast(converted, loaded, rounding, size);
        outQueue.EnQue(converted);
        inQueue.FreeTensor(loaded);
        auto ready = outQueue.DeQue<Dest>();
        write_span(output[offset], ready, size);
        outQueue.FreeTensor(ready);
    }
}

__aicore__ inline void broadcast_bool(GM_ADDR source, GM_ADDR dest, uint32_t first, uint32_t count) {
    // Both signed zeros are false, all other bit patterns including NaNs are true.
    // Bring in one word through MTE2. The scalar path only reads UB.
    GlobalTensor<uint32_t> input;
    input.SetGlobalBuffer((__gm__ uint32_t*)source, 1);
    LocalTensor<uint32_t> lane(TPosition::VECIN, 16384, 8);
    DataCopyPad(lane, input, DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<uint32_t>{});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const uint32_t bits = lane.GetValue(0);
    const int32_t packed = (bits & 0x7fffffffU) ? 0x01010101 : 0;
    constexpr uint32_t words = 4096;
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer((__gm__ int32_t*)(dest + first));
    LocalTensor<int32_t> local(TPosition::VECCALC, 0, words);
    Duplicate(local, packed, count < 4 * words ? (count + 3) / 4 : words);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (uint32_t pos = 0; pos < count; pos += words * 4) {
        const uint32_t bytes = count - pos < words * 4 ? count - pos : words * 4;
        if (bytes % 32 == 0) DataCopy(output[pos / 4], local, bytes / 4);
        else DataCopyPad(output[pos / 4], local, DataCopyExtParams{1, bytes, 0, 0, 0});
    }
}

extern "C" __global__ __aicore__ void cast_dtype(GM_ADDR source, GM_ADDR dest, uint32_t count,
                                                  uint32_t mode, uint32_t span) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t first = GetBlockIdx() * span;
    if (first >= count) return;
    const uint32_t size = count - first < span ? count - first : span;
    if (mode == 0) dense_cast<bfloat16_t, float, RoundMode::CAST_NONE>(source, dest, first, size);
    else if (mode == 1) dense_cast<float, bfloat16_t, RoundMode::CAST_RINT>(source, dest, first, size);
    else broadcast_bool(source, dest, first, size);
}

template<class S, class D, RoundMode mode>
__aicore__ inline void uniform_cast(GM_ADDR in, GM_ADDR out, uint32_t repeats) {
    constexpr uint32_t capacity = 16384;
    const uint32_t n = repeats * 64;
    const uint32_t start = GetBlockIdx() * 2 * n;
    GlobalTensor<S> src;
    GlobalTensor<D> dst;
    src.SetGlobalBuffer((__gm__ S*)in + start);
    dst.SetGlobalBuffer((__gm__ D*)out + start);
    LocalTensor<S> a(TPosition::VECIN, 0, capacity);
    LocalTensor<D> b(TPosition::VECOUT, capacity * sizeof(S), capacity);
    const UnaryRepeatParams stride{1, 1, uint8_t(2 * sizeof(D)), uint8_t(2 * sizeof(S))};
    DataCopy(a, src, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(a[n], src[n], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    SetMaskNorm();
    SetVectorMask<float>(0, ~uint64_t{0});
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<D, S, false>(b, a, mode, uint64_t(64), uint8_t(repeats), stride);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Cast<D, S, false>(b[n], a[n], mode, uint64_t(64), uint8_t(repeats), stride);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, b, n);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(dst[n], b[n], n);
}

extern "C" __global__ __aicore__ void narrow_direct(GM_ADDR in, GM_ADDR out, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uniform_cast<float, bfloat16_t, RoundMode::CAST_RINT>(in, out, repeats);
}

extern "C" __global__ __aicore__ void widen_direct(GM_ADDR in, GM_ADDR out, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uniform_cast<bfloat16_t, float, RoundMode::CAST_NONE>(in, out, repeats);
}


#include "panels.h"

template<bool uniform>
__global__ __aicore__ void widen_tile(GM_ADDR source, GM_ADDR dest, uint32_t span, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t cap = 4096;
    const uint32_t first = GetBlockIdx() * span;
    uint32_t n = span;
    if constexpr (!uniform) {
        if (count - first < span) n = count - first;
    }
    GlobalTensor<bfloat16_t> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)source + first, n);
    dst.SetGlobalBuffer((__gm__ float*)dest + first, n);
    LocalTensor<bfloat16_t> x(TPosition::VECIN, 0, cap);
    LocalTensor<float> y(TPosition::VECOUT, cap * sizeof(bfloat16_t), cap);
    DataCopy(x, src, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetMaskNorm();
    SetVectorMask<float>(0, ~uint64_t{0});
    const UnaryRepeatParams strides{1, 1, 8, 4};
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast<float, bfloat16_t, false>(y, x, RoundMode::CAST_NONE, uint64_t(64), uint8_t(n / 64), strides);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, y, n);
}

extern "C" __global__ __aicore__ void narrow_edge(GM_ADDR source, GM_ADDR dest, uint32_t repeats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    cast_edge<float, bfloat16_t, RoundMode::CAST_RINT>(source, dest, repeats);
}


// The source is a scalar broadcast (all nontrivial strides equal zero).
// Read its actual word for each call. Clear the sign only, so either
// signed zero converts to false and all other bit patterns convert to true.
__global__ __aicore__ void broadcast_word(GM_ADDR source, GM_ADDR dest, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t bits = ReadGmBypassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t*>(source));
    const int32_t packed = (bits & 0x7fffffffu) ? 0x01010101 : 0;
    LocalTensor<int32_t> local(TPosition::VECOUT, 0, 4096);
    Duplicate(local, packed, (bytes + 3) / 4);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dest));
    const DataCopyExtParams store{1, bytes, 0, 0, 0};
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(output, local, store);
}


extern "C" bool try_panels(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, bool);

extern "C" void launch_dtype(void* stream, uint8_t* source, uint8_t* dest, uint32_t count,
                              uint32_t mode, uint32_t blocks, uint32_t span) {
    if (mode == 2 && count <= 4096u * sizeof(int32_t)) {
        broadcast_word<<<1, nullptr, stream>>>(source, dest, count);
        return;
    }
    constexpr uint32_t lanes = 128;
    const bool aligned = !((reinterpret_cast<uintptr_t>(source) |
        reinterpret_cast<uintptr_t>(dest)) & 31u);
    if (try_panels(stream, source, dest, count, mode, blocks, span, aligned)) return;
    if (mode == 0 && count <= 16384 && !(count % 64) && aligned) {
        if (blocks * span == count)
            widen_tile<true><<<blocks, nullptr, stream>>>(source, dest, span, count);
        else
            widen_tile<false><<<blocks, nullptr, stream>>>(source, dest, span, count);
        return;
    }
    if (mode < 2 && !(count % lanes) && aligned) {
        const uint32_t groups = count / lanes;
        if (count <= 16384) {
            uint32_t pieces = 1 + (count - 1) / 2048;
            while (groups % pieces) --pieces;
            const uint32_t halfRepeats = groups / pieces;
            if (halfRepeats <= 32) {
                narrow_edge<<<pieces, nullptr, stream>>>(source, dest, halfRepeats);
                return;
            }
        }
        uint32_t cores = 1 + (groups - 1) / 64;
        if (cores > 48) cores = 48;
        while (groups % cores) --cores;
        const uint32_t repeats = groups / cores;
        if (repeats <= 128) {
            if (mode == 0) widen_direct<<<cores, nullptr, stream>>>(source, dest, repeats);
            else narrow_direct<<<cores, nullptr, stream>>>(source, dest, repeats);
            return;
        }
    }
    cast_dtype<<<blocks, nullptr, stream>>>(source, dest, count, mode, span);
}
