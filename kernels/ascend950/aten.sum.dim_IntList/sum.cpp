#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void FoldRows(LocalTensor<float> data, LocalTensor<float> result,
                                uint32_t width, uint32_t valid, uint8_t stride) {
    uint32_t live = width;
    while (live > 64) {
        const uint32_t split = ((live + 127) / 128) * 64;
        const uint32_t upper = live - split;
        for (uint32_t col = 0; col < upper; col += 64) {
            const uint32_t mask = upper - col < 64 ? upper - col : 64;
            Add(data[col], data[col], data[split + col], static_cast<int32_t>(mask),
                static_cast<uint8_t>(valid), {1, 1, 1, stride, stride, stride});
        }
        PipeBarrier<PIPE_V>();
        live = split;
    }
    WholeReduceSum(result, data, static_cast<int32_t>(live),
                   static_cast<uint8_t>(valid), 1, 1, stride);
}

__aicore__ inline void ResidentRows(GlobalTensor<float> src, GlobalTensor<float> dst,
                                    uint64_t begin, uint32_t n, uint32_t width) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 32768 * sizeof(float));
    auto data = storage.Get<float>();
    auto result = data[n * width];
    DataCopy(data, src[begin * width], n * width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    constexpr uint32_t maxRepeat = 255u & ~7u;
    for (uint32_t r = 0; r < n; r += maxRepeat) {
        const uint32_t valid = n - r < maxRepeat ? n - r : maxRepeat;
        FoldRows(data[r * width], result[r], width, valid, static_cast<uint8_t>(width / 8));
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if ((n & 7u) == 0) DataCopy(dst[begin], result, n);
    else DataCopyPad(dst[begin], result, DataCopyExtParams{1, n * 4, 0, 0, 0});
}

__aicore__ inline void VectorRows(GM_ADDR input, GM_ADDR output, uint64_t rows, uint32_t width) {
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    const uint64_t groups = (rows + 7) / 8;
    const uint64_t cores = GetBlockNum();
    const uint64_t id = GetBlockIdx();
    const uint64_t base = groups / cores;
    const uint64_t extra = groups % cores;
    const uint64_t begin = (id * base + (id < extra ? id : extra)) * 8;
    uint64_t end = begin + (base + (id < extra ? 1 : 0)) * 8;
    if (end > rows) end = rows;
    if (begin >= end) return;
    if ((end - begin) * (width + 1u) <= 32768u) {
        ResidentRows(src, dst, begin, static_cast<uint32_t>(end - begin), width);
        return;
    }
    const uint32_t capacity = (16384 / width) & ~7u;
    const uint32_t batch = capacity < 128 ? capacity : 128;
    const uint8_t stride = static_cast<uint8_t>(width / 8);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(inQueue, 2, 16384 * sizeof(float));
    pipe.InitBuffer(outQueue, 2, 128 * sizeof(float));
    uint64_t next = begin;
    auto first = inQueue.AllocTensor<float>();
    uint32_t n = end - next < batch ? static_cast<uint32_t>(end - next) : batch;
    DataCopy(first, src[next * width], n * width);
    inQueue.EnQue(first);
    next += n;
    for (uint64_t pos = begin; pos < end; pos += batch) {
        const uint32_t valid = end - pos < batch ? static_cast<uint32_t>(end - pos) : batch;
        if (next < end) {
            auto ahead = inQueue.AllocTensor<float>();
            n = end - next < batch ? static_cast<uint32_t>(end - next) : batch;
            DataCopy(ahead, src[next * width], n * width);
            inQueue.EnQue(ahead);
            next += n;
        }
        auto data = inQueue.DeQue<float>();
        auto result = outQueue.AllocTensor<float>();
        FoldRows(data, result, width, valid, stride);
        outQueue.EnQue(result);
        inQueue.FreeTensor(data);
        auto ready = outQueue.DeQue<float>();
        if ((valid & 7u) == 0) DataCopy(dst[pos], ready, valid);
        else DataCopyPad(dst[pos], ready, DataCopyExtParams{1, valid * 4, 0, 0, 0});
        outQueue.FreeTensor(ready);
    }
}

template<class Elem>
__aicore__ inline void TiledSum(GM_ADDR input, GM_ADDR output, uint64_t outer,
                                uint64_t reduced, uint64_t inner) {
    constexpr uint32_t tile = 16384;
    constexpr uint32_t stripe = 256;
    constexpr uint32_t align = 32 / sizeof(Elem);
    constexpr uint32_t bytes = sizeof(Elem);
    GlobalTensor<Elem> src, dst;
    src.SetGlobalBuffer((__gm__ Elem*)input);
    dst.SetGlobalBuffer((__gm__ Elem*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (tile + 2 * stripe) * sizeof(float) +
                             (sizeof(Elem) == 2 ? tile * sizeof(Elem) : 0));
    auto acc = storage.Get<float>();
    auto partial = acc[stripe];
    auto work = acc[2 * stripe];
    auto raw = work.template ReinterpretCast<Elem>();
    if constexpr (sizeof(Elem) == 2) {
        raw = acc[tile + 2 * stripe].template ReinterpretCast<Elem>();
    }
    const uint64_t stripes = (inner + stripe - 1) / stripe;
    const uint64_t tasks = outer * stripes;
    for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const uint64_t group = task / stripes;
        const uint64_t col = (task % stripes) * stripe;
        const uint32_t cols = inner - col < stripe ? static_cast<uint32_t>(inner - col) : stripe;
        const uint32_t pitch = ((cols + align - 1) / align) * align;
        const uint64_t start = group * reduced * inner + col;
        if (inner == 1) {
            for (uint64_t k = 0; k < reduced; k += tile) {
                const uint32_t len = reduced - k < tile ? static_cast<uint32_t>(reduced - k) : tile;
                DataCopyPad(raw, src[start + k], DataCopyExtParams{1, len * bytes, 0, 0, 0},
                            DataCopyPadExtParams<Elem>{false, 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
                if constexpr (sizeof(Elem) == 2) {
                    Cast(work, raw, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                }
                uint32_t live = len;
                while (live > 64) {
                    const uint32_t split = ((live + 127) / 128) * 64;
                    Add(work, work, work[split], live - split);
                    PipeBarrier<PIPE_V>();
                    live = split;
                }
                if (k == 0) {
                    WholeReduceSum(acc, work, static_cast<int32_t>(live), 1, 1, 1, 8);
                } else {
                    WholeReduceSum(partial, work, static_cast<int32_t>(live), 1, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, partial, 1);
                }
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            const uint32_t capacity = tile / pitch;
            const uint64_t gap = inner - cols;
            for (uint64_t k = 0; k < reduced; k += capacity) {
                const uint32_t nr = reduced - k < capacity ? static_cast<uint32_t>(reduced - k) : capacity;
                const uint64_t offset = start + k * inner;
                if (gap == 0 && cols == pitch) {
                    DataCopy(raw, src[offset], nr * pitch);
                } else if (gap <= 0xffffffffULL / bytes) {
                    DataCopyPad(raw, src[offset],
                        DataCopyExtParams{static_cast<uint16_t>(nr), cols * bytes,
                                          static_cast<uint32_t>(gap * bytes), 0, 0},
                        DataCopyPadExtParams<Elem>{true, 0, static_cast<uint8_t>(pitch - cols), 0});
                } else {
                    for (uint32_t r = 0; r < nr; ++r) {
                        DataCopyPad(raw[r * pitch], src[offset + r * inner],
                            DataCopyExtParams{1, cols * bytes, 0, 0, 0},
                            DataCopyPadExtParams<Elem>{true, 0, static_cast<uint8_t>(pitch - cols), 0});
                    }
                }
                PipeBarrier<PIPE_ALL>();
                if constexpr (sizeof(Elem) == 2) {
                    Cast(work, raw, RoundMode::CAST_NONE, nr * pitch);
                    PipeBarrier<PIPE_V>();
                }
                uint32_t live = nr;
                while (live > 1) {
                    const uint32_t split = (live + 1) / 2;
                    Add(work, work, work[split * pitch], (live - split) * pitch);
                    PipeBarrier<PIPE_V>();
                    live = split;
                }
                if (k == 0) {
                    DataCopy(acc, work, pitch);
                } else {
                    Add(acc, acc, work, pitch);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        const uint64_t out = group * inner + col;
        if constexpr (sizeof(Elem) == 2) {
            Cast(raw, acc, RoundMode::CAST_RINT, cols);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(dst[out], raw, DataCopyExtParams{1, cols * bytes, 0, 0, 0});
        } else {
            DataCopyPad(dst[out], acc, DataCopyExtParams{1, cols * bytes, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void sum_native(GM_ADDR input, GM_ADDR output, uint32_t route, uint32_t count, uint32_t length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t ob = (route >> 1) & 63u;
    const uint32_t ib = (route >> 7) & 63u;
    const uint32_t rb = (route >> 13) & 63u;
    const uint64_t packed = static_cast<uint64_t>(count) | (static_cast<uint64_t>(length) << 32);
    const uint64_t outer = (1ULL << ob) | (packed & ((1ULL << ob) - 1));
    const uint64_t inner = (1ULL << ib) | ((packed >> ob) & ((1ULL << ib) - 1));
    const uint64_t reduced = (1ULL << rb) | (packed >> (ob + ib));
    if (route & 1u) {
        TiledSum<bfloat16_t>(input, output, outer, reduced, inner);
    } else if (inner == 1 && (reduced & 7u) == 0 && reduced / 8 <= 255) {
        VectorRows(input, output, outer, static_cast<uint32_t>(reduced));
    } else {
        TiledSum<float>(input, output, outer, reduced, inner);
    }
}

extern "C" void launch_sum(void* stream, void* input, void* output, uint32_t route, uint32_t count, uint32_t length) {
    const uint32_t blocks = route >> 19;
    sum_native<<<blocks, nullptr, stream>>>((uint8_t*)input, (uint8_t*)output, route, count, length);
}
