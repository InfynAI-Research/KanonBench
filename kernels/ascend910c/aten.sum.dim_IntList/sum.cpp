#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void inputReady() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline void outputReady() {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

template<class Elem>
__aicore__ inline void writeSpan(GlobalTensor<Elem> dst, LocalTensor<Elem> data, uint32_t n) {
    if (n % (32 / sizeof(Elem)) == 0) {
        DataCopy(dst, data, n);
    } else {
        DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(Elem)), 0, 0, 0};
        DataCopyPad(dst, data, p);
    }
}

template<class Elem>
__aicore__ inline void columns(GM_ADDR input, GM_ADDR output, uint32_t count, uint32_t rows, uint32_t width) {
    constexpr uint32_t tile = 128;
    constexpr uint32_t capacity = 128;
    constexpr uint32_t block = 32 / sizeof(Elem);
    constexpr uint32_t space = (capacity + 1) * tile;
    GlobalTensor<Elem> src, dst;
    src.SetGlobalBuffer((__gm__ Elem*)input);
    dst.SetGlobalBuffer((__gm__ Elem*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, space * (sizeof(Elem) == 4 ? 4 : 6));
    auto values = storage.Get<float>();
    auto raw = storage.Get<Elem>();
    if constexpr (sizeof(Elem) == 2) raw = raw[space * 2];
    const uint32_t tiles = (width - 1) / tile + 1;
    const uint64_t jobs = static_cast<uint64_t>(count) * tiles;
    for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        const uint64_t outer = job / tiles;
        const uint32_t col = static_cast<uint32_t>(job % tiles) * tile;
        const uint32_t n = width - col < tile ? width - col : tile;
        const uint32_t pitch = (n + block - 1) / block * block;
        const uint64_t gap = static_cast<uint64_t>(width - n) * sizeof(Elem);
        for (uint64_t first = 0; first < rows; first += capacity) {
            const uint32_t active = rows - first < capacity ? static_cast<uint32_t>(rows - first) : capacity;
            const uint32_t offset = first == 0 ? 0 : tile;
            const uint64_t base = (outer * rows + first) * width + col;
            auto x = raw[offset];
            auto v = values[offset];
            if (n == pitch && gap == 0) {
                DataCopy(x, src[base], active * n);
            } else if (n == pitch && gap % 32 == 0 && gap / 32 <= 65535) {
                DataCopyParams p{static_cast<uint16_t>(active), static_cast<uint16_t>(n / block), static_cast<uint16_t>(gap / 32), 0};
                DataCopy(x, src[base], p);
            } else {
                DataCopyPadExtParams<Elem> pad{true, 0, static_cast<uint8_t>(pitch - n), static_cast<Elem>(0)};
                DataCopyExtParams p{static_cast<uint16_t>(active), static_cast<uint32_t>(n * sizeof(Elem)), 0, 0, 0};
                if (gap <= 0xffffffffULL) {
                    p.srcStride = static_cast<uint32_t>(gap);
                    DataCopyPad(x, src[base], p, pad);
                } else {
                    p.blockCount = 1;
                    for (uint32_t r = 0; r < active; ++r)
                        DataCopyPad(x[r * pitch], src[base + static_cast<uint64_t>(r) * width], p, pad);
                }
            }
            inputReady();
            if constexpr (sizeof(Elem) == 2) {
                Cast(v, x, RoundMode::CAST_NONE, active * pitch);
                PipeBarrier<PIPE_V>();
            }
            uint32_t live = active;
            while (live > 1) {
                const uint32_t next = (live + 1) / 2;
                Add(v, v, v[next * pitch], (live - next) * pitch);
                PipeBarrier<PIPE_V>();
                live = next;
            }
            if (first != 0) {
                Add(values, values, v, pitch);
                PipeBarrier<PIPE_V>();
            }
            if (first + active < rows) PipeBarrier<PIPE_ALL>();
        }
        if constexpr (sizeof(Elem) == 2) Cast(raw, values, RoundMode::CAST_RINT, n);
        outputReady();
        writeSpan(dst[outer * width + col], raw, n);
        if (job + GetBlockNum() < jobs) PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void lastRows(GM_ADDR input, GM_ADDR output, uint32_t count, uint32_t rows) {
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input);
    dst.SetGlobalBuffer((__gm__ float*)output);
    if (count == 1 && rows <= 8) {
        float sum = src.GetValue(0);
        for (uint32_t i = 1; i < rows; ++i) sum += src.GetValue(i);
        dst.SetValue(0, sum);
        return;
    }
    constexpr uint32_t span = 8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (2 * span + 2048 + 64) * sizeof(float));
    auto values = storage.Get<float>();
    auto partial = values[2 * span];
    auto sums = partial[2048];
    const bool direct = rows <= 64;
    const bool grouped = rows % 64 == 0 && rows <= 512;
    const uint32_t blocks = GetBlockNum();
    const uint64_t groups = (static_cast<uint64_t>(count) + 7) / 8;
    const uint64_t begin = groups * GetBlockIdx() / blocks * 8;
    uint64_t end = groups * (GetBlockIdx() + 1) / blocks * 8;
    if (end > count) end = count;
    if (direct || grouped) {
        const uint32_t repeats = direct ? 1 : rows / 64;
        uint32_t batch = 255 / repeats;
        if (batch > 64) batch = 64;
        batch = batch / 8 * 8;
        const uint32_t pitch = (rows + 7) / 8 * 8;
        for (uint64_t start = begin; start < end; start += batch) {
            const uint32_t active = end - start < batch ? static_cast<uint32_t>(end - start) : batch;
            if (pitch == rows) {
                DataCopy(values, src[start * rows], active * rows);
            } else {
                DataCopyExtParams p{static_cast<uint16_t>(active), rows * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(pitch - rows), 0.0f};
                DataCopyPad(values, src[start * rows], p, pad);
            }
            inputReady();
            if (direct) {
                WholeReduceSum(sums, values, rows, active, 1, 1, pitch / 8);
            } else {
                BlockReduceSum(partial, values, active * repeats, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sums, partial, repeats * 8, active, 1, 1, repeats);
            }
            outputReady();
            writeSpan(dst[start], sums, active);
            if (start + active < end) PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    for (uint64_t start = begin; start < end; start += 8) {
        const uint32_t active = end - start < 8 ? static_cast<uint32_t>(end - start) : 8;
        for (uint32_t r = 0; r < active; ++r) {
            const uint64_t base = (start + r) * rows;
            for (uint64_t first = 0; first < rows; first += span) {
                const uint32_t n = rows - first < span ? static_cast<uint32_t>(rows - first) : span;
                auto x = values[first == 0 ? 0 : span];
                if (n % 8 == 0) {
                    DataCopy(x, src[base + first], n);
                } else {
                    DataCopyExtParams p{1, n * 4, 0, 0, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                    DataCopyPad(x, src[base + first], p, pad);
                }
                inputReady();
                if (first != 0) {
                    Add(values, values, x, n);
                    PipeBarrier<PIPE_V>();
                }
                if (first + n < rows) PipeBarrier<PIPE_ALL>();
            }
            uint32_t live = rows < span ? rows : span;
            while (live > 64) {
                const uint32_t next = ((live + 127) / 128) * 64;
                Add(values, values, values[next], live - next);
                PipeBarrier<PIPE_V>();
                live = next;
            }
            WholeReduceSum(partial, values, live, 1, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            sums.SetValue(r, partial.GetValue(0));
        }
        PipeBarrier<PIPE_ALL>();
        writeSpan(dst[start], sums, active);
        if (start + active < end) PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void sum_native(GM_ADDR input,GM_ADDR output,uint32_t mode,uint32_t count,uint32_t rows,uint32_t width,uint32_t tile) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode == 3) lastRows(input, output, count, rows);
    else if (mode == 2) columns<bfloat16_t>(input, output, count, rows, width);
    else columns<float>(input, output, count, rows, width);
}

extern "C" void launch_sum(void* stream,void* input,void* output,uint32_t mode,uint32_t count,uint32_t rows,uint32_t width,uint32_t tile) {
    if (count == 0) return;
    const uint64_t jobs = mode == 3
        ? (static_cast<uint64_t>(count) + 7) / 8
        : static_cast<uint64_t>(count) * ((width - 1) / tile + 1);
    const uint32_t blocks = jobs < 48 ? static_cast<uint32_t>(jobs) : 48;
    sum_native<<<blocks,nullptr,stream>>>((uint8_t*)input,(uint8_t*)output,mode,count,rows,width,tile);
}
