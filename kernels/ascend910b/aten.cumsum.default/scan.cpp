#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void read_rect(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n, uint32_t w, uint64_t stride, uint32_t pitch) {
    if (w == pitch && stride == pitch) {
        DataCopy(dst, src, n * pitch);
    } else if (stride - w <= 0x3fffffffull) {
        DataCopyExtParams p{(uint16_t)n, w * 4, (uint32_t)((stride - w) * 4), (pitch - ((w + 7) / 8) * 8) / 8, 0};
        DataCopyPad(dst, src, p, DataCopyPadExtParams<float>{false, 0, 0, 0});
    } else {
        DataCopyExtParams p{1, w * 4, 0, 0, 0};
        for (uint32_t i = 0; i < n; ++i)
            DataCopyPad(dst[i * pitch], src[i * stride], p, DataCopyPadExtParams<float>{false, 0, 0, 0});
    }
}

__aicore__ inline void write_rect(GlobalTensor<float> dst, LocalTensor<float> src, uint32_t n, uint32_t w, uint64_t stride, uint32_t pitch) {
    if (w == pitch && stride == pitch) {
        DataCopy(dst, src, n * pitch);
    } else if (stride - w <= 0x3fffffffull) {
        DataCopyExtParams p{(uint16_t)n, w * 4, (pitch - ((w + 7) / 8) * 8) / 8, (uint32_t)((stride - w) * 4), 0};
        DataCopyPad(dst, src, p);
    } else {
        DataCopyExtParams p{1, w * 4, 0, 0, 0};
        for (uint32_t i = 0; i < n; ++i) DataCopyPad(dst[i * stride], src[i * pitch], p);
    }
}

__aicore__ inline void pipelined_planes(GM_ADDR source, GM_ADDR target, uint64_t count, uint64_t height, uint64_t width, bool negative) {
    constexpr uint32_t pitch = 128;
    constexpr uint32_t capacity = 32;
    constexpr uint32_t tile = pitch * capacity;
    constexpr uint32_t stages = 3;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (stages * tile + pitch) * sizeof(float));
    auto slots = storage.Get<float>();
    auto carry = slots[stages * tile];
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*)source);
    output.SetGlobalBuffer((__gm__ float*)target);
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint64_t stripes = (width + pitch - 1) / pitch;
    const uint64_t jobs = count * stripes;
    if (block >= jobs) return;
    const uint64_t parts = (height + capacity - 1) / capacity;
    const uint64_t tiles = ((jobs - 1 - block) / blocks + 1) * parts;
    uint64_t job = block;
    uint64_t col = (job % stripes) * pitch;
    uint64_t offset = (job / stripes) * height * width + col;
    uint32_t w = width - col < pitch ? (uint32_t)(width - col) : pitch;
    uint32_t n = height < capacity ? (uint32_t)height : capacity;
    uint64_t start = 0;
    read_rect(slots, input[offset], n, w, width, pitch);
    SetFlag<HardEvent::MTE2_V>(0);
    for (uint64_t index = 0; index < tiles; ++index) {
        const uint32_t slot = index % stages;
        auto rows = slots[slot * tile];
        const bool more = start + n < height;
        uint64_t nextOffset = offset;
        uint32_t nextW = w, nextN = n;
        if (index + 1 < tiles) {
            const uint32_t next = (slot + 1) % stages;
            if (more) {
                nextOffset += n * width;
                uint64_t left = height - start - n;
                nextN = left < capacity ? (uint32_t)left : capacity;
            } else {
                job += blocks;
                col = (job % stripes) * pitch;
                nextOffset = (job / stripes) * height * width + col;
                nextW = width - col < pitch ? (uint32_t)(width - col) : pitch;
                nextN = height < capacity ? (uint32_t)height : capacity;
            }
            if (index + 1 >= stages) WaitFlag<HardEvent::MTE3_MTE2>(next);
            read_rect(slots[next * tile], input[nextOffset], nextN, nextW, width, pitch);
            SetFlag<HardEvent::MTE2_V>(next);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        if (negative) {
            // Convert only loaded lanes. The previous prefix is already logical.
            for (uint32_t i = 0; i < n; ++i)
                Muls(rows[i * pitch], rows[i * pitch], -1.0f, w);
            PipeBarrier<PIPE_V>();
        }
        if (start) {
            Add(rows, rows, carry, w);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t row = 1; row < n; ++row) {
            Add(rows[row * pitch], rows[row * pitch], rows[(row - 1) * pitch], w);
            PipeBarrier<PIPE_V>();
        }
        if (more) {
            DataCopy(carry, rows[(n - 1) * pitch], ((w + 7) / 8) * 8);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        write_rect(output[offset], rows, n, w, width, pitch);
        if (index + stages < tiles) SetFlag<HardEvent::MTE3_MTE2>(slot);
        start = more ? start + n : 0;
        offset = nextOffset;
        w = nextW;
        n = nextN;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void integer_scan(GM_ADDR source, GM_ADDR target, uint64_t height, bool negative) {
    constexpr uint32_t capacity = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, capacity * sizeof(uint32_t));
    auto rows = storage.Get<uint32_t>();
    GlobalTensor<uint32_t> input, output;
    input.SetGlobalBuffer((__gm__ uint32_t*)source);
    output.SetGlobalBuffer((__gm__ uint32_t*)target);
    uint32_t prefix = 0;
    for (uint64_t start = 0; start < height; start += capacity) {
        uint32_t n = height - start < capacity ? (uint32_t)(height - start) : capacity;
        DataCopyExtParams p{1, n * 4, 0, 0, 0};
        DataCopyPad(rows, input[start], p, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t word = rows.GetValue(i);
            prefix += negative ? (0u - word) : word;
            rows.SetValue(i, prefix);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(output[start], rows, p);
        PipeBarrier<PIPE_ALL>();
    }
}

template<bool ChannelsLast>
__aicore__ inline void transpose_scan(GM_ADDR source, GM_ADDR target, uint64_t outer, uint64_t height, uint64_t width, bool negative) {
    constexpr uint32_t side = 64, tile = side * side;
    const uint64_t groups = ChannelsLast ? (width + side - 1) / side : 1;
    const uint64_t jobs = ChannelsLast ? outer * groups : (outer + side - 1) / side;
    if (GetBlockIdx() >= jobs) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (3 * tile + side) * sizeof(float));
    auto packed = storage.Get<float>();
    auto rows = packed[tile];
    auto offsets = storage.Get<int32_t>()[2 * tile];
    auto carry = packed[3 * tile];
    for (int i = 0; i < (int)side; ++i) offsets.SetValue(i, i * (int)side * 4);
    PipeBarrier<PIPE_ALL>();
    for (int i = 1; i < (int)side; i *= 2) {
        Adds(offsets[i * side], offsets, i * 4, i * side);
        PipeBarrier<PIPE_V>();
    }
    auto indices = offsets.ReinterpretCast<uint32_t>();
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*)source);
    output.SetGlobalBuffer((__gm__ float*)target);
    for (uint64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        const uint64_t plane = ChannelsLast ? job / groups : 0;
        const uint64_t first = ChannelsLast ? (job % groups) * side : job * side;
        const uint64_t left = (ChannelsLast ? width : outer) - first;
        const uint32_t lanes = left < side ? (uint32_t)left : side;
        for (uint64_t start = 0; start < height; start += side) {
            const uint32_t n = height - start < side ? (uint32_t)(height - start) : side;
            if (lanes < side || n < side) {
                Duplicate(rows, 0.0f, tile);
                if constexpr (!ChannelsLast) Duplicate(packed, 0.0f, tile);
                PipeBarrier<PIPE_ALL>();
            }
            if constexpr (ChannelsLast) {
                read_rect(rows, input[(plane * height + start) * width + first], n, lanes, width, side);
                PipeBarrier<PIPE_ALL>();
            } else {
                read_rect(packed, input[first * height + start], lanes, n, height, side);
                PipeBarrier<PIPE_ALL>();
                Gather(rows, packed, indices, 0u, tile);
                PipeBarrier<PIPE_V>();
            }
            if (negative) {
                // Convert only loaded lanes. The previous prefix is already logical.
                for (uint32_t i = 0; i < n; ++i)
                    Muls(rows[i * side], rows[i * side], -1.0f, lanes);
                PipeBarrier<PIPE_V>();
            }
            if (start) {
                Add(rows, carry, rows, lanes);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t i = 1; i < n; ++i) {
                Add(rows[i * side], rows[(i - 1) * side], rows[i * side], lanes);
                PipeBarrier<PIPE_V>();
            }
            if (start + n < height) {
                DataCopy(carry, rows[(n - 1) * side], side);
                PipeBarrier<PIPE_V>();
            }
            Gather(packed, rows, indices, 0u, tile);
            PipeBarrier<PIPE_ALL>();
            const uint64_t stride = ChannelsLast ? outer * height : height;
            write_rect(output[first * stride + plane * height + start], packed, lanes, n, stride, side);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

__aicore__ inline uint64_t decode_extent(uint32_t &a, uint32_t &b, uint32_t &c) {
    uint64_t value = 0;
    uint32_t shift = 0, digit;
    do {
        a = (a >> 8) | (b << 24);
        b = (b >> 8) | (c << 24);
        c >>= 8;
        digit = a & 255;
        value |= (uint64_t)(digit & 127) << shift;
        shift += 7;
    } while (digit & 128);
    return value;
}

extern "C" __global__ __aicore__ void scan_device(GM_ADDR source, GM_ADDR target, uint32_t route, uint32_t count, uint32_t slab) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t mode = route & 3u;
    const bool negative = (route & 4u) != 0;
    const uint64_t outer = decode_extent(route, count, slab);
    const uint64_t height = decode_extent(route, count, slab);
    const uint64_t width = decode_extent(route, count, slab);
    if (mode == 0) pipelined_planes(source, target, outer, height, width, negative);
    else if (mode == 1) transpose_scan<false>(source, target, outer, height, width, negative);
    else if (mode == 2) transpose_scan<true>(source, target, outer, height, width, negative);
    else integer_scan(source, target, height, negative);
}

extern "C" void scan_launch(void* stream, uint8_t* source, uint8_t* target, uint32_t route, uint32_t count, uint32_t slab) {
    uint32_t blocks = (route & 3u) == 3 ? 1 : 40;
    scan_device<<<blocks,nullptr,stream>>>(source,target,route,count,slab);
}
