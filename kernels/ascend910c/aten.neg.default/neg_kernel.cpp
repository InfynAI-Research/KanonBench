#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t MICRO_BYTES = 8192;
constexpr uint32_t TILE_BYTES = 16384;
constexpr uint32_t TILE_LANES = TILE_BYTES / 2;

template <bool Wide>
__aicore__ inline void FlipSign(LocalTensor<uint16_t> input, LocalTensor<uint16_t> output,
                                LocalTensor<uint16_t> scratch, LocalTensor<uint16_t> mask,
                                int32_t lanes) {
    if constexpr (Wide) {
        Duplicate(mask.ReinterpretCast<uint32_t>(), uint32_t(0x7fffffff), lanes / 2);
    } else {
        Duplicate(mask, uint16_t(0x7fff), lanes);
    }
    Not(scratch, input, lanes);
    PipeBarrier<PIPE_V>();
    And(output, input, mask, lanes);
    PipeBarrier<PIPE_V>();
    Not(mask, mask, lanes);
    PipeBarrier<PIPE_V>();
    And(scratch, scratch, mask, lanes);
    PipeBarrier<PIPE_V>();
    Or(output, output, scratch, lanes);
}

template <bool Wide>
__aicore__ inline void MicroNeg(GM_ADDR source, GM_ADDR destination, uint32_t rows,
                                uint32_t width, uint32_t pitch) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 4 * MICRO_BYTES);
    auto input = storage.Get<uint16_t>();
    auto output = input[MICRO_BYTES / 2];
    auto scratch = input[MICRO_BYTES];
    auto mask = input[3 * MICRO_BYTES / 2];
    GlobalTensor<uint16_t> src, dst;
    uint32_t lanes = rows * width;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source), (rows - 1) * pitch + width);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination), lanes);
    DataCopyExtParams exact(1, lanes * 2, 0, 0, 0);
    if constexpr (Wide) {
        if (lanes % 16 == 0 && (reinterpret_cast<uint64_t>(source) & 31) == 0) {
            DataCopy(input, src, lanes);
        } else {
            DataCopyPad(input, src, exact, DataCopyPadExtParams<uint16_t>());
        }
    } else {
        DataCopyParams gather(rows, width / 16, (pitch - width) / 16, 0);
        DataCopy(input, src, gather);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FlipSign<Wide>(input, output, scratch, mask, lanes);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (lanes % 16 == 0) {
        DataCopy(dst, output, lanes);
    } else {
        DataCopyPad(dst, output, exact);
    }
}

template <>
__aicore__ inline void MicroNeg<false>(GM_ADDR source, GM_ADDR destination, uint32_t rows,
                                       uint32_t width, uint32_t pitch) {
    constexpr uint32_t capacity = MICRO_BYTES / sizeof(uint16_t);
    static_assert(MICRO_BYTES % 32 == 0 && 4 * MICRO_BYTES <= 157286);
    LocalTensor<uint16_t> input(TPosition::VECCALC, 0, capacity);
    LocalTensor<uint16_t> output(TPosition::VECCALC, MICRO_BYTES, capacity);
    LocalTensor<uint16_t> scratch(TPosition::VECCALC, 2 * MICRO_BYTES, capacity);
    LocalTensor<uint16_t> mask(TPosition::VECCALC, 3 * MICRO_BYTES, capacity);
    GlobalTensor<uint16_t> src, dst;
    uint32_t lanes = rows * width;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source), (rows - 1) * pitch + width);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination), lanes);
    DataCopyParams gather(rows, width / 16, (pitch - width) / 16, 0);
    DataCopy(input, src, gather);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    FlipSign<false>(input, output, scratch, mask, lanes);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, output, lanes);
}

extern "C" __global__ __aicore__ void neg_bf16_micro(GM_ADDR source, GM_ADDR destination,
                                                     uint32_t rows, uint32_t width, uint32_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MicroNeg<false>(source, destination, rows, width, pitch);
}

extern "C" __global__ __aicore__ void neg_fp32_micro(GM_ADDR source, GM_ADDR destination, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MicroNeg<true>(source, destination, 1, count * 2, count * 2);
}

extern "C" __global__ __aicore__ void neg_bf16_stream(GM_ADDR source, GM_ADDR destination,
                                                      int64_t rows, int64_t width, int64_t pitch,
                                                      int64_t run, int64_t outerStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(inputs, 2, TILE_BYTES);
    pipe.InitBuffer(outputs, 2, TILE_BYTES);
    pipe.InitBuffer(work, 2 * TILE_BYTES);
    auto scratch = work.Get<uint16_t>();
    auto mask = scratch[TILE_LANES];
    GlobalTensor<uint16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination));
    int64_t cores = GetBlockNum();
    int64_t core = GetBlockIdx();
    int64_t row = rows / cores * core + (core < rows % cores ? core : rows % cores);
    int64_t end = row + rows / cores + (core < rows % cores);
    int64_t capacity = TILE_LANES / width;
    if (capacity == 0 || (pitch - width) / 16 > 65535) capacity = 1;
    while (row < end) {
        int64_t within = row % run;
        int64_t batch = run - within;
        if (batch > end - row) batch = end - row;
        if (batch > capacity) batch = capacity;
        int64_t offset = row / run * outerStride + within * pitch;
        for (int64_t column = 0; column < width; column += TILE_LANES) {
            uint32_t chunk = width - column > TILE_LANES ? TILE_LANES : width - column;
            uint32_t lanes = batch * chunk;
            uint16_t gap = batch == 1 ? 0 : (pitch - width) / 16;
            auto loaded = inputs.AllocTensor<uint16_t>();
            DataCopy(loaded, src[offset + column], DataCopyParams(batch, chunk / 16, gap, 0));
            inputs.EnQue(loaded);
            auto input = inputs.DeQue<uint16_t>();
            auto output = outputs.AllocTensor<uint16_t>();
            FlipSign<false>(input, output, scratch, mask, lanes);
            PipeBarrier<PIPE_V>();
            inputs.FreeTensor(input);
            outputs.EnQue(output);
            auto result = outputs.DeQue<uint16_t>();
            DataCopy(dst[row * width + column], result, lanes);
            outputs.FreeTensor(result);
        }
        row += batch;
    }
}

template <typename Word>
__aicore__ inline void ScalarNeg(GM_ADDR source, GM_ADDR destination, int64_t srcIndex,
                                 int64_t dstIndex, uint32_t flags) {
    auto src = reinterpret_cast<__gm__ Word*>(source);
    auto dst = reinterpret_cast<__gm__ Word*>(destination);
    uint32_t parts = (flags & 2) ? 2 : 1;
    for (uint32_t part = 0; part < parts; ++part) {
        Word value = src[srcIndex * parts + part];
        bool negate = ((flags & 4) == 0) != (part == 1 && (flags & 8) != 0);
        if (negate) {
            if (flags & 1) {
                value ^= Word(Word(1) << (sizeof(Word) * 8 - 1));
            } else {
                value = Word(Word(0) - value);
            }
        }
        dst[dstIndex * parts + part] = value;
    }
}

extern "C" __global__ __aicore__ void neg_generic(GM_ADDR source, GM_ADDR destination, GM_ADDR metadata,
                                                 int64_t count, uint32_t rank, uint32_t bytes, uint32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    int64_t cores = GetBlockNum();
    int64_t core = GetBlockIdx();
    int64_t span = (count - 1) / cores + 1;
    int64_t begin = core * span;
    int64_t end = begin + span < count ? begin + span : count;
    for (int64_t index = begin; index < end; ++index) {
        int64_t remaining = index;
        int64_t srcIndex = 0;
        int64_t dstIndex = 0;
        for (uint32_t axis = 0; axis < rank; ++axis) {
            int64_t size = meta[3 * axis];
            int64_t coord = remaining % size;
            remaining /= size;
            srcIndex += coord * meta[3 * axis + 1];
            dstIndex += coord * meta[3 * axis + 2];
        }
        if (rank == 0) srcIndex = dstIndex = index;
        switch (bytes) {
            case 1: ScalarNeg<uint8_t>(source, destination, srcIndex, dstIndex, flags); break;
            case 2: ScalarNeg<uint16_t>(source, destination, srcIndex, dstIndex, flags); break;
            case 4: ScalarNeg<uint32_t>(source, destination, srcIndex, dstIndex, flags); break;
            case 8: ScalarNeg<uint64_t>(source, destination, srcIndex, dstIndex, flags); break;
        }
    }
}
