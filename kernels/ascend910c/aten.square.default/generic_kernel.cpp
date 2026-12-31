#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t CHUNK = 2048;

struct SquareLayout {
    int64_t run, inputStep, outputStep;
    uint32_t rank;
    __gm__ int64_t *meta;

    __aicore__ inline void Offsets(int64_t logical, int64_t &source, int64_t &target) const {
        int64_t outer = logical / run;
        const int64_t inner = logical % run;
        source = inner * inputStep;
        target = inner * outputStep;
        for (uint32_t axis = 0; axis < rank; ++axis) {
            const int64_t size = meta[3 * axis];
            const int64_t coordinate = outer % size;
            outer /= size;
            source += coordinate * meta[3 * axis + 1];
            target += coordinate * meta[3 * axis + 2];
        }
    }
};

template<class Storage, class Arithmetic, class Result = Storage>
__aicore__ inline void ScalarSquare(GM_ADDR input, GM_ADDR output, const SquareLayout &layout,
                                    int64_t first, int64_t end) {
    auto source = reinterpret_cast<__gm__ Storage *>(input);
    auto target = reinterpret_cast<__gm__ Result *>(output);
    while (first < end) {
        int64_t readOffset, writeOffset;
        layout.Offsets(first, readOffset, writeOffset);
        const int64_t remaining = layout.run - first % layout.run;
        const int64_t count = remaining < end - first ? remaining : end - first;
        for (int64_t index = 0; index < count; ++index) {
            const Arithmetic value = source[readOffset];
            target[writeOffset] = static_cast<Result>(value * value);
            readOffset += layout.inputStep;
            writeOffset += layout.outputStep;
        }
        first += count;
    }
}

template<class Storage, class Arithmetic>
__aicore__ inline void ComplexSquare(GM_ADDR input, GM_ADDR output, const SquareLayout &layout,
                                     int64_t first, int64_t end, uint32_t conjugate) {
    auto source = reinterpret_cast<__gm__ Storage *>(input);
    auto target = reinterpret_cast<__gm__ Storage *>(output);
    for (int64_t logical = first; logical < end; ++logical) {
        int64_t readOffset, writeOffset;
        layout.Offsets(logical, readOffset, writeOffset);
        const Arithmetic real = source[2 * readOffset];
        Arithmetic imag = source[2 * readOffset + 1];
        if (conjugate) imag = -imag;
        const Arithmetic product = real * imag;
        target[2 * writeOffset] = static_cast<Storage>(real * real - imag * imag);
        target[2 * writeOffset + 1] = static_cast<Storage>(product + product);
    }
}

template<class Storage>
__aicore__ inline void VectorSquare(GM_ADDR input, GM_ADDR output, const SquareLayout &layout,
                                    int64_t first, int64_t end) {
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuffer;
    TBuf<TPosition::VECOUT> outputBuffer;
    TBuf<TPosition::VECCALC> scratchBuffer;
    pipe.InitBuffer(inputBuffer, CHUNK * sizeof(Storage));
    pipe.InitBuffer(outputBuffer, CHUNK * sizeof(Storage));
    pipe.InitBuffer(scratchBuffer, CHUNK * sizeof(float));
    auto loaded = inputBuffer.Get<Storage>();
    auto result = outputBuffer.Get<Storage>();
    auto scratch = scratchBuffer.Get<float>();
    GlobalTensor<Storage> source, target;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ Storage *>(input));
    target.SetGlobalBuffer(reinterpret_cast<__gm__ Storage *>(output));
    while (first < end) {
        int64_t readOffset, writeOffset;
        layout.Offsets(first, readOffset, writeOffset);
        const int64_t remaining = layout.run - first % layout.run;
        const int64_t available = remaining < end - first ? remaining : end - first;
        const uint32_t count = available < CHUNK ? available : CHUNK;
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Storage)), 0, 0, 0};
        if (layout.inputStep == 1) {
            DataCopyPadExtParams<Storage> padding{false, 0, 0, 0};
            DataCopyPad(loaded, source[readOffset], params, padding);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            for (uint32_t index = 0; index < count; ++index)
                loaded.SetValue(index, source.GetValue(readOffset + index * layout.inputStep));
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        if constexpr (sizeof(Storage) == sizeof(float)) {
            Mul(result, loaded, loaded, count);
        } else {
            Cast(scratch, loaded, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Mul(scratch, scratch, scratch, count);
            PipeBarrier<PIPE_V>();
            Cast(result, scratch, RoundMode::CAST_RINT, count);
        }
        if (layout.outputStep == 1) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(target[writeOffset], result, params);
        } else {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t index = 0; index < count; ++index)
                target.SetValue(writeOffset + index * layout.outputStep, result.GetValue(index));
        }
        PipeBarrier<PIPE_ALL>();
        first += count;
    }
}

extern "C" __global__ __aicore__ void square_generic(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
    int64_t numel, int64_t run, int64_t inputStep, int64_t outputStep, uint32_t rank,
    uint32_t kind, uint32_t conjugate, uint32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const SquareLayout layout{run, inputStep, outputStep, rank, reinterpret_cast<__gm__ int64_t *>(metadata)};
    const int64_t core = GetBlockIdx();
    const int64_t chunks = (numel - 1) / CHUNK + 1;
    const int64_t quotient = chunks / blocks;
    const int64_t remainder = chunks % blocks;
    const int64_t first = (core * quotient + (core < remainder ? core : remainder)) * CHUNK;
    const int64_t limit = first + (quotient + (core < remainder)) * CHUNK;
    const int64_t end = limit < numel ? limit : numel;
    switch (kind) {
        case 0: VectorSquare<bfloat16_t>(input, output, layout, first, end); break;
        case 1: VectorSquare<half>(input, output, layout, first, end); break;
        case 2: VectorSquare<float>(input, output, layout, first, end); break;
        case 4: ScalarSquare<uint8_t, uint32_t>(input, output, layout, first, end); break;
        case 5: ScalarSquare<uint16_t, uint32_t>(input, output, layout, first, end); break;
        case 6: ScalarSquare<uint32_t, uint32_t>(input, output, layout, first, end); break;
        case 7: ScalarSquare<uint64_t, uint64_t>(input, output, layout, first, end); break;
        case 8: ScalarSquare<uint8_t, uint32_t, int64_t>(input, output, layout, first, end); break;
        case 9: ComplexSquare<float, float>(input, output, layout, first, end, conjugate); break;
        case 11: ComplexSquare<half, float>(input, output, layout, first, end, conjugate); break;
    }
}
