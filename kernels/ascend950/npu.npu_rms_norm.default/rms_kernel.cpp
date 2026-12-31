#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t lanes = 64;
constexpr uint32_t maxTile = 8192;

template <HardEvent event>
__aicore__ inline void SyncPipe() {
    auto id = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

__aicore__ inline float SquareSum(LocalTensor<float> input, LocalTensor<float> square,
                                  LocalTensor<float> partial, uint32_t width) {
    uint32_t vectors = (width + lanes - 1) / lanes;
    if (width % lanes != 0) {
        Duplicate(square[(vectors - 1) * lanes], 0.0f, lanes);
        PipeBarrier<PIPE_V>();
    }
    Mul(square, input, input, width);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(partial, square, lanes, vectors, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    if (vectors > lanes) {
        WholeReduceSum(square, partial, lanes, 1, 1, 1, 8);
        WholeReduceSum(square[8], partial[lanes], vectors - lanes, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Add(partial, square, square[8], 1);
    } else if (vectors > 1) {
        WholeReduceSum(square, partial, vectors, 1, 1, 1, 8);
        SyncPipe<HardEvent::V_S>();
        return square.GetValue(0);
    }
    SyncPipe<HardEvent::V_S>();
    return partial.GetValue(0);
}

__aicore__ inline float InverseRms(LocalTensor<float> scratch, float sum,
                                   int64_t width, float epsilon) {
    float mean = sum / static_cast<float>(width) + epsilon;
    SyncPipe<HardEvent::S_V>();
    Duplicate(scratch, mean, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(scratch, scratch, 8);
    SyncPipe<HardEvent::V_S>();
    return 1.0f / scratch.GetValue(0);
}

__aicore__ inline float NormalizeRow(LocalTensor<float> input, LocalTensor<float> gamma,
                                     LocalTensor<float> output, LocalTensor<float> square,
                                     LocalTensor<float> partial, uint32_t width, float epsilon) {
    float sum = SquareSum(input, square, partial, width);
    float inverse = InverseRms(square, sum, width, epsilon);
    SyncPipe<HardEvent::S_V>();
    Muls(output, input, inverse, width);
    PipeBarrier<PIPE_V>();
    Mul(output, output, gamma, width);
    return inverse;
}

__aicore__ inline void StoreScales(GlobalTensor<float> dest, LocalTensor<float> scales,
                                   uint32_t count) {
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyExtParams params{1, count * 4, 0, 0, 0};
    DataCopyPad(dest, scales, params);
}

template <int depth>
class DenseRms {
    TPipe pipe;
    TQue<QuePosition::VECIN, depth> inputs;
    TQue<QuePosition::VECIN, 1> weights;
    TQue<QuePosition::VECOUT, depth> outputs;
    TBuf<QuePosition::VECCALC> scratch, sums;
    TBuf<QuePosition::VECOUT> scales;
    GlobalTensor<float> source, gamma, dest, inverse;
    uint32_t width, tileRows;

    __aicore__ inline void Load(int64_t row, uint32_t count) {
        auto input = inputs.template AllocTensor<float>();
        DataCopy(input, source[row * width], count * width);
        inputs.EnQue(input);
    }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR rstd,
                               int64_t rows, uint32_t columns, float epsilon) {
        width = columns;
        int64_t core = GetBlockIdx();
        int64_t cores = GetBlockNum();
        int64_t first = core;
        int64_t last = core + 1;
        tileRows = 1;
        if constexpr (depth == 2) {
            first = rows / cores * core + (core < rows % cores ? core : rows % cores);
            last = first + rows / cores + (core < rows % cores);
            tileRows = maxTile / width;
            if (tileRows > 64) tileRows = 64;
            if (tileRows > last - first) tileRows = last - first;
        }
        source.SetGlobalBuffer((__gm__ float*)x);
        gamma.SetGlobalBuffer((__gm__ float*)weight);
        dest.SetGlobalBuffer((__gm__ float*)y);
        inverse.SetGlobalBuffer((__gm__ float*)rstd);
        uint32_t tileBytes = tileRows * width * sizeof(float);
        pipe.InitBuffer(inputs, depth, tileBytes);
        pipe.InitBuffer(weights, 1, width * sizeof(float));
        pipe.InitBuffer(outputs, depth, tileBytes);
        pipe.InitBuffer(scratch, ((width + 63) / 64) * 256);
        pipe.InitBuffer(sums, ((width + 511) / 512) * 32);
        pipe.InitBuffer(scales, ((tileRows + 7) / 8) * 32);
        auto gammaLocal = weights.AllocTensor<float>();
        DataCopy(gammaLocal, gamma, width);
        weights.EnQue(gammaLocal);
        Load(first, tileRows);
        gammaLocal = weights.DeQue<float>();
        auto square = scratch.Get<float>();
        auto partial = sums.Get<float>();
        auto scale = scales.Get<float>();
        for (int64_t row = first; row < last; row += tileRows) {
            uint32_t count = last - row < tileRows ? last - row : tileRows;
            int64_t next = row + count;
            if constexpr (depth == 2) {
                if (next < last) Load(next, last - next < tileRows ? last - next : tileRows);
            }
            auto input = inputs.template DeQue<float>();
            auto output = outputs.template AllocTensor<float>();
            for (uint32_t index = 0; index < count; ++index) {
                uint32_t offset = index * width;
                float value = NormalizeRow(input[offset], gammaLocal, output[offset],
                                           square, partial, width, epsilon);
                if constexpr (depth == 2) {
                    if (index == 0 && row != first) SyncPipe<HardEvent::MTE3_S>();
                }
                scale.SetValue(index, value);
            }
            outputs.EnQue(output);
            inputs.FreeTensor(input);
            output = outputs.template DeQue<float>();
            DataCopy(dest[row * width], output, count * width);
            outputs.FreeTensor(output);
            StoreScales(inverse[row], scale, count);
        }
        weights.FreeTensor(gammaLocal);
    }
};
}

extern "C" __global__ __aicore__ void rms_packed(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                GM_ADDR rstd, int64_t rows, uint32_t width,
                                                float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t group = 8;
    constexpr uint32_t capacity = group * 4 * lanes;
    uint32_t first = GetBlockIdx() * group;
    uint32_t count = rows - first < group ? static_cast<uint32_t>(rows - first) : group;
    uint32_t elements = count * width;
    uint32_t vectors = width / lanes;
    uint8_t pitch = static_cast<uint8_t>(width / 8);
    TPipe pipe;
    TBuf<QuePosition::VECIN> inputs, weights;
    TBuf<QuePosition::VECCALC> scratch, sums, expanded;
    TBuf<QuePosition::VECOUT> outputs, scales;
    pipe.InitBuffer(inputs, capacity * sizeof(float));
    pipe.InitBuffer(weights, 4 * lanes * sizeof(float));
    pipe.InitBuffer(scratch, capacity * sizeof(float));
    pipe.InitBuffer(sums, 4 * group * sizeof(float));
    pipe.InitBuffer(expanded, group * 8 * sizeof(float));
    pipe.InitBuffer(outputs, capacity * sizeof(float));
    pipe.InitBuffer(scales, group * sizeof(float));
    GlobalTensor<float> source, weight, dest, inverse;
    source.SetGlobalBuffer((__gm__ float*)x + first * width);
    weight.SetGlobalBuffer((__gm__ float*)gamma);
    dest.SetGlobalBuffer((__gm__ float*)y + first * width);
    inverse.SetGlobalBuffer((__gm__ float*)rstd + first);
    auto input = inputs.Get<float>();
    auto localGamma = weights.Get<float>();
    auto square = scratch.Get<float>();
    auto partial = sums.Get<float>();
    auto scale = scales.Get<float>();
    auto broadcast = expanded.Get<float>();
    auto output = outputs.Get<float>();
    DataCopy(input, source, elements);
    DataCopy(localGamma, weight, width);
    SyncPipe<HardEvent::MTE2_V>();
    Mul(square, input, input, elements);
    PipeBarrier<PIPE_V>();
    for (uint32_t stripe = 0; stripe < vectors; ++stripe) {
        WholeReduceSum(partial[stripe * group], square[stripe * lanes], lanes,
                       count, 1, 1, pitch);
    }
    PipeBarrier<PIPE_V>();
    if (vectors >= 2) {
        Add(partial, partial, partial[group], count);
        if (vectors == 4)
            Add(partial[2 * group], partial[2 * group], partial[3 * group], count);
        PipeBarrier<PIPE_V>();
    }
    if (vectors >= 3) {
        Add(partial, partial, partial[2 * group], count);
        PipeBarrier<PIPE_V>();
    }
    Muls(partial, partial, 1.0f / static_cast<float>(width), count);
    Duplicate(square, 1.0f, group);
    Duplicate(scale, 0.0f, group);
    PipeBarrier<PIPE_V>();
    Adds(partial, partial, epsilon, count);
    PipeBarrier<PIPE_V>();
    Sqrt(partial, partial, count);
    PipeBarrier<PIPE_V>();
    Div(scale, square, partial, count);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast, scale, 1, {1, 8});
    PipeBarrier<PIPE_V>();
    BinaryRepeatParams scaleParams{1, 1, 0, pitch, pitch, 1};
    BinaryRepeatParams gammaParams{1, 1, 1, pitch, pitch, 0};
    for (uint32_t stripe = 0; stripe < vectors; ++stripe) {
        uint32_t offset = stripe * lanes;
        Mul(output[offset], input[offset], broadcast, lanes, count, scaleParams);
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t stripe = 0; stripe < vectors; ++stripe) {
        uint32_t offset = stripe * lanes;
        Mul(output[offset], output[offset], localGamma[offset], lanes, count, gammaParams);
    }
    SyncPipe<HardEvent::V_MTE3>();
    DataCopy(dest, output, elements);
    if (count == group) {
        DataCopy(inverse, scale, group);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(inverse, scale, params);
    }
}

extern "C" __global__ __aicore__ void rms_resident(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                  GM_ADDR rstd, int64_t rows, uint32_t width,
                                                  float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    {
        int64_t row = static_cast<int64_t>(GetBlockIdx());
        int64_t base = row * width;
        TPipe pipe;
        TBuf<QuePosition::VECIN> inputs, weights;
        TBuf<QuePosition::VECCALC> scratch, sums;
        TBuf<QuePosition::VECOUT> outputs, scales;
        pipe.InitBuffer(inputs, maxTile * sizeof(float));
        pipe.InitBuffer(weights, maxTile * sizeof(float));
        pipe.InitBuffer(outputs, maxTile * sizeof(float));
        pipe.InitBuffer(scratch, maxTile * sizeof(float));
        pipe.InitBuffer(sums, maxTile / lanes * sizeof(float));
        pipe.InitBuffer(scales, 8 * sizeof(float));
        GlobalTensor<float> source, weight, dest, inverse;
        source.SetGlobalBuffer((__gm__ float*)x + base);
        weight.SetGlobalBuffer((__gm__ float*)gamma);
        dest.SetGlobalBuffer((__gm__ float*)y + base);
        inverse.SetGlobalBuffer((__gm__ float*)rstd + row);
        auto input = inputs.Get<float>();
        auto localGamma = weights.Get<float>();
        auto output = outputs.Get<float>();
        auto square = scratch.Get<float>();
        auto partial = sums.Get<float>();
        auto scale = scales.Get<float>();
        auto inputReady = pipe.FetchEventID(HardEvent::MTE2_V);
        DataCopy(input, source, width);
        SetFlag<HardEvent::MTE2_V>(inputReady);
        DataCopy(localGamma, weight, width);
        WaitFlag<HardEvent::MTE2_V>(inputReady);
        float sum = SquareSum(input, square, partial, width);
        float value = InverseRms(square, sum, width, epsilon);
        SyncPipe<HardEvent::S_V>();
        Muls(output, input, value, width);
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::MTE2_V>();
        Mul(output, output, localGamma, width);
        scale.SetValue(0, value);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopy(dest, output, width);
        StoreScales(inverse, scale, 1);
    }
}

extern "C" __global__ __aicore__ void rms_streaming(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                   GM_ADDR rstd, int64_t rows, uint32_t width,
                                                   float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DenseRms<2> kernel;
    kernel.Run(x, gamma, y, rstd, rows, width, epsilon);
}

namespace {
class GeneralRms {
    TPipe pipe;
    TBuf<QuePosition::VECIN> raw;
    TBuf<QuePosition::VECCALC> values, weights, scratch, sums;
    TBuf<QuePosition::VECOUT> result, scales;
    GlobalTensor<int64_t> layout;
    bool xDense, gammaDense;
    int64_t rank, prefix;

    __aicore__ inline int64_t Offset(int64_t linear, bool weight) {
        int64_t offset = 0;
        for (int64_t axis = rank; axis > (weight ? prefix : 0); --axis) {
            int64_t base = 4 + 3 * (axis - 1);
            int64_t size = layout.GetValue(base);
            offset += (linear % size) * layout.GetValue(base + (weight ? 2 : 1));
            linear /= size;
        }
        return offset;
    }

    template <typename Element>
    __aicore__ inline void Read(GM_ADDR address, LocalTensor<float> dest, int64_t start,
                                uint32_t count, bool weight) {
        GlobalTensor<Element> source;
        source.SetGlobalBuffer((__gm__ Element*)address);
        auto local = raw.Get<Element>();
        if (weight ? gammaDense : xDense) {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
            DataCopyPadExtParams<Element> padding{};
            DataCopyPad(local, source[start], params, padding);
            SyncPipe<HardEvent::MTE2_V>();
        } else {
            for (uint32_t index = 0; index < count; ++index)
                local.SetValue(index, source.GetValue(Offset(start + index, weight)));
            SyncPipe<HardEvent::S_V>();
        }
        if constexpr (sizeof(Element) == sizeof(float)) {
            Muls(dest, local, 1.0f, count);
        } else {
            Cast(dest, local, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::V_MTE2>();
        SyncPipe<HardEvent::V_S>();
    }

    __aicore__ inline void Load(GM_ADDR address, LocalTensor<float> dest, int64_t start,
                                uint32_t count, int32_t type, bool weight) {
        if (type == 0) Read<float>(address, dest, start, count, weight);
        else if (type == 1) Read<half>(address, dest, start, count, weight);
        else Read<bfloat16_t>(address, dest, start, count, weight);
    }

    template <typename Element>
    __aicore__ inline void Write(GM_ADDR address, LocalTensor<float> input,
                                 int64_t start, uint32_t count) {
        GlobalTensor<Element> dest;
        dest.SetGlobalBuffer((__gm__ Element*)address);
        auto local = result.Get<Element>();
        if constexpr (sizeof(Element) == sizeof(float)) {
            Muls(local, input, 1.0f, count);
        } else {
            Cast(local, input, RoundMode::CAST_RINT, count);
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
        DataCopyPad(dest[start], local, params);
        SyncPipe<HardEvent::MTE3_V>();
    }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd,
                               GM_ADDR meta, int64_t rows, int64_t width,
                               int32_t xType, int32_t gammaType, float epsilon) {
        xDense = gammaDense = true;
        if (meta != nullptr) {
            layout.SetGlobalBuffer((__gm__ int64_t*)meta);
            rank = layout.GetValue(0);
            prefix = layout.GetValue(1);
            xDense = layout.GetValue(2) != 0;
            gammaDense = layout.GetValue(3) != 0;
        }
        uint32_t tile = width > maxTile ? maxTile : static_cast<uint32_t>(width);
        if (tile == 0) tile = lanes;
        uint32_t bytes = ((tile + 63) / 64) * 256;
        pipe.InitBuffer(raw, bytes);
        pipe.InitBuffer(values, bytes);
        pipe.InitBuffer(weights, bytes);
        pipe.InitBuffer(scratch, bytes);
        pipe.InitBuffer(sums, ((tile + 511) / 512) * 32);
        pipe.InitBuffer(result, bytes);
        pipe.InitBuffer(scales, 32);
        auto input = values.Get<float>();
        auto weight = weights.Get<float>();
        auto square = scratch.Get<float>();
        auto partial = sums.Get<float>();
        auto scale = scales.Get<float>();
        GlobalTensor<float> inverse;
        inverse.SetGlobalBuffer((__gm__ float*)rstd);
        for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
            int64_t base = row * width;
            float sum = 0.0f;
            for (int64_t column = 0; column < width; column += tile) {
                uint32_t count = width - column < tile ? width - column : tile;
                Load(x, input, base + column, count, xType, false);
                sum += SquareSum(input, square, partial, count);
                SyncPipe<HardEvent::S_V>();
            }
            float factor = width == 0 ? 0.0f : InverseRms(square, sum, width, epsilon);
            SyncPipe<HardEvent::S_V>();
            scale.SetValue(0, factor);
            StoreScales(inverse[row], scale, 1);
            SyncPipe<HardEvent::MTE3_S>();
            for (int64_t column = 0; column < width; column += tile) {
                uint32_t count = width - column < tile ? width - column : tile;
                if (width > tile) Load(x, input, base + column, count, xType, false);
                Load(gamma, weight, column, count, gammaType, true);
                Muls(input, input, factor, count);
                PipeBarrier<PIPE_V>();
                Mul(input, input, weight, count);
                PipeBarrier<PIPE_V>();
                if (xType == 0) Write<float>(y, input, base + column, count);
                else if (xType == 1) Write<half>(y, input, base + column, count);
                else Write<bfloat16_t>(y, input, base + column, count);
            }
        }
    }
};
}

extern "C" __global__ __aicore__ void rms_general(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                 GM_ADDR rstd, GM_ADDR meta, int64_t rows,
                                                 int64_t width, int32_t xType, int32_t gammaType,
                                                 float epsilon) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GeneralRms kernel;
    kernel.Run(x, gamma, y, rstd, meta, rows, width, xType, gammaType, epsilon);
}
