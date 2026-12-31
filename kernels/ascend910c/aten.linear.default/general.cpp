#include "kernel_operator.h"

using namespace AscendC;

struct LinearIndex {
    __gm__ int64_t* meta;
    int64_t inputOffset, weightOffset, biasOffset;

    __aicore__ inline void Locate(int64_t index, int64_t cols) {
        inputOffset = 0;
        weightOffset = (index % cols) * meta[4];
        biasOffset = 0;
        for (int64_t axis = meta[0]; axis > 0; --axis) {
            int64_t entry = 10 + (axis - 1) * 3;
            int64_t coordinate = index % meta[entry];
            index /= meta[entry];
            inputOffset += coordinate * meta[entry + 1];
            biasOffset += coordinate * meta[entry + 2];
        }
    }
};

template<typename Value>
class VectorLinear {
    static constexpr int Tile = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuf, weightBuf, leftBuf, rightBuf, productBuf, scratchBuf, sumBuf;
    GlobalTensor<Value> input, weight, bias, output;

    __aicore__ inline void Read(LocalTensor<Value> local, GlobalTensor<Value> source,
                               int64_t base, int64_t stride, int count) {
        if (stride == 1) {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(Value)), 0, 0, 0};
            DataCopyPadExtParams<Value> padding{false, 0, 0, 0};
            DataCopyPad(local, source[base], copy, padding);
        } else {
            for (int offset = 0; offset < count; ++offset) {
                local.SetValue(offset, source.GetValue(base + offset * stride));
            }
        }
    }

    __aicore__ inline LocalTensor<float> Widen(LocalTensor<Value> values,
                                               LocalTensor<float> wide, int count) {
        if constexpr (sizeof(Value) == sizeof(float)) {
            return values.template ReinterpretCast<float>();
        } else {
            Cast(wide, values, RoundMode::CAST_NONE, count);
            return wide;
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR matrix, GM_ADDR offsets, GM_ADDR dst,
                               __gm__ int64_t* meta, int64_t total, int64_t cols) {
        pipe.InitBuffer(inputBuf, Tile * sizeof(Value));
        pipe.InitBuffer(weightBuf, Tile * sizeof(Value));
        pipe.InitBuffer(leftBuf, Tile * sizeof(float));
        pipe.InitBuffer(rightBuf, Tile * sizeof(float));
        pipe.InitBuffer(productBuf, Tile * sizeof(float));
        pipe.InitBuffer(scratchBuf, Tile * sizeof(float));
        pipe.InitBuffer(sumBuf, 256 * sizeof(float));
        input.SetGlobalBuffer(reinterpret_cast<__gm__ Value*>(src));
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ Value*>(matrix));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ Value*>(offsets));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Value*>(dst), total);
        auto rawInput = inputBuf.Get<Value>();
        auto rawWeight = weightBuf.Get<Value>();
        auto products = productBuf.Get<float>();
        auto scratch = scratchBuf.Get<float>();
        auto sums = sumBuf.Get<float>();
        LinearIndex position{meta, 0, 0, 0};
        const int64_t depth = meta[1];
        for (int64_t start = GetBlockIdx() * 32; start < total; start += GetBlockNum() * 32) {
            int length = total - start < 32 ? total - start : 32;
            for (int lane = 0; lane < length; ++lane) {
                position.Locate(start + lane, cols);
                float sum = 0.0f;
                for (int64_t base = 0; base < depth; base += Tile) {
                    int count = depth - base < Tile ? depth - base : Tile;
                    Read(rawInput, input, position.inputOffset + base * meta[2], meta[2], count);
                    Read(rawWeight, weight, position.weightOffset + base * meta[3], meta[3], count);
                    PipeBarrier<PIPE_ALL>();
                    auto left = Widen(rawInput, leftBuf.Get<float>(), count);
                    auto right = Widen(rawWeight, rightBuf.Get<float>(), count);
                    PipeBarrier<PIPE_V>();
                    Mul(products, left, right, count);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(sums[64], products, scratch, count);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    sum += sums.GetValue(64);
                }
                sums.SetValue(lane, sum);
                if (meta[5]) {
                    rawInput.SetValue(0, bias.GetValue(position.biasOffset));
                    PipeBarrier<PIPE_ALL>();
                    auto widened = Widen(rawInput, leftBuf.Get<float>(), 1);
                    PipeBarrier<PIPE_ALL>();
                    sums.SetValue(lane, sum + widened.GetValue(0));
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams store{1, static_cast<uint32_t>(length * sizeof(Value)), 0, 0, 0};
            if constexpr (sizeof(Value) == sizeof(float)) {
                DataCopyPad(output[start], sums, store);
            } else {
                Cast(rawInput, sums, RoundMode::CAST_RINT, length);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyPad(output[start], rawInput, store);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};

template<typename Value, typename Acc, bool Complex>
__aicore__ inline void ScalarLinear(GM_ADDR src, GM_ADDR matrix, GM_ADDR offsets, GM_ADDR dst,
                                    __gm__ int64_t* meta, int64_t total, int64_t cols) {
    auto input = reinterpret_cast<__gm__ Value*>(src);
    auto weight = reinterpret_cast<__gm__ Value*>(matrix);
    auto bias = reinterpret_cast<__gm__ Value*>(offsets);
    auto output = reinterpret_cast<__gm__ Value*>(dst);
    LinearIndex position{meta, 0, 0, 0};
    constexpr int Components = Complex ? 2 : 1;
    for (int64_t start = GetBlockIdx() * 32; start < total; start += GetBlockNum() * 32) {
        for (int64_t index = start; index < total && index < start + 32; ++index) {
            position.Locate(index, cols);
            Acc real = 0;
            Acc imag = 0;
            for (int64_t inner = 0; inner < meta[1]; ++inner) {
                int64_t leftIndex = Components * (position.inputOffset + inner * meta[2]);
                int64_t rightIndex = Components * (position.weightOffset + inner * meta[3]);
                Acc left = static_cast<Acc>(input[leftIndex]);
                Acc right = static_cast<Acc>(weight[rightIndex]);
                real += left * right;
                if constexpr (Complex) {
                    Acc leftImag = static_cast<Acc>(input[leftIndex + 1]);
                    Acc rightImag = static_cast<Acc>(weight[rightIndex + 1]);
                    if (meta[7]) leftImag = -leftImag;
                    if (meta[8]) rightImag = -rightImag;
                    real -= leftImag * rightImag;
                    imag += left * rightImag + leftImag * right;
                }
            }
            if (meta[5]) {
                real += static_cast<Acc>(bias[Components * position.biasOffset]);
                if constexpr (Complex) {
                    Acc biasImag = static_cast<Acc>(bias[2 * position.biasOffset + 1]);
                    imag += meta[9] ? -biasImag : biasImag;
                }
            }
            output[Components * index] = static_cast<Value>(real);
            if constexpr (Complex) output[2 * index + 1] = static_cast<Value>(imag);
        }
    }
}

extern "C" __global__ __aicore__ void linear_general(GM_ADDR src, GM_ADDR matrix, GM_ADDR offsets,
                                                     GM_ADDR dst, GM_ADDR metadata, int64_t total, int64_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    switch (meta[6]) {
        case 5: {
            VectorLinear<half> kernel;
            kernel.Run(src, matrix, offsets, dst, meta, total, cols);
            break;
        }
        case 6: {
            VectorLinear<float> kernel;
            kernel.Run(src, matrix, offsets, dst, meta, total, cols);
            break;
        }
        case 15: {
            VectorLinear<bfloat16_t> kernel;
            kernel.Run(src, matrix, offsets, dst, meta, total, cols);
            break;
        }
        case 0: ScalarLinear<uint8_t, uint64_t, false>(src, matrix, offsets, dst, meta, total, cols); break;
        case 1: ScalarLinear<int8_t, uint64_t, false>(src, matrix, offsets, dst, meta, total, cols); break;
        case 2: ScalarLinear<int16_t, uint64_t, false>(src, matrix, offsets, dst, meta, total, cols); break;
        case 3: ScalarLinear<int32_t, uint64_t, false>(src, matrix, offsets, dst, meta, total, cols); break;
        case 4: ScalarLinear<int64_t, uint64_t, false>(src, matrix, offsets, dst, meta, total, cols); break;
        case 8: ScalarLinear<half, float, true>(src, matrix, offsets, dst, meta, total, cols); break;
        case 9: ScalarLinear<float, float, true>(src, matrix, offsets, dst, meta, total, cols); break;
    }
}
