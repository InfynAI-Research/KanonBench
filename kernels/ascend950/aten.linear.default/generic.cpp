#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t Chunk = 1024;
constexpr int32_t Group = 32;

struct LinearLayout {
    __gm__ int64_t* metadata;
    int64_t elements, columns, width, rank;

    __aicore__ inline void Offsets(int64_t index, int64_t& inputOffset, int64_t& weightOffset,
                                   int64_t& biasOffset) const {
        inputOffset = 0;
        weightOffset = (index % columns) * metadata[2];
        biasOffset = 0;
        for (int64_t axis = rank; axis > 0; --axis) {
            int64_t base = axis * 3;
            int64_t coordinate = index % metadata[base];
            index /= metadata[base];
            inputOffset += coordinate * metadata[base + 1];
            biasOffset += coordinate * metadata[base + 2];
        }
    }
};


template <typename Element, typename Accumulator>
__aicore__ inline void ScalarLinear(GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR biasPtr,
                                   GM_ADDR outputPtr, const LinearLayout& layout) {
    auto input = reinterpret_cast<__gm__ Element*>(inputPtr);
    auto weight = reinterpret_cast<__gm__ Element*>(weightPtr);
    auto bias = reinterpret_cast<__gm__ Element*>(biasPtr);
    auto output = reinterpret_cast<__gm__ Element*>(outputPtr);
    for (int64_t first = GetBlockIdx() * Group; first < layout.elements; first += GetBlockNum() * Group) {
        for (int32_t lane = 0; lane < Group && first + lane < layout.elements; ++lane) {
            int64_t inputOffset, weightOffset, biasOffset;
            layout.Offsets(first + lane, inputOffset, weightOffset, biasOffset);
            Accumulator sum = 0;
            for (int64_t inner = 0; inner < layout.width; ++inner) {
                sum += static_cast<Accumulator>(input[inputOffset + inner * layout.metadata[0]]) *
                       static_cast<Accumulator>(weight[weightOffset + inner * layout.metadata[1]]);
            }
            if (biasPtr != nullptr) sum += static_cast<Accumulator>(bias[biasOffset]);
            output[first + lane] = static_cast<Element>(sum);
        }
    }
}

template <typename Element>
class VectorLinear {
    TQue<QuePosition::VECIN, 1> operands;
    TQue<QuePosition::VECOUT, 1> packed;
    TBuf<QuePosition::VECCALC> widened, scratch, sums, results;
    GlobalTensor<Element> input, weight, bias, output;

    __aicore__ inline void Read(LocalTensor<Element> target, GlobalTensor<Element>& source,
                               int64_t offset, int64_t stride, int32_t count) {
        if (stride == 1) {
            DataCopyExtParams params(1, count * sizeof(Element), 0, 0, 0);
            DataCopyPadExtParams<Element> pad{};
            DataCopyPad(target, source[offset], params, pad);
        } else {
            PipeBarrier<PIPE_ALL>();
            for (int32_t lane = 0; lane < count; ++lane) {
                target.SetValue(lane, source.GetValue(offset + lane * stride));
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline float Dot(const LinearLayout& layout, int64_t inputOffset, int64_t weightOffset) {
        auto partial = sums.Get<float>();
        auto temp = scratch.Get<float>();
        Duplicate(partial, 0.0f, Chunk);
        PipeBarrier<PIPE_V>();
        for (int64_t offset = 0; offset < layout.width; offset += Chunk) {
            int32_t count = layout.width - offset < Chunk ? layout.width - offset : Chunk;
            auto data = operands.AllocTensor<Element>();
            Read(data, input, inputOffset + offset * layout.metadata[0], layout.metadata[0], count);
            Read(data[Chunk], weight, weightOffset + offset * layout.metadata[1], layout.metadata[1], count);
            operands.EnQue(data);
            auto ready = operands.DeQue<Element>();
            auto values = widened.Get<float>();
            if constexpr (sizeof(Element) == sizeof(float)) {
                Mul(values, ready, ready[Chunk], count);
            } else {
                Cast(values, ready, RoundMode::CAST_NONE, count);
                Cast(values[Chunk], ready[Chunk], RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Mul(values, values, values[Chunk], count);
            }
            operands.FreeTensor(ready);
            PipeBarrier<PIPE_V>();
            Add(partial, partial, values, count);
            PipeBarrier<PIPE_V>();
        }
        auto reduced = widened.Get<float>();
        ReduceSum(reduced, partial, temp, Chunk);
        PipeBarrier<PIPE_ALL>();
        return reduced.GetValue(0);
    }

public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR inputPtr, GM_ADDR weightPtr, GM_ADDR biasPtr,
                              GM_ADDR outputPtr, const LinearLayout& layout) {
        input.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(inputPtr));
        weight.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(weightPtr));
        if (biasPtr != nullptr) bias.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(biasPtr));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(outputPtr));
        pipe.InitBuffer(operands, 1, 2 * Chunk * sizeof(Element));
        pipe.InitBuffer(packed, 1, Group * sizeof(Element));
        pipe.InitBuffer(widened, 2 * Chunk * sizeof(float));
        pipe.InitBuffer(scratch, Chunk * sizeof(float));
        pipe.InitBuffer(sums, Chunk * sizeof(float));
        pipe.InitBuffer(results, Group * sizeof(float));
        auto local = results.Get<float>();
        for (int64_t first = GetBlockIdx() * Group; first < layout.elements; first += GetBlockNum() * Group) {
            int32_t count = layout.elements - first < Group ? layout.elements - first : Group;
            PipeBarrier<PIPE_ALL>();
            for (int32_t lane = 0; lane < count; ++lane) {
                int64_t inputOffset, weightOffset, biasOffset;
                layout.Offsets(first + lane, inputOffset, weightOffset, biasOffset);
                float value = layout.width ? Dot(layout, inputOffset, weightOffset) : 0.0f;
                local.SetValue(lane, value);
            }
            PipeBarrier<PIPE_ALL>();
            if (biasPtr != nullptr) {
                auto gathered = operands.AllocTensor<Element>();
                for (int32_t lane = 0; lane < count; ++lane) {
                    int64_t inputOffset, weightOffset, biasOffset;
                    layout.Offsets(first + lane, inputOffset, weightOffset, biasOffset);
                    gathered.SetValue(lane, bias.GetValue(biasOffset));
                }
                PipeBarrier<PIPE_ALL>();
                operands.EnQue(gathered);
                auto biasValues = operands.DeQue<Element>();
                if constexpr (sizeof(Element) == sizeof(float)) {
                    Add(local, local, biasValues, count);
                } else {
                    auto biasFloat = widened.Get<float>();
                    Cast(biasFloat, biasValues, RoundMode::CAST_NONE, count);
                    PipeBarrier<PIPE_V>();
                    Add(local, local, biasFloat, count);
                }
                operands.FreeTensor(biasValues);
                PipeBarrier<PIPE_V>();
            }
            auto destination = packed.AllocTensor<Element>();
            if constexpr (sizeof(Element) == sizeof(float)) {
                Adds(destination, local, 0.0f, count);
            } else {
                Cast(destination, local, RoundMode::CAST_RINT, count);
            }
            packed.EnQue(destination);
            auto ready = packed.DeQue<Element>();
            DataCopyPad(output[first], ready, DataCopyExtParams(1, count * sizeof(Element), 0, 0, 0));
            packed.FreeTensor(ready);
        }
    }
};
}

extern "C" __global__ __aicore__ void linear_generic(GM_ADDR input, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR output, GM_ADDR metadata, int64_t elements, int64_t columns, int64_t width,
    int64_t rank, int32_t dtype) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LinearLayout layout{reinterpret_cast<__gm__ int64_t*>(metadata), elements, columns, width, rank};
    TPipe pipe;
    switch (dtype) {
        case 0: VectorLinear<bfloat16_t>().Run(pipe, input, weight, bias, output, layout); break;
        case 1: VectorLinear<half>().Run(pipe, input, weight, bias, output, layout); break;
        case 2: VectorLinear<float>().Run(pipe, input, weight, bias, output, layout); break;
        case 3: VectorLinear<double>().Run(pipe, input, weight, bias, output, layout); break;
        case 4: ScalarLinear<uint8_t, uint64_t>(input, weight, bias, output, layout); break;
        case 5: ScalarLinear<int8_t, uint64_t>(input, weight, bias, output, layout); break;
        case 6: ScalarLinear<int16_t, uint64_t>(input, weight, bias, output, layout); break;
        case 7: ScalarLinear<int32_t, uint64_t>(input, weight, bias, output, layout); break;
        case 8: ScalarLinear<int64_t, uint64_t>(input, weight, bias, output, layout); break;
    }
}
