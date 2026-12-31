#include "kernel_operator.h"

using namespace AscendC;

namespace {
struct Indexer {
    __gm__ int64_t *metadata;
    int64_t outputRank, rank, reductionSize;

    __aicore__ inline void Decode(int64_t index, int64_t begin, int64_t end,
                                 int64_t &left, int64_t &right) const {
        for (int64_t axis = end; axis > begin; --axis) {
            const int64_t base = (axis - 1) * 3;
            const int64_t extent = metadata[base];
            const int64_t coordinate = index % extent;
            index /= extent;
            left += coordinate * metadata[base + 1];
            right += coordinate * metadata[base + 2];
        }
    }
};

template <typename Element, typename Accumulator, typename Output = Element>
__aicore__ inline void ScalarContract(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst,
                                      const Indexer &layout, int64_t count, bool unary) {
    auto left = reinterpret_cast<__gm__ Element *>(lhs);
    auto right = reinterpret_cast<__gm__ Element *>(rhs);
    auto output = reinterpret_cast<__gm__ Output *>(dst);
    constexpr int64_t group = 32 / sizeof(Output);
    for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * group; start < count;
         start += static_cast<int64_t>(GetBlockNum()) * group) {
        for (int64_t lane = 0; lane < group && start + lane < count; ++lane) {
            int64_t leftBase = 0, rightBase = 0;
            layout.Decode(start + lane, 0, layout.outputRank, leftBase, rightBase);
            Accumulator total = 0;
            for (int64_t reduction = 0; reduction < layout.reductionSize; ++reduction) {
                int64_t leftOffset = leftBase, rightOffset = rightBase;
                layout.Decode(reduction, layout.outputRank, layout.rank, leftOffset, rightOffset);
                Accumulator value = static_cast<Accumulator>(left[leftOffset]);
                if (!unary) value *= static_cast<Accumulator>(right[rightOffset]);
                total += value;
            }
            output[start + lane] = static_cast<Output>(total);
        }
    }
}

template <typename Element>
__aicore__ inline void IntegerContract(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst,
                                       const Indexer &layout, int64_t count, bool unary) {
    if (unary) ScalarContract<Element, int64_t, int64_t>(lhs, rhs, dst, layout, count, true);
    else ScalarContract<Element, int64_t>(lhs, rhs, dst, layout, count, false);
}

template <typename Real>
__aicore__ inline void ComplexContract(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst,
                                       const Indexer &layout, int64_t count, bool unary) {
    auto left = reinterpret_cast<__gm__ Real *>(lhs);
    auto right = reinterpret_cast<__gm__ Real *>(rhs);
    auto output = reinterpret_cast<__gm__ Real *>(dst);
    constexpr int64_t group = 32 / (2 * sizeof(Real));
    for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * group; start < count;
         start += static_cast<int64_t>(GetBlockNum()) * group) {
        for (int64_t lane = 0; lane < group && start + lane < count; ++lane) {
            int64_t leftBase = 0, rightBase = 0;
            layout.Decode(start + lane, 0, layout.outputRank, leftBase, rightBase);
            Real realSum = 0, imagSum = 0;
            for (int64_t reduction = 0; reduction < layout.reductionSize; ++reduction) {
                int64_t leftOffset = leftBase, rightOffset = rightBase;
                layout.Decode(reduction, layout.outputRank, layout.rank, leftOffset, rightOffset);
                const Real leftReal = left[2 * leftOffset];
                const Real leftImag = left[2 * leftOffset + 1];
                if (unary) {
                    realSum += leftReal;
                    imagSum += leftImag;
                } else {
                    const Real rightReal = right[2 * rightOffset];
                    const Real rightImag = right[2 * rightOffset + 1];
                    realSum += leftReal * rightReal - leftImag * rightImag;
                    imagSum += leftReal * rightImag + leftImag * rightReal;
                }
            }
            output[2 * (start + lane)] = realSum;
            output[2 * (start + lane) + 1] = imagSum;
        }
    }
}

__aicore__ inline void BfloatContract(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst,
                                     const Indexer &layout, int64_t count, bool unary) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 1024);
    auto words = scratch.Get<uint16_t>();
    auto narrow = words.ReinterpretCast<bfloat16_t>();
    auto wide = words[128].ReinterpretCast<float>();
    auto left = reinterpret_cast<__gm__ uint16_t *>(lhs);
    auto right = reinterpret_cast<__gm__ uint16_t *>(rhs);
    auto output = reinterpret_cast<__gm__ uint16_t *>(dst);
    const auto scalarReady = pipe.FetchEventID(HardEvent::S_V);
    const auto vectorReady = pipe.FetchEventID(HardEvent::V_S);
    for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * 16; start < count;
         start += static_cast<int64_t>(GetBlockNum()) * 16) {
        for (int64_t lane = 0; lane < 16 && start + lane < count; ++lane) {
            int64_t leftBase = 0, rightBase = 0;
            layout.Decode(start + lane, 0, layout.outputRank, leftBase, rightBase);
            float total = 0.0f;
            for (int64_t offset = 0; offset < layout.reductionSize; offset += 64) {
                const int32_t valid = layout.reductionSize - offset < 64 ? layout.reductionSize - offset : 64;
                for (int32_t inner = 0; inner < valid; ++inner) {
                    int64_t leftOffset = leftBase, rightOffset = rightBase;
                    layout.Decode(offset + inner, layout.outputRank, layout.rank, leftOffset, rightOffset);
                    words.SetValue(inner, left[leftOffset]);
                    if (!unary) words.SetValue(inner + 64, right[rightOffset]);
                }
                SetFlag<HardEvent::S_V>(scalarReady);
                WaitFlag<HardEvent::S_V>(scalarReady);
                Cast(wide, narrow, RoundMode::CAST_NONE, valid);
                if (!unary) {
                    Cast(wide[64], narrow[64], RoundMode::CAST_NONE, valid);
                    PipeBarrier<PIPE_V>();
                    Mul(wide, wide, wide[64], valid);
                }
                SetFlag<HardEvent::V_S>(vectorReady);
                WaitFlag<HardEvent::V_S>(vectorReady);
                for (int32_t inner = 0; inner < valid; ++inner) total += wide.GetValue(inner);
            }
            wide.SetValue(0, total);
            SetFlag<HardEvent::S_V>(scalarReady);
            WaitFlag<HardEvent::S_V>(scalarReady);
            Cast(narrow, wide, RoundMode::CAST_RINT, 1);
            SetFlag<HardEvent::V_S>(vectorReady);
            WaitFlag<HardEvent::V_S>(vectorReady);
            output[start + lane] = words.GetValue(0);
        }
    }
}

class RowContract {
    static constexpr uint32_t width = 128;
    static constexpr uint32_t panel = 32;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 1> results;
    TBuf<TPosition::VECCALC> products;
    GlobalTensor<float> left, right, output;

public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst) {
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lhs));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rhs));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        pipe.InitBuffer(inputs, 2, panel * width * sizeof(float));
        pipe.InitBuffer(results, 1, width * sizeof(float));
        pipe.InitBuffer(products, width * sizeof(float));
    }

    __aicore__ inline void Run(const Indexer &layout, int64_t count) {
        const int64_t columns = layout.metadata[(layout.outputRank - 1) * 3];
        const int64_t leftStep = layout.metadata[layout.outputRank * 3 + 1];
        const int64_t rightStep = layout.metadata[layout.outputRank * 3 + 2];
        const int64_t chunks = (columns + width - 1) / width;
        const int64_t tasks = count / columns * chunks;
        auto product = products.Get<float>();
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t column = task % chunks * width;
            const uint32_t valid = columns - column < width ? columns - column : width;
            const uint32_t pitch = (valid + 7) / 8 * 8;
            const int64_t row = task / chunks;
            int64_t leftBase = 0, rightBase = column;
            layout.Decode(row, 0, layout.outputRank - 1, leftBase, rightBase);
            auto sum = results.AllocTensor<float>();
            Duplicate(sum, 0.0f, pitch);
            PipeBarrier<PIPE_V>();
            for (int64_t offset = 0; offset < layout.reductionSize; offset += panel) {
                const uint16_t rows = layout.reductionSize - offset < panel ?
                                      layout.reductionSize - offset : panel;
                auto source = inputs.AllocTensor<float>();
                DataCopyExtParams transfer(rows, valid * sizeof(float),
                    static_cast<uint32_t>((rightStep - valid) * sizeof(float)), 0, 0);
                DataCopyPadExtParams<float> padding(false, 0, 0, 0.0f);
                DataCopyPad(source, right[rightBase + offset * rightStep], transfer, padding);
                inputs.EnQue(source);
                auto values = inputs.DeQue<float>();
                for (uint32_t inner = 0; inner < rows; ++inner) {
                    const float coefficient = left.GetValue(leftBase + (offset + inner) * leftStep);
                    Muls(product, values[inner * pitch], coefficient, valid);
                    PipeBarrier<PIPE_V>();
                    Add(sum, sum, product, valid);
                    PipeBarrier<PIPE_V>();
                }
                inputs.FreeTensor(values);
            }
            results.EnQue(sum);
            auto result = results.DeQue<float>();
            DataCopyExtParams store(1, valid * sizeof(float), 0, 0, 0);
            DataCopyPad(output[row * columns + column], result, store);
            results.FreeTensor(result);
        }
    }
};
}

extern "C" __global__ __aicore__ void einsum_fallback(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR dst, GM_ADDR metadata, int64_t metadataOffset,
    int64_t count, int64_t outputRank, int64_t rank, int64_t reductionSize,
    int64_t dtype, int64_t unary, int64_t vectorRows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Indexer layout{reinterpret_cast<__gm__ int64_t *>(metadata) + metadataOffset,
                   outputRank, rank, reductionSize};
    if (vectorRows) {
        TPipe pipe;
        RowContract kernel;
        kernel.Init(pipe, lhs, rhs, dst);
        kernel.Run(layout, count);
        return;
    }
    switch (dtype) {
        case 0: ScalarContract<float, float>(lhs, rhs, dst, layout, count, unary); break;
        case 1: ScalarContract<half, float>(lhs, rhs, dst, layout, count, unary); break;
        case 2: BfloatContract(lhs, rhs, dst, layout, count, unary); break;
        case 4: IntegerContract<int64_t>(lhs, rhs, dst, layout, count, unary); break;
        case 5: IntegerContract<int32_t>(lhs, rhs, dst, layout, count, unary); break;
        case 6: IntegerContract<int16_t>(lhs, rhs, dst, layout, count, unary); break;
        case 7: IntegerContract<int8_t>(lhs, rhs, dst, layout, count, unary); break;
        case 8: IntegerContract<uint8_t>(lhs, rhs, dst, layout, count, unary); break;
        case 9: IntegerContract<bool>(lhs, rhs, dst, layout, count, unary); break;
        case 10: ComplexContract<float>(lhs, rhs, dst, layout, count, unary); break;
    }
}
