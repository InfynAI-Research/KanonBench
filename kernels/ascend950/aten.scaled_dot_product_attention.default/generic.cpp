#include "kernel_operator.h"
#include "device_exp.h"

using namespace AscendC;

namespace {
__aicore__ inline uint32_t randomWord(uint64_t seed, uint64_t index) {
    uint32_t first = uint32_t(index >> 2), second = uint32_t(index >> 34);
    uint32_t third = 0, fourth = 0;
    uint32_t lowKey = uint32_t(seed), highKey = uint32_t(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        uint64_t left = uint64_t(first) * 0xD2511F53u;
        uint64_t right = uint64_t(third) * 0xCD9E8D57u;
        first = uint32_t(right >> 32) ^ second ^ lowKey;
        second = uint32_t(right);
        third = uint32_t(left >> 32) ^ fourth ^ highKey;
        fourth = uint32_t(left);
        lowKey += 0x9E3779B9u;
        highKey += 0xBB67AE85u;
    }
    switch (index & 3) {
        case 0: return first;
        case 1: return second;
        case 2: return third;
        default: return fourth;
    }
}

template<class Input>
__aicore__ inline float loadFloat(Input input) {
    if constexpr (Std::is_same<Input, bfloat16_t>::value) {
        return AscendC::Cast(input);
    } else {
        return static_cast<float>(input);
    }
}

template<class Acc>
__aicore__ inline Acc readMask(GM_ADDR mask, int type, int64_t index) {
    if (type == 1) return loadFloat(reinterpret_cast<__gm__ bfloat16_t*>(mask)[index]);
    if (type == 2) return Acc(float(reinterpret_cast<__gm__ half*>(mask)[index]));
    if (type == 3) return Acc(reinterpret_cast<__gm__ float*>(mask)[index]);
    return Acc(0);
}

template<class Input, class Acc>
__aicore__ inline void genericRows(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask,
    GM_ADDR output, __gm__ int64_t* metadata, int64_t outerRank, int64_t totalRows,
    int64_t rows, int64_t keys, int64_t width, int64_t outWidth, int64_t keyGroup,
    int64_t valueGroup, int maskType, int causal, Acc scale, Acc dropout,
    uint64_t seed, uint64_t offset) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> expStorage;
    pipe.InitBuffer(expStorage, 32);
    auto expBuffer = expStorage.Get<float>();
    auto queryData = reinterpret_cast<__gm__ Input*>(query);
    auto keyData = reinterpret_cast<__gm__ Input*>(key);
    auto valueData = reinterpret_cast<__gm__ Input*>(value);
    auto result = reinterpret_cast<__gm__ Input*>(output);
    auto inner = metadata + outerRank * 5;
    const int64_t panels = (outWidth - 1) / 64 + 1;
    for (int64_t task = GetBlockIdx(); task < totalRows * panels; task += GetBlockNum()) {
        int64_t row = task / panels, queryRow = row % rows;
        int64_t panel = (task % panels) * 64;
        int64_t count = outWidth - panel < 64 ? outWidth - panel : 64;
        int64_t outer = row / rows;
        int64_t queryBase = queryRow * inner[0], keyBase = 0, valueBase = 0;
        int64_t maskBase = queryRow * inner[6];
        for (int64_t axis = outerRank - 1; axis >= 0; --axis) {
            auto dim = metadata + axis * 5;
            int64_t coord = outer % dim[0];
            outer /= dim[0];
            queryBase += coord * dim[1];
            keyBase += (axis == outerRank - 1 ? coord / keyGroup : coord) * dim[2];
            valueBase += (axis == outerRank - 1 ? coord / valueGroup : coord) * dim[3];
            maskBase += coord * dim[4];
        }
        Acc numerator[64];
        for (int lane = 0; lane < count; ++lane) numerator[lane] = Acc(0);
        Acc maximum = -Acc(__builtin_inf()), denominator = Acc(0);
        const int64_t limit = causal && queryRow + 1 < keys ? queryRow + 1 : keys;
        for (int64_t start = 0; start < limit; start += 32) {
            int64_t end = limit - start < 32 ? limit : start + 32;
            for (int64_t pos = start; pos < end; ++pos) {
                int64_t maskIndex = maskBase + pos * inner[7];
                if (maskType == 5 && !mask[maskIndex]) continue;
                Acc bias = readMask<Acc>(mask, maskType, maskIndex);
                if (bias == -Acc(__builtin_inf())) continue;
                Acc dot = Acc(0);
                for (int64_t feature = 0; feature < width; ++feature) {
                    dot += loadFloat(queryData[queryBase + feature * inner[1]]) *
                           loadFloat(keyData[keyBase + pos * inner[2] + feature * inner[3]]);
                }
                Acc score = dot * scale + bias;
                if (score == -Acc(__builtin_inf())) continue;
                Acc next = score > maximum ? score : maximum;
                Acc rescale = denominator == Acc(0) ? Acc(0) : maximum == next ? Acc(1) :
                    AttentionMath::exponential(expBuffer, maximum - next);
                Acc weight = score == next ? Acc(1) : AttentionMath::exponential(expBuffer, score - next);
                denominator = denominator * rescale + weight;
                maximum = next;
                if (dropout > Acc(0)) {
                    uint32_t word = randomWord(seed, offset + uint64_t(row) * keys + pos);
                    weight = dropout >= Acc(1) || Acc(word) * Acc(2.3283064365386963e-10) < dropout
                        ? Acc(0) : weight / (Acc(1) - dropout);
                }
                int64_t base = valueBase + pos * inner[4] + panel * inner[5];
                for (int lane = 0; lane < count; ++lane) {
                    numerator[lane] = numerator[lane] * rescale +
                        weight * loadFloat(valueData[base + lane * inner[5]]);
                }
            }
        }
        for (int lane = 0; lane < count; ++lane) {
            Acc answer = denominator == Acc(0) ? Acc(0) : numerator[lane] / denominator;
            if constexpr (Std::is_same<Input, bfloat16_t>::value) {
                result[row * outWidth + panel + lane] = AscendC::Cast(answer);
            } else {
                result[row * outWidth + panel + lane] = static_cast<Input>(answer);
            }
        }
    }
}
}

extern "C" __global__ __aicore__ void attention_generic(GM_ADDR query, GM_ADDR key,
    GM_ADDR value, GM_ADDR mask, GM_ADDR output, GM_ADDR meta, int64_t outerRank,
    int64_t totalRows, int64_t rows, int64_t keys, int64_t width, int64_t outWidth,
    int64_t keyGroup, int64_t valueGroup, int type, int maskType, int causal,
    float scale, float dropout, uint64_t seed, uint64_t offset) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto metadata = reinterpret_cast<__gm__ int64_t*>(meta);
#define RUN_ROWS(Input, Acc) genericRows<Input, Acc>(query, key, value, mask, output, metadata, \
    outerRank, totalRows, rows, keys, width, outWidth, keyGroup, valueGroup, maskType, \
    causal, Acc(scale), Acc(dropout), seed, offset)
    if (type == 1) RUN_ROWS(bfloat16_t, float);
    else if (type == 2) RUN_ROWS(half, float);
    else RUN_ROWS(float, float);
#undef RUN_ROWS
}
