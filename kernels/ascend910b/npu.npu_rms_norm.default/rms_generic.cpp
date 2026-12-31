#include "kernel_operator.h"
#include "row.h"

constexpr uint32_t TILE = 4096;

struct RmsLayout {
    __gm__ int64_t* meta;
    int32_t rank;
    int32_t prefix;
    int32_t flags;

    __aicore__ inline int64_t offset(int64_t index, bool weight) const {
        const int32_t begin = weight ? prefix : 0;
        const int32_t strides = weight ? 2 * rank - prefix : rank;
        int64_t result = 0;
        for (int32_t axis = rank - 1; axis >= begin; --axis) {
            const int64_t size = meta[axis];
            result += (index % size) * meta[strides + axis];
            index /= size;
        }
        return result;
    }
};

template <typename Element>
__aicore__ inline void readTile(GM_ADDR source, LocalTensor<Element> target,
                               int64_t start, uint32_t count, const RmsLayout& layout, bool weight) {
    GlobalTensor<Element> data;
    data.SetGlobalBuffer((__gm__ Element*)source);
    if (layout.flags & (weight ? 2 : 1)) {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
        DataCopyPadExtParams<Element> padding{false, 0, 0, 0};
        DataCopyPad(target, data[start], params, padding);
        fence<HardEvent::MTE2_V>();
    } else {
        for (uint32_t lane = 0; lane < count; ++lane)
            target.SetValue(lane, data.GetValue(layout.offset(start + lane, weight)));
        fence<HardEvent::S_V>();
    }
}

__aicore__ inline void loadFloat(GM_ADDR source, int32_t dtype, LocalTensor<float> target,
                                LocalTensor<uint16_t> raw, int64_t start, uint32_t count,
                                const RmsLayout& layout, bool weight) {
    if (dtype == 0) {
        readTile(source, target, start, count, layout, weight);
    } else {
        readTile(source, raw, start, count, layout, weight);
        if (dtype == 1)
            Cast(target, raw.ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        else
            Cast(target, raw.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        fence<HardEvent::V_MTE2>();
        fence<HardEvent::V_S>();
    }
}

template <typename Element>
__aicore__ inline void writeTile(GM_ADDR output, LocalTensor<Element> source,
                                int64_t start, uint32_t count) {
    GlobalTensor<Element> data;
    data.SetGlobalBuffer((__gm__ Element*)output + start);
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
    fence<HardEvent::V_MTE3>();
    DataCopyPad(data, source, params);
    fence<HardEvent::MTE3_V>();
    fence<HardEvent::MTE3_MTE2>();
    fence<HardEvent::MTE3_S>();
}

extern "C" __global__ __aicore__ void rms_generic(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                                  GM_ADDR rstd, GM_ADDR metadata,
                                                  int64_t rows, int64_t width, float epsilon,
                                                  int32_t rank, int32_t prefix, int32_t flags,
                                                  int32_t inputType, int32_t weightType) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RmsLayout layout{(__gm__ int64_t*)metadata, rank, prefix, flags};
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (3 * TILE + TILE / 2 + 144) * sizeof(float));
    auto input = storage.Get<float>();
    auto weight = input[TILE];
    auto scratch = input[2 * TILE];
    auto raw = input[3 * TILE].ReinterpretCast<uint16_t>();
    auto work = input[3 * TILE + TILE / 2];
    auto value = work[136];
    GlobalTensor<float> stats;
    stats.SetGlobalBuffer((__gm__ float*)rstd);
    for (int64_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        const int64_t base = row * width;
        float sum = 0.0f;
        for (int64_t start = 0; start < width; start += TILE) {
            const uint32_t count = width - start < TILE ? width - start : TILE;
            loadFloat(x, inputType, input, raw, base + start, count, layout, false);
            sum += squareSum(input, scratch, work, count);
            fence<HardEvent::V_MTE2>();
        }
        const float inverse = width == 0 ? 0.0f : inverseRms(work, sum / static_cast<float>(width), epsilon);
        value.SetValue(0, inverse);
        storeStats(stats[row], value, 1);
        fence<HardEvent::MTE3_S>();
        for (int64_t start = 0; start < width; start += TILE) {
            const uint32_t count = width - start < TILE ? width - start : TILE;
            if (width > TILE)
                loadFloat(x, inputType, input, raw, base + start, count, layout, false);
            loadFloat(gamma, weightType, weight, raw, start, count, layout, true);
            Muls(scratch, input, inverse, count);
            PipeBarrier<PIPE_V>();
            Mul(scratch, scratch, weight, count);
            PipeBarrier<PIPE_V>();
            if (inputType == 0) {
                writeTile(y, scratch, base + start, count);
            } else {
                if (inputType == 1)
                    Cast(raw.ReinterpretCast<half>(), scratch, RoundMode::CAST_RINT, count);
                else
                    Cast(raw.ReinterpretCast<bfloat16_t>(), scratch, RoundMode::CAST_RINT, count);
                writeTile(y, raw, base + start, count);
            }
        }
    }
}
