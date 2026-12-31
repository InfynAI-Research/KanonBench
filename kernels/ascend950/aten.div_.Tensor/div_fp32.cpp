#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t tileSize = 2048;
constexpr uint32_t tileBytes = tileSize * sizeof(float);

__aicore__ inline void loadFloat(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t count) {
    if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(dst, src, params, pad);
    }
}

__aicore__ inline void storeFloat(GlobalTensor<float> dst, LocalTensor<float> src, uint32_t count) {
    if ((count & 7) == 0 && (reinterpret_cast<uint64_t>(dst.GetPhyAddr()) & 31) == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

template<HardEvent event>
__aicore__ inline void syncPipe() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

}

namespace {
class RowDivision {
    TQue<QuePosition::VECIN, 2> inputs, divisors;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> expandedBuffer, offsetsBuffer;
    GlobalTensor<float> numerator, divisor;

    __aicore__ inline void process(int64_t start, int64_t row, uint32_t count, uint32_t rowCount, bool split) {
        auto input = inputs.AllocTensor<float>();
        auto values = divisors.AllocTensor<float>();
        loadFloat(input, numerator[start], count);
        loadFloat(values, divisor[row], rowCount);
        inputs.EnQue(input);
        divisors.EnQue(values);
        auto readyInput = inputs.DeQue<float>();
        auto readyValues = divisors.DeQue<float>();
        auto expanded = expandedBuffer.Get<float>();
        auto result = outputs.AllocTensor<float>();
        if (split) {
            syncPipe<HardEvent::MTE2_S>();
            float value = readyValues.GetValue(0);
            Duplicate(expanded, value, static_cast<int32_t>(count));
        } else {
            Gather(expanded, readyValues, offsetsBuffer.Get<uint32_t>(), 0u, count);
        }
        PipeBarrier<PIPE_V>();
        Div(result, readyInput, expanded, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        outputs.EnQue(result);
        inputs.FreeTensor(readyInput);
        divisors.FreeTensor(readyValues);
        auto readyResult = outputs.DeQue<float>();
        storeFloat(numerator[start], readyResult, count);
        outputs.FreeTensor(readyResult);
    }

public:
    __aicore__ inline void run(TPipe& pipe, GM_ADDR self, GM_ADDR other, int64_t rows, int64_t width) {
        numerator.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(self), rows * width);
        divisor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(other), rows);
        pipe.InitBuffer(inputs, 2, tileBytes);
        pipe.InitBuffer(divisors, 2, tileBytes);
        pipe.InitBuffer(outputs, 2, tileBytes);
        pipe.InitBuffer(expandedBuffer, tileBytes);
        pipe.InitBuffer(offsetsBuffer, tileBytes);
        int64_t block = GetBlockIdx();
        int64_t blocks = GetBlockNum();
        int64_t first = rows / blocks * block + (block < rows % blocks ? block : rows % blocks);
        int64_t last = first + rows / blocks + (block < rows % blocks);
        if (width > tileSize) {
            for (int64_t row = first; row < last; ++row) {
                for (int64_t column = 0; column < width; column += tileSize) {
                    uint32_t count = width - column < tileSize ? width - column : tileSize;
                    process(row * width + column, row, count, 1, true);
                }
            }
            return;
        }
        uint32_t rowWidth = static_cast<uint32_t>(width);
        uint32_t capacity = tileSize / rowWidth;
        uint32_t packed = last - first < capacity ? last - first : capacity;
        auto offsets = offsetsBuffer.Get<uint32_t>();
        for (uint32_t lane = 0; lane < packed * rowWidth; ++lane) {
            offsets.SetValue(lane, (lane / rowWidth) * sizeof(float));
        }
        syncPipe<HardEvent::S_V>();
        for (int64_t row = first; row < last; row += capacity) {
            uint32_t rowCount = last - row < capacity ? last - row : capacity;
            process(row * width, row, rowCount * rowWidth, rowCount, false);
        }
    }
};
}

extern "C" __global__ __aicore__ void div_rows(GM_ADDR self, GM_ADDR other, int64_t rows, int64_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    RowDivision kernel;
    kernel.run(pipe, self, other, rows, width);
}
