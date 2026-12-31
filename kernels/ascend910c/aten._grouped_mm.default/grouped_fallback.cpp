#include "kernel_operator.h"

using namespace AscendC;

class GroupedFallback {
    static constexpr uint32_t Chunk = 2048;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> leftQueue;
    TQue<TPosition::VECIN, 2> rightQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> scratch;
    LocalTensor<float> leftFloat;
    LocalTensor<float> rightFloat;
    LocalTensor<float> products;
    LocalTensor<float> reduction;
    LocalTensor<float> result;

    template <HardEvent Event>
    __aicore__ inline void Sync() {
        event_t event = static_cast<event_t>(pipe.FetchEventID(Event));
        SetFlag<Event>(event);
        WaitFlag<Event>(event);
    }

    template <typename Element>
    __aicore__ inline void Gather(TQue<TPosition::VECIN, 2>& queue, GM_ADDR address,
                                 int64_t base, int64_t stride, uint32_t count) {
        GlobalTensor<Element> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address));
        auto local = queue.AllocTensor<Element>();
        if (stride == 1) {
            DataCopyExtParams transfer{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
            DataCopyPadExtParams<Element> padding{false, 0, 0, 0};
            DataCopyPad(local, source[base], transfer, padding);
        } else {
            Sync<HardEvent::V_S>();
            for (uint32_t index = 0; index < count; ++index) {
                local.SetValue(index, source.GetValue(base + index * stride));
            }
            Sync<HardEvent::S_V>();
        }
        queue.EnQue(local);
    }

    template <typename Element>
    __aicore__ inline float Dot(GM_ADDR lhs, GM_ADDR rhs, int64_t leftBase,
                               int64_t rightBase, int64_t leftStep, int64_t rightStep,
                               int64_t length) {
        float sum = 0.0f;
        for (int64_t offset = 0; offset < length; offset += Chunk) {
            uint32_t count = length - offset < Chunk ? length - offset : Chunk;
            Gather<Element>(leftQueue, lhs, leftBase + offset * leftStep, leftStep, count);
            Gather<Element>(rightQueue, rhs, rightBase + offset * rightStep, rightStep, count);
            auto left = leftQueue.DeQue<Element>();
            auto right = rightQueue.DeQue<Element>();
            if constexpr (sizeof(Element) == sizeof(float)) {
                Mul(products, left, right, count);
            } else {
                Cast(leftFloat, left, RoundMode::CAST_NONE, count);
                Cast(rightFloat, right, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Mul(products, leftFloat, rightFloat, count);
            }
            leftQueue.FreeTensor(left);
            rightQueue.FreeTensor(right);
            PipeBarrier<PIPE_V>();
            ReduceSum(result, products, reduction, count);
            Sync<HardEvent::V_S>();
            sum += result.GetValue(0);
            Sync<HardEvent::S_V>();
        }
        return sum;
    }

    __aicore__ inline float Compute(GM_ADDR lhs, GM_ADDR rhs, uint32_t type,
                                    int64_t leftBase, int64_t rightBase,
                                    int64_t leftStep, int64_t rightStep, int64_t length) {
        if (type == 0) return Dot<bfloat16_t>(lhs, rhs, leftBase, rightBase, leftStep, rightStep, length);
        if (type == 1) return Dot<half>(lhs, rhs, leftBase, rightBase, leftStep, rightStep, length);
        return Dot<float>(lhs, rhs, leftBase, rightBase, leftStep, rightStep, length);
    }

    template <typename Element>
    __aicore__ inline float ReadLowPrecision(GM_ADDR address, int64_t index) {
        Gather<Element>(leftQueue, address, index, 1, 1);
        auto value = leftQueue.DeQue<Element>();
        Cast(result, value, RoundMode::CAST_NONE, 1);
        leftQueue.FreeTensor(value);
        Sync<HardEvent::V_S>();
        float scalar = result.GetValue(0);
        Sync<HardEvent::S_V>();
        return scalar;
    }

    __aicore__ inline float ReadBias(GM_ADDR address, int64_t index, uint32_t type) {
        if (type == 0) return ReadLowPrecision<bfloat16_t>(address, index);
        if (type == 1) return ReadLowPrecision<half>(address, index);
        return reinterpret_cast<__gm__ float*>(address)[index];
    }

    template <typename Element>
    __aicore__ inline void Store(GM_ADDR address, int64_t index, float value) {
        GlobalTensor<Element> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address));
        auto local = outputQueue.AllocTensor<Element>();
        if constexpr (sizeof(Element) == 2) {
            Duplicate(result, value, 8);
            PipeBarrier<PIPE_V>();
            Cast(local, result, RoundMode::CAST_RINT, 1);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(local, value, 8);
        }
        outputQueue.EnQue(local);
        auto ready = outputQueue.DeQue<Element>();
        DataCopyExtParams transfer{1, static_cast<uint32_t>(sizeof(Element)), 0, 0, 0};
        DataCopyPad(destination[index], ready, transfer);
        outputQueue.FreeTensor(ready);
    }

public:
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR offs, GM_ADDR bias,
                              GM_ADDR dst, uint32_t mode, uint32_t inputType,
                              uint32_t outputType, uint32_t biasType, int64_t groups,
                              int64_t rows, int64_t width, int64_t depth,
                              int64_t leftGroup, int64_t leftRow, int64_t leftStep,
                              int64_t rightGroup, int64_t rightStep, int64_t rightCol,
                              int64_t offsetStride, int64_t biasGroup,
                              int64_t biasRow, int64_t biasCol) {
        pipe.InitBuffer(leftQueue, 2, Chunk * 8);
        pipe.InitBuffer(rightQueue, 2, Chunk * 8);
        pipe.InitBuffer(outputQueue, 2, 256 * 8);
        pipe.InitBuffer(scratch, (4 * Chunk + 256) * sizeof(float));
        leftFloat = scratch.Get<float>();
        rightFloat = leftFloat[Chunk];
        products = leftFloat[2 * Chunk];
        reduction = leftFloat[3 * Chunk];
        result = leftFloat[4 * Chunk];
        auto endpoints = reinterpret_cast<__gm__ int32_t*>(offs);
        int64_t start = 0;
        int64_t ordinal = GetBlockIdx();
        int64_t prefix = 0;
        for (int64_t group = 0; group < groups; ++group) {
            int64_t end = mode == 3 ? 0 : endpoints[group * offsetStride];
            int64_t height = mode == 1 ? end - start : rows;
            int64_t columns = mode == 2 ? end - start : width;
            int64_t length = mode == 0 ? end - start : depth;
            int64_t innerStart = mode == 0 ? start : 0;
            int64_t next = prefix + height * columns;
            for (; ordinal < next; ordinal += GetBlockNum()) {
                int64_t local = ordinal - prefix;
                int64_t row = local / columns + (mode == 1 ? start : 0);
                int64_t col = local % columns + (mode == 2 ? start : 0);
                int64_t leftBase = group * leftGroup + row * leftRow + innerStart * leftStep;
                int64_t rightBase = group * rightGroup + col * rightCol + innerStart * rightStep;
                float value = Compute(lhs, rhs, inputType, leftBase, rightBase,
                                       leftStep, rightStep, length);
                if (bias != nullptr) {
                    value += ReadBias(bias, group * biasGroup + row * biasRow + col * biasCol, biasType);
                }
                int64_t outputRow = row + ((mode == 0 || mode == 3) ? group * rows : 0);
                int64_t index = outputRow * width + col;
                if (outputType == 0) Store<bfloat16_t>(dst, index, value);
                else if (outputType == 1) Store<half>(dst, index, value);
                else Store<float>(dst, index, value);
            }
            prefix = next;
            start = end;
        }
    }
};

extern "C" __global__ __aicore__ void grouped_fallback(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR offs, GM_ADDR bias, GM_ADDR dst,
    uint32_t mode, uint32_t inputType, uint32_t outputType, uint32_t biasType,
    int64_t groups, int64_t rows, int64_t width, int64_t depth,
    int64_t leftGroup, int64_t leftRow, int64_t leftStep,
    int64_t rightGroup, int64_t rightStep, int64_t rightCol,
    int64_t offsetStride, int64_t biasGroup, int64_t biasRow, int64_t biasCol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GroupedFallback kernel;
    kernel.Run(lhs, rhs, offs, bias, dst, mode, inputType, outputType, biasType,
               groups, rows, width, depth, leftGroup, leftRow, leftStep,
               rightGroup, rightStep, rightCol, offsetStride, biasGroup, biasRow, biasCol);
}
