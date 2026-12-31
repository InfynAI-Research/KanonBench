#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void LoadSpan(LocalTensor<T> local, GlobalTensor<T> global, uint32_t count) {
    uint32_t bytes = count * sizeof(T);
    if ((bytes & 31) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(local, global, params, pad);
    }
}

template <typename T>
__aicore__ inline void StoreSpan(GlobalTensor<T> global, LocalTensor<T> local, uint32_t count) {
    uint32_t bytes = count * sizeof(T);
    if ((bytes & 31) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

template <HardEvent event>
__aicore__ inline void SyncGather() {
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

extern "C" __global__ __aicore__ void gather_tiny(GM_ADDR source, GM_ADDR indices, GM_ADDR output, uint32_t width, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint32_t> sourceGm, outputGm;
    GlobalTensor<int64_t> indexGm;
    sourceGm.SetGlobalBuffer((__gm__ uint32_t *)source, width);
    indexGm.SetGlobalBuffer((__gm__ int64_t *)indices, count);
    outputGm.SetGlobalBuffer((__gm__ uint32_t *)output, count);
    LocalTensor<uint32_t> sourceUb(TPosition::VECIN, 0, 256);
    LocalTensor<int64_t> indexUb(TPosition::VECIN, 1024, 32);
    LocalTensor<uint32_t> outputUb(TPosition::VECOUT, 1280, 32);
    LoadSpan(sourceUb, sourceGm, width);
    LoadSpan(indexUb, indexGm, count);
    SyncGather<HardEvent::MTE2_S>();
    uint32_t pos = 0;
    for (; pos + 3 < count; pos += 4) {
        const int64_t firstIndex = indexUb.GetValue(pos);
        const int64_t secondIndex = indexUb.GetValue(pos + 1);
        const int64_t thirdIndex = indexUb.GetValue(pos + 2);
        const int64_t fourthIndex = indexUb.GetValue(pos + 3);
        if (firstIndex < 0 || firstIndex >= width || secondIndex < 0 || secondIndex >= width ||
            thirdIndex < 0 || thirdIndex >= width || fourthIndex < 0 || fourthIndex >= width) {
            assert(false && "gather index out of bounds");
            return;
        }
        const uint32_t firstValue = sourceUb.GetValue(firstIndex);
        const uint32_t secondValue = sourceUb.GetValue(secondIndex);
        const uint32_t thirdValue = sourceUb.GetValue(thirdIndex);
        const uint32_t fourthValue = sourceUb.GetValue(fourthIndex);
        outputUb.SetValue(pos, firstValue);
        outputUb.SetValue(pos + 1, secondValue);
        outputUb.SetValue(pos + 2, thirdValue);
        outputUb.SetValue(pos + 3, fourthValue);
    }
    for (; pos + 1 < count; pos += 2) {
        const int64_t firstIndex = indexUb.GetValue(pos);
        const int64_t secondIndex = indexUb.GetValue(pos + 1);
        if (firstIndex < 0 || firstIndex >= width || secondIndex < 0 || secondIndex >= width) {
            assert(false && "gather index out of bounds");
            return;
        }
        const uint32_t firstValue = sourceUb.GetValue(firstIndex);
        const uint32_t secondValue = sourceUb.GetValue(secondIndex);
        outputUb.SetValue(pos, firstValue);
        outputUb.SetValue(pos + 1, secondValue);
    }
    if (pos < count) {
        int64_t selected = indexUb.GetValue(pos);
        if (selected < 0 || selected >= width) {
            assert(false && "gather index out of bounds");
            return;
        }
        outputUb.SetValue(pos, sourceUb.GetValue(selected));
    }
    SyncGather<HardEvent::S_MTE3>();
    StoreSpan(outputGm, outputUb, count);
}

extern "C" __global__ __aicore__ void gather_batched(GM_ADDR source, GM_ADDR indices, GM_ADDR output, int64_t rows, uint32_t width, uint32_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> sourceQueue, indexQueue;
    TQue<TPosition::VECOUT, 2> outputQueue;
    TBuf<TPosition::VECCALC> offsetBuffer;
    pipe.InitBuffer(sourceQueue, 2, 32 * 1024);
    pipe.InitBuffer(indexQueue, 2, 32 * 32 * sizeof(int64_t));
    pipe.InitBuffer(outputQueue, 2, 32 * 32 * sizeof(float));
    pipe.InitBuffer(offsetBuffer, 32 * 32 * sizeof(uint32_t));
    auto offsets = offsetBuffer.Get<uint32_t>();
    GlobalTensor<float> sourceGm, outputGm;
    GlobalTensor<int64_t> indexGm;
    sourceGm.SetGlobalBuffer((__gm__ float *)source);
    indexGm.SetGlobalBuffer((__gm__ int64_t *)indices);
    outputGm.SetGlobalBuffer((__gm__ float *)output);
    const int64_t step = 32LL * GetBlockNum();
    const int64_t first = 32LL * GetBlockIdx();
    for (int64_t row = first; row < rows; row += step) {
        uint32_t active = rows - row < 32 ? rows - row : 32;
        uint32_t count = active * columns;
        auto sourceIn = sourceQueue.AllocTensor<float>();
        auto indexIn = indexQueue.AllocTensor<int64_t>();
        LoadSpan(sourceIn, sourceGm[row * width], active * width);
        LoadSpan(indexIn, indexGm[row * columns], count);
        sourceQueue.EnQue(sourceIn);
        indexQueue.EnQue(indexIn);
        auto sourceUb = sourceQueue.DeQue<float>();
        auto indexUb = indexQueue.DeQue<int64_t>();
        SyncGather<HardEvent::MTE2_S>();
        if (row != first) {
            SyncGather<HardEvent::V_S>();
        }
        uint32_t pos = 0;
        for (uint32_t localRow = 0; localRow < active; ++localRow) {
            uint32_t base = localRow * width;
            for (uint32_t column = 0; column < columns; ++column, ++pos) {
                int64_t selected = indexUb.GetValue(pos);
                if (selected < 0 || selected >= width) {
                    assert(false && "gather index out of bounds");
                    return;
                }
                offsets.SetValue(pos, (base + static_cast<uint32_t>(selected)) * sizeof(float));
            }
        }
        SyncGather<HardEvent::S_V>();
        indexQueue.FreeTensor(indexUb);
        auto outputUb = outputQueue.AllocTensor<float>();
        Gather(outputUb, sourceUb, offsets, 0U, count);
        sourceQueue.FreeTensor(sourceUb);
        outputQueue.EnQue(outputUb);
        auto packed = outputQueue.DeQue<float>();
        StoreSpan(outputGm[row * columns], packed, count);
        outputQueue.FreeTensor(packed);
    }
}
