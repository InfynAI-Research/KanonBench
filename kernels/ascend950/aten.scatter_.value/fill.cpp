#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void scatter_one(GM_ADDR destination, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(destination), 1);
    LocalTensor<float> buffer(TPosition::VECOUT, 0, 8);
    buffer.SetValue(0, value);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyExtParams params{1, sizeof(float), 0, 0, 0};
    DataCopyPad(target, buffer, params);
}

extern "C" __global__ __aicore__ void scatter_fill(GM_ADDR destination, int64_t count, float value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 4096;
    TPipe pipe;
    TQue<QuePosition::VECOUT, 2> output;
    pipe.InitBuffer(output, 2, tile * sizeof(float));
    GlobalTensor<float> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(destination), count);
    const bool aligned = (reinterpret_cast<uint64_t>(destination) & 31) == 0;
    const int64_t step = static_cast<int64_t>(GetBlockNum()) * tile;
    for (int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tile; offset < count; offset += step) {
        const uint32_t length = count - offset < tile ? static_cast<uint32_t>(count - offset) : tile;
        LocalTensor<float> buffer = output.AllocTensor<float>();
        Duplicate(buffer, value, static_cast<int32_t>((length + 63) & ~63U));
        output.EnQue(buffer);
        LocalTensor<float> ready = output.DeQue<float>();
        if (aligned && (length & 7) == 0) {
            DataCopy(target[offset], ready, length);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(length * sizeof(float)), 0, 0, 0};
            DataCopyPad(target[offset], ready, params);
        }
        output.FreeTensor(ready);
    }
}
