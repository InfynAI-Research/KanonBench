#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void range_singleton(GM_ADDR output) {
    *reinterpret_cast<__gm__ int64_t *>(output) = 0;
}

extern "C" __global__ __aicore__ void range_tiled(GM_ADDR output, uint32_t count) {
    constexpr uint32_t tile = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> indices;
    TQue<TPosition::VECOUT, 1> result;
    pipe.InitBuffer(indices, tile * sizeof(float));
    pipe.InitBuffer(result, 1, tile * sizeof(int64_t));
    auto sequence = indices.Get<float>();
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(output), count);
    for (uint32_t start = GetBlockIdx() * tile; start < count; start += GetBlockNum() * tile) {
        uint32_t size = count - start < tile ? count - start : tile;
        auto local = result.AllocTensor<int64_t>();
        CreateVecIndex(sequence, static_cast<float>(static_cast<int32_t>(start)), size);
        PipeBarrier<PIPE_V>();
        Cast(local, sequence, RoundMode::CAST_RINT, size);
        result.EnQue(local);
        auto ready = result.DeQue<int64_t>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(size * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(destination[start], ready, copy);
        result.FreeTensor(ready);
    }
}

extern "C" int32_t aoti_torch_get_current_npu_stream(int32_t device_index, void **stream);

extern "C" int32_t launch_range(uint8_t *output, uint32_t count, uint32_t specialize, int32_t device_index) {
    void *stream;
    int32_t status = aoti_torch_get_current_npu_stream(device_index, &stream);
    if (status != 0) return status;
    if (specialize && count == 1) {
        range_singleton<<<1, nullptr, stream>>>(output);
    } else {
        uint32_t blocks = (count + 1023) / 1024;
        range_tiled<<<blocks < 40 ? blocks : 40, nullptr, stream>>>(output, count);
    }
    return 0;
}
