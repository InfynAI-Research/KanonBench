#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void strided_scatter(
    GM_ADDR destination, GM_ADDR indices, GM_ADDR metadata,
    uint64_t valueLow, uint64_t valueHigh, int64_t width, int64_t indexWidth,
    int64_t slices, int64_t axisSize, int64_t axisCount,
    int64_t axisDstStride, int64_t axisIdxStride, int64_t outerRank,
    int64_t size0, int64_t dst0, int64_t idx0,
    int64_t size1, int64_t dst1, int64_t idx1,
    int64_t size2, int64_t dst2, int64_t idx2,
    int64_t size3, int64_t dst3, int64_t idx3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t localMeta[12] = {size0, dst0, idx0, size1, dst1, idx1,
                                   size2, dst2, idx2, size3, dst3, idx3};
    auto remote = reinterpret_cast<__gm__ int64_t*>(metadata);
    auto index64 = reinterpret_cast<__gm__ int64_t*>(indices);
    auto index32 = reinterpret_cast<__gm__ int32_t*>(indices);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 32);
    auto words = buffer.Get<uint64_t>();
    words.SetValue(0, valueLow);
    words.SetValue(1, valueHigh);
    auto bytes = words.ReinterpretCast<uint8_t>();
    auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(event);
    WaitFlag<HardEvent::S_MTE3>(event);
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer(destination);
    DataCopyExtParams params{1, static_cast<uint32_t>(width), 0, 0, 0};
    for (int64_t slice = GetBlockIdx(); slice < slices; slice += GetBlockNum()) {
        int64_t remaining = slice;
        int64_t dstBase = 0;
        int64_t idxBase = 0;
        for (int64_t axis = outerRank - 1; axis >= 0; --axis) {
            const int64_t pos = axis * 3;
            const int64_t size = outerRank <= 4 ? localMeta[pos] : remote[pos];
            const int64_t dstStride = outerRank <= 4 ? localMeta[pos + 1] : remote[pos + 1];
            const int64_t idxStride = outerRank <= 4 ? localMeta[pos + 2] : remote[pos + 2];
            const int64_t coordinate = remaining % size;
            remaining /= size;
            dstBase += coordinate * dstStride;
            idxBase += coordinate * idxStride;
        }
        for (int64_t item = 0; item < axisCount; ++item) {
            const int64_t offset = idxBase + item * axisIdxStride;
            const int64_t target = indexWidth == 8 ? index64[offset] : static_cast<int64_t>(index32[offset]);
            if (target >= 0 && target < axisSize) {
                DataCopyPad(output[(dstBase + target * axisDstStride) * width], bytes, params);
            }
        }
    }
}
