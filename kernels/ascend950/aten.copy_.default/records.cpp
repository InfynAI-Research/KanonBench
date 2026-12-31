#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void compact_records(
    GM_ADDR source, GM_ADDR destination, int64_t count, int32_t shift, int32_t padding) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t elements = 1024;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueue;
    TQue<TPosition::VECOUT, 1> outQueue;
    TBuf<TPosition::VECCALC> indices;
    TBuf<TPosition::VECCALC> gaps;
    pipe.InitBuffer(inQueue, 1, elements * 4);
    pipe.InitBuffer(outQueue, 1, elements * 2);
    pipe.InitBuffer(indices, elements * 4);
    pipe.InitBuffer(gaps, elements * 4);
    GlobalTensor<uint16_t> input;
    GlobalTensor<uint16_t> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(destination));
    auto offsets = indices.Get<int32_t>();
    auto extra = gaps.Get<int32_t>();
    CreateVecIndex(offsets, 0, elements);
    ShiftRight(extra, offsets, shift, elements);
    Muls(extra, extra, padding, elements);
    Add(offsets, offsets, extra, elements);
    Muls(offsets, offsets, 2, elements);
    for (int64_t base = int64_t(GetBlockIdx()) * elements; base < count;
         base += int64_t(GetBlockNum()) * elements) {
        const uint32_t valid = count - base < elements ? count - base : elements;
        const uint32_t span = valid + ((valid - 1) >> shift) * padding;
        auto loaded = inQueue.AllocTensor<uint16_t>();
        DataCopyPad(loaded, input[base + (base >> shift) * padding],
                    DataCopyExtParams(1, span * 2, 0, 0, 0), DataCopyPadExtParams<uint16_t>{});
        inQueue.EnQue(loaded);
        auto records = inQueue.DeQue<uint16_t>();
        auto compact = outQueue.AllocTensor<uint16_t>();
        Gather(compact, records, offsets.ReinterpretCast<uint32_t>(), 0, valid);
        inQueue.FreeTensor(records);
        outQueue.EnQue(compact);
        auto packed = outQueue.DeQue<uint16_t>();
        DataCopyPad(output[base], packed, DataCopyExtParams(1, valid * 2, 0, 0, 0));
        outQueue.FreeTensor(packed);
    }
}
