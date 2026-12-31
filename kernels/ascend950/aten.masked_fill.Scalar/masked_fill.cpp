#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void LoadTile(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    if ((count * sizeof(T)) % 32 == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, params, pad);
    }
}

__aicore__ inline void StoreTile(GlobalTensor<float> dst, LocalTensor<float> src, uint32_t count) {
    if (count % 8 == 0) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams params{1, count * 4, 0, 0, 0};
        DataCopyPad(dst, src, params);
    }
}

__aicore__ inline void MakePredicate(LocalTensor<uint8_t> pred, LocalTensor<half> converted,
                                     LocalTensor<uint8_t> bytes, uint32_t count) {
    Cast(converted, bytes, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    CompareScalar(pred, converted, static_cast<half>(0), CMPMODE::NE, count);
    PipeBarrier<PIPE_V>();
}

__simd_vf__ inline void MaskedTinyVectors(__ubuf__ float *result, __ubuf__ float *values,
                                         __ubuf__ uint8_t *bytes, uint16_t vectors, float fill) {
    Reg::RegTensor<float> original, replacement, selected;
    Reg::RegTensor<uint8_t> unpacked;
    Reg::MaskReg active = Reg::CreateMask<float>();
    Reg::MaskReg predicate;
    Reg::Duplicate(replacement, fill);
    for (uint16_t index = 0; index < vectors; ++index) {
        uint32_t offset = index * 64;
        Reg::LoadAlign(original, values + offset);
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK4_B8>(unpacked, bytes + offset);
        Reg::Compares<uint32_t, CMPMODE::NE>(predicate,
            reinterpret_cast<Reg::RegTensor<uint32_t> &>(unpacked), 0U, active);
        Reg::Select(selected, replacement, original, predicate);
        Reg::StoreAlign(result + offset, selected, active);
    }
}

template <uint32_t Vectors>
__simd_vf__ inline void MaskedFullVectors(__ubuf__ float *result, __ubuf__ float *values,
                                         __ubuf__ uint8_t *bytes, float fill) {
    Reg::RegTensor<float> original, replacement, selected;
    Reg::RegTensor<uint8_t> unpacked;
    Reg::MaskReg active = Reg::CreateMask<float>();
    Reg::MaskReg predicate;
    Reg::Duplicate(replacement, fill);
#pragma unroll
    for (uint32_t index = 0; index < Vectors; ++index) {
        const uint32_t offset = index * 64;
        Reg::LoadAlign(original, values + offset);
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK4_B8>(unpacked, bytes + offset);
        Reg::Compares<uint32_t, CMPMODE::NE>(predicate,
            reinterpret_cast<Reg::RegTensor<uint32_t> &>(unpacked), 0U, active);
        Reg::Select(selected, replacement, original, predicate);
        Reg::StoreAlign(result + offset, selected, active);
    }
}

template <uint32_t Vectors>
__aicore__ inline void MaskedTinyFull(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
    constexpr uint32_t count = Vectors * 64;
    GlobalTensor<float> inputGm, outputGm;
    GlobalTensor<uint8_t> maskGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), count);
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask), count);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), count);
    LocalTensor<float> values(TPosition::VECIN, 0, 256);
    LocalTensor<uint8_t> bytes(TPosition::VECIN, 1024, 256);
    LocalTensor<float> result(TPosition::VECOUT, 2848, 256);
    DataCopy(values, inputGm, count);
    DataCopy(bytes, maskGm, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    MaskedFullVectors<Vectors>(reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float *>(values.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint8_t *>(bytes.GetPhyAddr()), fill);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(outputGm, result, count);
}

extern "C" __global__ __aicore__ void masked_tiny_full_1(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedTinyFull<1>(input, mask, output, fill);
}

extern "C" __global__ __aicore__ void masked_tiny_full_2(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedTinyFull<2>(input, mask, output, fill);
}

extern "C" __global__ __aicore__ void masked_tiny_full_3(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedTinyFull<3>(input, mask, output, fill);
}

extern "C" __global__ __aicore__ void masked_tiny_full_4(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedTinyFull<4>(input, mask, output, fill);
}

extern "C" __global__ __aicore__ void masked_tiny(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
                                                uint32_t count, float fill) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> inputGm, outputGm;
    GlobalTensor<uint8_t> maskGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), count);
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask), count);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), count);
    LocalTensor<float> values(TPosition::VECIN, 0, 256);
    LocalTensor<uint8_t> bytes(TPosition::VECIN, 1024, 256);
    LocalTensor<float> result(TPosition::VECOUT, 2848, 256);
    LoadTile(values, inputGm, count);
    LoadTile(bytes, maskGm, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (count % 64 == 0) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MaskedTinyVectors(reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ float *>(values.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint8_t *>(bytes.GetPhyAddr()),
                          static_cast<uint16_t>(count / 64), fill);
    } else {
        LocalTensor<half> converted(TPosition::VECCALC, 1280, 256);
        LocalTensor<uint8_t> pred(TPosition::VECCALC, 1792, 32);
        LocalTensor<float> fills(TPosition::VECCALC, 1824, 256);
        Duplicate(fills, fill, count);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MakePredicate(pred, converted, bytes, count);
        Select(result, pred, fills, values, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTile(outputGm, result, count);
}

constexpr uint32_t TILE = 8192;

class MaskedStream {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECIN, 1> masks;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<QuePosition::VECCALC> scratch, predicates, fillBuffer;
    GlobalTensor<float> inputGm, outputGm;
    GlobalTensor<uint8_t> maskGm;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR mask, GM_ADDR output, float fill) {
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input));
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
        pipe.InitBuffer(inputs, 2, TILE * sizeof(float));
        pipe.InitBuffer(masks, 1, TILE);
        pipe.InitBuffer(outputs, 2, TILE * sizeof(float));
        pipe.InitBuffer(scratch, TILE * sizeof(half));
        pipe.InitBuffer(predicates, TILE / 8);
        pipe.InitBuffer(fillBuffer, TILE * sizeof(float));
        Duplicate(fillBuffer.Get<float>(), fill, TILE);
    }

    __aicore__ inline void PrepareMask(int64_t offset, uint32_t count) {
        auto bytes = masks.AllocTensor<uint8_t>();
        LoadTile(bytes, maskGm[offset], count);
        masks.EnQue(bytes);
        auto ready = masks.DeQue<uint8_t>();
        MakePredicate(predicates.Get<uint8_t>(), scratch.Get<half>(), ready, count);
        masks.FreeTensor(ready);
    }

    __aicore__ inline void Process(int64_t offset, uint32_t count, uint32_t width,
                                   int64_t innerRows, int64_t middleRows,
                                   int64_t innerStride, int64_t middleStride, int64_t outerStride) {
        auto values = inputs.AllocTensor<float>();
        if (width == 0) {
            LoadTile(values, inputGm[offset], count);
        } else {
            int64_t row = offset / width;
            for (uint32_t pos = 0; pos < count; pos += width, ++row) {
                int64_t plane = row / innerRows;
                int64_t source = (row % innerRows) * innerStride +
                                 (plane % middleRows) * middleStride + (plane / middleRows) * outerStride;
                Duplicate(values[pos], inputGm.GetValue(source), width);
            }
            PipeBarrier<PIPE_V>();
        }
        inputs.EnQue(values);
        auto ready = inputs.DeQue<float>();
        auto result = outputs.AllocTensor<float>();
        Select(result, predicates.Get<uint8_t>(), fillBuffer.Get<float>(), ready,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        outputs.EnQue(result);
        inputs.FreeTensor(ready);
        auto stored = outputs.DeQue<float>();
        StoreTile(outputGm[offset], stored, count);
        outputs.FreeTensor(stored);
    }
};

extern "C" __global__ __aicore__ void masked_stream(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
        int64_t total, int64_t period, float fill, uint32_t width, int64_t innerRows,
        int64_t middleRows, int64_t innerStride, int64_t middleStride, int64_t outerStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    MaskedStream kernel;
    kernel.Init(input, mask, output, fill);
    uint32_t tile = width == 0 ? TILE : (TILE / width) * width;
    int64_t segments = (period - 1) / tile + 1;
    int64_t planes = total / period;
    int64_t blocks = GetBlockNum();
    int64_t block = GetBlockIdx();
    int64_t groups = blocks / segments;
    if (groups == 0) groups = 1;
    if (segments <= blocks && block >= groups * segments) return;
    int64_t group = block / segments;
    int64_t first = planes * group / groups;
    int64_t last = planes * (group + 1) / groups;
    for (int64_t segment = block % segments; segment < segments; segment += blocks) {
        int64_t start = segment * tile;
        uint32_t count = period - start < tile ? static_cast<uint32_t>(period - start) : tile;
        kernel.PrepareMask(start, count);
        for (int64_t plane = first; plane < last; ++plane) {
            kernel.Process(plane * period + start, count, width, innerRows, middleRows,
                           innerStride, middleStride, outerStride);
        }
        PipeBarrier<PIPE_V>();
    }
}
