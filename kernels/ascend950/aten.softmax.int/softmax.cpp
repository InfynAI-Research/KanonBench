#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t tileCapacity = 8192;
constexpr uint32_t vectorWidth = 64;

__simd_vf__ inline void NormalizeRows(__ubuf__ float* logits, __ubuf__ float* output,
                                     uint32_t width, uint16_t rows, uint16_t repeats)
{
    Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> negativeInfinity, ones, values, accumulator, reduced, broadcast;
    Reg::Duplicate(negativeInfinity, -__builtin_inff());
    Reg::Duplicate(ones, 1.0f);
    for (uint16_t row = 0; row < rows; ++row) {
        uint32_t offset = row * width;
        uint32_t remaining = width;
        Reg::Duplicate(accumulator, -__builtin_inff());
        for (uint16_t part = 0; part < repeats; ++part) {
            Reg::MaskReg valid = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(values, logits + offset + part * vectorWidth);
            Reg::Select(values, values, negativeInfinity, valid);
            Reg::Max(accumulator, accumulator, values, full);
        }
        Reg::ReduceMax(reduced, accumulator, full);
        Reg::Duplicate(broadcast, reduced, full);
        Reg::Duplicate(accumulator, 0.0f);
        remaining = width;
        for (uint16_t part = 0; part < repeats; ++part) {
            uint32_t index = offset + part * vectorWidth;
            Reg::MaskReg valid = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(values, logits + index);
            Reg::Sub(values, values, broadcast, valid);
            Reg::Exp(values, values, valid);
            Reg::Add(accumulator, accumulator, values, full);
            Reg::StoreAlign(output + index, values, valid);
        }
        Reg::ReduceSum(reduced, accumulator, full);
        Reg::Duplicate(broadcast, reduced, full);
        Reg::Div(broadcast, ones, broadcast, full);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        remaining = width;
        for (uint16_t part = 0; part < repeats; ++part) {
            uint32_t index = offset + part * vectorWidth;
            Reg::MaskReg valid = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(values, output + index);
            Reg::Mul(values, values, broadcast, valid);
            Reg::StoreAlign(output + index, values, valid);
        }
    }
}

__aicore__ inline void ComputeRows(LocalTensor<bfloat16_t> input, LocalTensor<float> logits,
                                  LocalTensor<float> output, uint32_t width, uint16_t rows)
{
    Cast(logits, input, RoundMode::CAST_NONE, width * rows);
    PipeBarrier<PIPE_V>();
    NormalizeRows(reinterpret_cast<__ubuf__ float*>(logits.GetPhyAddr()),
                  reinterpret_cast<__ubuf__ float*>(output.GetPhyAddr()),
                  width, rows, (width + vectorWidth - 1) / vectorWidth);
}

extern "C" __global__ __aicore__ void softmax_decode(GM_ADDR source, GM_ADDR destination, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> input;
    GlobalTensor<float> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source), width);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination), width);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, tileCapacity);
    LocalTensor<float> logits(TPosition::VECCALC, tileCapacity * 2, tileCapacity);
    LocalTensor<float> localOutput(TPosition::VECOUT, tileCapacity * 6, tileCapacity);
    DataCopy(localInput, input, width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeRows(localInput, logits, localOutput, width, 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, localOutput, width);
}

extern "C" __global__ __aicore__ void softmax_prefill(GM_ADDR source, GM_ADDR destination,
                                                   int64_t rows, uint32_t width)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(inputs, 2, tileCapacity * sizeof(bfloat16_t));
    pipe.InitBuffer(outputs, 2, tileCapacity * sizeof(float));
    pipe.InitBuffer(scratch, tileCapacity * sizeof(float));
    LocalTensor<float> logits = scratch.Get<float>();
    GlobalTensor<bfloat16_t> input;
    GlobalTensor<float> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination));
    int64_t blocks = GetBlockNum();
    int64_t block = GetBlockIdx();
    int64_t quotient = rows / blocks;
    int64_t extra = rows % blocks;
    int64_t start = block * quotient + (block < extra ? block : extra);
    int64_t end = start + quotient + (block < extra);
    uint32_t tileRows = tileCapacity / width;
    tileRows = tileRows > 128 ? 128 : tileRows;
    for (int64_t row = start; row < end; row += tileRows) {
        uint16_t count = end - row < tileRows ? end - row : tileRows;
        uint32_t elements = count * width;
        LocalTensor<bfloat16_t> incoming = inputs.AllocTensor<bfloat16_t>();
        DataCopy(incoming, input[row * width], elements);
        inputs.EnQue(incoming);
        LocalTensor<bfloat16_t> localInput = inputs.DeQue<bfloat16_t>();
        LocalTensor<float> localOutput = outputs.AllocTensor<float>();
        ComputeRows(localInput, logits, localOutput, width, count);
        inputs.FreeTensor(localInput);
        outputs.EnQue(localOutput);
        LocalTensor<float> outgoing = outputs.DeQue<float>();
        DataCopy(output[row * width], outgoing, elements);
        outputs.FreeTensor(outgoing);
    }
}
