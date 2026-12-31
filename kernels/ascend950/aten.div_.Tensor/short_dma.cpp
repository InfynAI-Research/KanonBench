#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void div_tiny(GM_ADDR self, GM_ADDR other, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> input(TPosition::VECIN, 0, 64);
    LocalTensor<float> divisor(TPosition::VECIN, 256, 64);
    LocalTensor<float> output(TPosition::VECOUT, 512, 64);
    auto x = (__ubuf__ float*)input.GetPhyAddr();
    auto y = (__ubuf__ float*)divisor.GetPhyAddr();
    auto z = (__ubuf__ float*)output.GetPhyAddr();
    const uint32_t bytes = count * 4;
    GlobalTensor<float> target, factor;
    target.SetGlobalBuffer((__gm__ float*)self);
    factor.SetGlobalBuffer((__gm__ float*)other);
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyExtParams payload{1, bytes, 0, 0, 0};
    DataCopyPad(input, target, payload, pad);
    DataCopyPad(divisor, factor, DataCopyExtParams{1, 4, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __VEC_SCOPE__ {
        Reg::RegTensor<float> lhs, rhs, result;
        uint32_t remaining = count;
        auto valid = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign(lhs, x);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rhs, y);
        Reg::Div(result, lhs, rhs, valid);
        Reg::StoreAlign(z, result, valid);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(target, output, payload);
}


extern "C" __global__ __aicore__ void div_tiny_blocks(GM_ADDR self, GM_ADDR other, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> input(TPosition::VECIN, 0, 64);
    LocalTensor<float> divisor(TPosition::VECIN, 256, 64);
    LocalTensor<float> output(TPosition::VECOUT, 512, 64);
    auto x = (__ubuf__ float*)input.GetPhyAddr();
    auto y = (__ubuf__ float*)divisor.GetPhyAddr();
    auto z = (__ubuf__ float*)output.GetPhyAddr();

    GlobalTensor<float> target, factor;
    target.SetGlobalBuffer((__gm__ float*)self);
    factor.SetGlobalBuffer((__gm__ float*)other);
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyParams payload(1, static_cast<uint16_t>(count), 0, 0);
    DataCopy(input, target, payload);
    DataCopyPad(divisor, factor, DataCopyExtParams{1, 4, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __VEC_SCOPE__ {
        Reg::RegTensor<float> lhs, rhs, result;
        uint32_t remaining = count * 8;
        auto valid = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign(lhs, x);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rhs, y);
        Reg::Div(result, lhs, rhs, valid);
        Reg::StoreAlign(z, result, valid);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(target, output, payload);
}

