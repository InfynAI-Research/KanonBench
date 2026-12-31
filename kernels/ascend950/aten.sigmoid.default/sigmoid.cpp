#include "kernel_operator.h"
using namespace AscendC;

namespace {
// A tile holds 32 complete FP32 vector registers. Both source types use
// the same FP32 arithmetic and have identical work-space requirements.
constexpr uint32_t vectorLanes = 256 / sizeof(float);
constexpr uint32_t tileLanes = 32 * vectorLanes;
constexpr uint32_t dmaBlock = 32;
constexpr uint32_t maxCores = 56;


constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// One FP32 vector. Unpack, evaluate and round once, with no UB intermediates.
__simd_vf__ inline void logisticVector(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst,
                                       uint32_t remaining) {
    auto active = Reg::UpdateMask<float>(remaining);
    Reg::RegTensor<bfloat16_t> packed;
    Reg::RegTensor<float> x, minus, z, one, e, top, bottom, y;
    Reg::MaskReg positive;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(packed, src);
    Reg::Cast<float, bfloat16_t, widen>(x, packed, active);
    Reg::Duplicate<float>(one, 1.0f);
    Reg::Compares<float, CMPMODE::GT>(positive, x, 0.0f, active);
    Reg::Muls(minus, x, -1.0f, active);
    Reg::Select(z, minus, x, positive);
    Reg::Exp(e, z, active);
    Reg::Select(top, one, e, positive);
    Reg::Adds(bottom, e, 1.0f, active);
    Reg::Div(y, top, bottom, active);
    Reg::Cast<bfloat16_t, float, narrow>(packed, y, active);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst, packed, active);
}

template<class DType, bool Aligned, bool Negative = false>
__aicore__ inline void sigmoidSlice(GM_ADDR input, GM_ADDR output, uint32_t size) {
    constexpr uint32_t ioBytes = tileLanes * sizeof(DType);
    constexpr uint32_t workBytes = tileLanes * sizeof(float);
    static_assert(2 * ioBytes + workBytes <= 203136);
    GlobalTensor<DType> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(input), size);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(output), size);
    LocalTensor<DType> values(TPosition::VECIN, 0, tileLanes);
    LocalTensor<float> work(TPosition::VECCALC, ioBytes, tileLanes);
    LocalTensor<DType> result(TPosition::VECOUT, ioBytes + workBytes, tileLanes);
    DataCopyExtParams copy{1, size * static_cast<uint32_t>(sizeof(DType)), 0, 0, 0};
    if constexpr (Aligned) {
        DataCopy(values, src, size);
    } else {
        DataCopyPadExtParams<DType> pad{};
        DataCopyPad(values, src, copy, pad);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (sizeof(DType) == 2) {
        Cast(work, values, RoundMode::CAST_NONE, size);
        if constexpr (!Negative) Muls(work, work, -1.0f, size);
    } else {
        Muls(work, values, Negative ? 1.0f : -1.0f, size);
    }
    Exp(work, work, size);
    Adds(work, work, 1.0f, size);
    if constexpr (sizeof(DType) == 2) {
        Reciprocal(work, work, size);
        Cast(result, work, RoundMode::CAST_RINT, size);
    } else {
        Reciprocal(result, work, size);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (Aligned) DataCopy(dst, result, size);
    else DataCopyPad(dst, result, copy);
}

template<class DType, bool Negative = false>
__aicore__ inline void sigmoidGrid(GM_ADDR input, GM_ADDR output, uint32_t count) {
    const bool aligned = !((reinterpret_cast<uint64_t>(input) |
                            reinterpret_cast<uint64_t>(output)) & (dmaBlock - 1));
    const uint64_t stride = uint64_t(GetBlockNum()) * tileLanes;
    for (uint64_t first = uint64_t(GetBlockIdx()) * tileLanes; first < count; first += stride) {
        const uint32_t remain = static_cast<uint32_t>(count - first);
        const uint32_t size = remain < tileLanes ? remain : tileLanes;
        const uint64_t offset = first * sizeof(DType);
        if (aligned && !(size % (dmaBlock / sizeof(DType))))
            sigmoidSlice<DType, true, Negative>(input + offset, output + offset, size);
        else
            sigmoidSlice<DType, false, Negative>(input + offset, output + offset, size);
        if (first + stride < count) PipeBarrier<PIPE_ALL>();
    }
}
}

extern "C" __global__ __aicore__ void bf_register(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input), count);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), count);
    constexpr uint32_t lanes = 256 / sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> values(TPosition::VECIN, 0, lanes);
    LocalTensor<bfloat16_t> result(TPosition::VECOUT, 256, lanes);
    DataCopyExtParams part{1, count * 2u, 0, 0, 0};
    DataCopyPad(values, src, part, DataCopyPadExtParams<bfloat16_t>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    logisticVector(reinterpret_cast<__ubuf__ bfloat16_t*>(values.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr()), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(dst, result, part);
}

extern "C" __global__ __aicore__ void bf_direct(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidSlice<bfloat16_t, true>(input, output, count);
}
extern "C" __global__ __aicore__ void fp_direct(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidSlice<float, true>(input, output, count);
}
extern "C" __global__ __aicore__ void bf_padded(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidSlice<bfloat16_t, false>(input, output, count);
}
extern "C" __global__ __aicore__ void fp_padded(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidSlice<float, false>(input, output, count);
}
extern "C" __global__ __aicore__ void bf_grid(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidGrid<bfloat16_t>(input, output, count);
}
extern "C" __global__ __aicore__ void fp_grid(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidGrid<float>(input, output, count);
}

extern "C" __global__ __aicore__ void bf_negative(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidGrid<bfloat16_t, true>(input, output, count);
}
extern "C" __global__ __aicore__ void fp_negative(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sigmoidGrid<float, true>(input, output, count);
}
