#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t vectorLanes = 256 / sizeof(float);
constexpr uint32_t tileLanes = 64 * vectorLanes;
constexpr uint32_t dmaBlock = 32;
constexpr uint32_t maxCores = 56;
constexpr Reg::CastTrait expand = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait roundBf = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The operation stays in FP32 from the first widening conversion to the
// final store. Each lane gets the same compensated expression and threshold.
template<class Elem>
__simd_vf__ inline void SoftplusVectors(__ubuf__ Elem* src, __ubuf__ Elem* dst,
                                        uint32_t size, uint16_t groups, float beta,
                                        float inverseBeta, float threshold) {
    Reg::RegTensor<float> x, z, zero, neg, e, sum, residual, value, positive;
    Reg::RegTensor<bfloat16_t> packed;
    Reg::MaskReg aboveZero, linear;
    Reg::Duplicate<float>(zero, 0.0f);
    uint32_t remaining = size;
    for (uint16_t group = 0; group < groups; ++group) {
        const uint32_t pos = group * vectorLanes;
        auto active = Reg::UpdateMask<float>(remaining);
        if constexpr (sizeof(Elem) == sizeof(float)) {
            Reg::LoadAlign(x, src + pos);
        } else {
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(packed, src + pos);
            Reg::Cast<float, bfloat16_t, expand>(x, packed, active);
        }
        Reg::Muls(z, x, beta, active);
        Reg::Compares<float, CMPMODE::GT>(aboveZero, z, 0.0f, active);
        Reg::Compares<float, CMPMODE::GT>(linear, z, threshold, active);
        Reg::Muls(neg, z, -1.0f, active);
        Reg::Select(e, neg, z, aboveZero);
        Reg::Select(positive, z, zero, aboveZero);
        Reg::Exp(e, e, active);
        Reg::Adds(sum, e, 1.0f, active);
        // Recover the low-order bits lost while adding one, including
        // the case where a small exponential rounded the sum to one.
        Reg::Adds(residual, sum, -1.0f, active);
        Reg::Sub(residual, e, residual, active);
        Reg::Div(residual, residual, sum, active);
        Reg::Log<float, Reg::MaskMergeMode::ZEROING>(value, sum, active);
        Reg::Add(value, value, residual, active);
        Reg::Add(value, value, positive, active);
        Reg::Muls(value, value, inverseBeta, active);
        Reg::Select(value, x, value, linear);
        if constexpr (sizeof(Elem) == sizeof(float)) {
            Reg::StoreAlign(dst + pos, value, active);
        } else {
            Reg::Cast<bfloat16_t, float, roundBf>(packed, value, active);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + pos, packed, active);
        }
    }
}

template<class Elem, bool Aligned>
__aicore__ inline void TransformTile(GM_ADDR input, GM_ADDR output, uint32_t size,
                                     float beta, float threshold) {
    constexpr uint32_t bytes = tileLanes * sizeof(Elem);
    static_assert(2 * bytes <= 203136);
    LocalTensor<Elem> loaded(TPosition::VECIN, 0, tileLanes);
    LocalTensor<Elem> result(TPosition::VECOUT, bytes, tileLanes);
    GlobalTensor<Elem> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ Elem*>(input), size);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ Elem*>(output), size);
    DataCopyExtParams copy{1, size * static_cast<uint32_t>(sizeof(Elem)), 0, 0, 0};
    if constexpr (Aligned) {
        DataCopy(loaded, x, size);
    } else {
        DataCopyPadExtParams<Elem> pad{};
        DataCopyPad(loaded, x, copy, pad);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint16_t groups = (size + vectorLanes - 1) / vectorLanes;
    SoftplusVectors<Elem>(reinterpret_cast<__ubuf__ Elem*>(loaded.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ Elem*>(result.GetPhyAddr()),
                          size, groups, beta, 1.0f / beta, threshold);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (Aligned) DataCopy(y, result, size);
    else DataCopyPad(y, result, copy);
}

template<class Elem>
__aicore__ inline void TransformGrid(GM_ADDR input, GM_ADDR output, uint32_t length,
                                     float beta, float threshold) {
    const bool aligned = !((reinterpret_cast<uint64_t>(input) |
                            reinterpret_cast<uint64_t>(output)) & (dmaBlock - 1));
    const uint64_t stride = uint64_t(GetBlockNum()) * tileLanes;
    for (uint64_t first = uint64_t(GetBlockIdx()) * tileLanes; first < length; first += stride) {
        const uint32_t remain = static_cast<uint32_t>(length - first);
        const uint32_t size = remain < tileLanes ? remain : tileLanes;
        const uint64_t offset = first * sizeof(Elem);
        if (aligned && !(size % (dmaBlock / sizeof(Elem))))
            TransformTile<Elem, true>(input + offset, output + offset, size, beta, threshold);
        else
            TransformTile<Elem, false>(input + offset, output + offset, size, beta, threshold);
        if (first + stride < length) PipeBarrier<PIPE_ALL>();
    }
}
}

extern "C" __global__ __aicore__ void tile_fp_direct(GM_ADDR input, GM_ADDR output,
                                                      uint32_t length, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TransformTile<float, true>(input, output, length, beta, threshold);
}
extern "C" __global__ __aicore__ void tile_bf_direct(GM_ADDR input, GM_ADDR output,
                                                      uint32_t length, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TransformTile<bfloat16_t, true>(input, output, length, beta, threshold);
}
extern "C" __global__ __aicore__ void tile_dynamic(GM_ADDR input, GM_ADDR output,
                                                   uint32_t length, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TransformGrid<float>(input, output, length, beta, threshold);
}
extern "C" __global__ __aicore__ void tile_bf(GM_ADDR input, GM_ADDR output,
                                              uint32_t length, float beta, float threshold) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TransformGrid<bfloat16_t>(input, output, length, beta, threshold);
}

extern "C" void launch_tiles(void* stream, uint8_t* input, uint8_t* output, uint32_t length, uint32_t bf, float beta, float threshold) {
    if (!length) return;
    const uint32_t elementsPerBlock = dmaBlock / (bf ? 2U : 4U);
    const bool direct = !(length % elementsPerBlock) &&
        !((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & (dmaBlock - 1));
    if (length <= tileLanes && direct) {
        if (bf) tile_bf_direct<<<1, nullptr, stream>>>(input, output, length, beta, threshold);
        else tile_fp_direct<<<1, nullptr, stream>>>(input, output, length, beta, threshold);
        return;
    }
    const uint32_t tiles = 1 + (length - 1) / tileLanes;
    const uint32_t blocks = tiles < maxCores ? tiles : maxCores;
    if (bf) tile_bf<<<blocks, nullptr, stream>>>(input, output, length, beta, threshold);
    else tile_dynamic<<<blocks, nullptr, stream>>>(input, output, length, beta, threshold);
}
