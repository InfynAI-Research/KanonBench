#include "kernel_operator.h"
#include "gelu_config.h"

using namespace AscendC;

__simd_vf__ inline void GeluShortRegisters(__ubuf__ bfloat16_t *input,
                                           __ubuf__ bfloat16_t *output, uint16_t vectors);

template <uint32_t Tile, int Depth>
class GeluVector {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR input, GM_ADDR output) {
        src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
        srcAddr = reinterpret_cast<uint64_t>(input);
        dstAddr = reinterpret_cast<uint64_t>(output);
        pipe.InitBuffer(inQueue, Depth, Tile * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, Depth, Tile * sizeof(bfloat16_t));
        if constexpr (Depth == 1) {
            pipe.InitBuffer(work, Tile * 4 * sizeof(float));
            pipe.InitBuffer(maskBuf, ((Tile + 255) / 256) * 32);
        }
    }

    __aicore__ inline void ConfigureStreamingInput(uint64_t total) {
        // The dense stream consumes each input word once. Leave smaller
        // inputs and all output stores on the default cache policy.
        constexpr uint64_t readBudget = 128ULL << 20;
        if (total > readBudget / sizeof(bfloat16_t)) {
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
    }

    __aicore__ inline void Load(uint64_t offset, uint32_t count) {
        auto local = inQueue.template AllocTensor<bfloat16_t>();
        if (((srcAddr + offset * 2) & 31) == 0 && (count & 15) == 0) {
            DataCopy(local, src[offset], count);
        } else {
            DataCopyExtParams params{1, count * 2, 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            DataCopyPad(local, src[offset], params, pad);
        }
        inQueue.EnQue(local);
    }

    __aicore__ inline void Compute(uint32_t count) {
        static_assert(Depth == 1);
        auto input = inQueue.template DeQue<bfloat16_t>();
        auto x = work.Get<float>();
        auto factor = x[Tile];
        auto exponent = x[2 * Tile];
        auto result = x[3 * Tile];
        auto mask = maskBuf.Get<uint8_t>();
        Cast(x, input, RoundMode::CAST_NONE, count);
        inQueue.FreeTensor(input);
        Mul(factor, x, x, count);
        Muls(factor, factor, 0.044715f, count);
        Adds(factor, factor, 1.0f, count);
        Muls(exponent, x, -1.5957691216057308f, count);
        Mul(exponent, exponent, factor, count);
        Maxs(exponent, exponent, -87.0f, count);
        Mins(exponent, exponent, 87.0f, count);
        Exp(exponent, exponent, count);
        Adds(exponent, exponent, 1.0f, count);
        Div(result, x, exponent, count);
        uint32_t maskCount = (count + 63) & ~63U;
        CompareScalar(mask, x, -10.0f, CMPMODE::LT, maskCount);
        Muls(factor, x, 0.0f, count);
        Select(exponent, mask, factor, result, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        auto output = outQueue.template AllocTensor<bfloat16_t>();
        Cast(output, exponent, RoundMode::CAST_RINT, count);
        outQueue.EnQue(output);
    }

    __aicore__ inline void ComputeRegisters(uint32_t count) {
        static_assert(Tile % 64 == 0);
        auto input = inQueue.template DeQue<bfloat16_t>();
        auto output = outQueue.template AllocTensor<bfloat16_t>();
        GeluShortRegisters(reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ bfloat16_t *>(output.GetPhyAddr()),
                           static_cast<uint16_t>((count + 63) / 64));
        inQueue.FreeTensor(input);
        outQueue.EnQue(output);
    }

    __aicore__ inline void Store(uint64_t offset, uint32_t count) {
        auto local = outQueue.template DeQue<bfloat16_t>();
        if (((dstAddr + offset * 2) & 31) == 0 && (count & 15) == 0) {
            DataCopy(dst[offset], local, count);
        } else {
            DataCopyExtParams params{1, count * 2, 0, 0, 0};
            DataCopyPad(dst[offset], local, params);
        }
        outQueue.FreeTensor(local);
    }

private:
    GlobalTensor<bfloat16_t> src, dst;
    uint64_t srcAddr, dstAddr;
    TQue<QuePosition::VECIN, Depth> inQueue;
    TQue<QuePosition::VECOUT, Depth> outQueue;
    TBuf<QuePosition::VECCALC> work, maskBuf;
};

constexpr Reg::CastTrait geluWiden = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                      Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait geluNarrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_vf__ inline void GeluShortRegisters(__ubuf__ bfloat16_t *input,
                                           __ubuf__ bfloat16_t *output, uint16_t vectors) {
    Reg::MaskReg active = Reg::CreateMask<float>();
    Reg::MaskReg negative;
    Reg::RegTensor<bfloat16_t> packedInput, packedOutput;
    Reg::RegTensor<float> values, factor, exponent, result, zeroProduct, selected;
    for (uint16_t vector = 0; vector < vectors; ++vector) {
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(packedInput, input + vector * 64);
        Reg::Cast<float, bfloat16_t, geluWiden>(values, packedInput, active);
        Reg::Mul(factor, values, values, active);
        Reg::Muls(factor, factor, 0.044715f, active);
        Reg::Adds(factor, factor, 1.0f, active);
        Reg::Muls(exponent, values, -1.5957691216057308f, active);
        Reg::Mul(exponent, exponent, factor, active);
        Reg::Maxs(exponent, exponent, -87.0f, active);
        Reg::Mins(exponent, exponent, 87.0f, active);
        Reg::Exp(exponent, exponent, active);
        Reg::Adds(exponent, exponent, 1.0f, active);
        Reg::Div(result, values, exponent, active);
        Reg::Compares<float, CMPMODE::LT>(negative, values, -10.0f, active);
        Reg::Muls(zeroProduct, values, 0.0f, active);
        Reg::Select(selected, zeroProduct, result, negative);
        Reg::Cast<bfloat16_t, float, geluNarrow>(packedOutput, selected, active);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output + vector * 64, packedOutput, active);
    }
}

template <bool MaskTail = false>
__simd_vf__ inline void GeluDenseBf16Registers(__ubuf__ bfloat16_t *input,
                                              __ubuf__ bfloat16_t *output, uint16_t vectors,
                                              uint32_t remaining = 0);

extern "C" __global__ __aicore__ void gelu_single_segment(GM_ADDR input, GM_ADDR output,
                                                         uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Leave the masked BF16 tail on the second producer only.
    if (count > geluPageWords) {
        const uint32_t firstPart = count / 256 * 128;
        if (GetBlockIdx() == 0) count = firstPart;
        else {
            input += firstPart * sizeof(bfloat16_t);
            output += firstPart * sizeof(bfloat16_t);
            count -= firstPart;
        }
    }
    constexpr uint32_t capacity = (geluShortSegment + 127) / 128 * 128;
    constexpr uint32_t ioBytes = capacity * sizeof(bfloat16_t);
    static_assert(ioBytes % 32 == 0 && 2 * ioBytes <= 203136);
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input), count);
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), count);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, capacity);
    LocalTensor<bfloat16_t> localOutput(TPosition::VECOUT, ioBytes, capacity);
    DataCopy(localInput, src, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    GeluDenseBf16Registers<true>(reinterpret_cast<__ubuf__ bfloat16_t *>(localInput.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ bfloat16_t *>(localOutput.GetPhyAddr()),
                                 static_cast<uint16_t>((count + 127) / 128), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, localOutput, count);
}

__simd_vf__ inline void GeluDenseRegisters(__ubuf__ bfloat16_t *input,
                                          __ubuf__ bfloat16_t *output, uint16_t vectors) {
    constexpr float cutoff = 3.5f;
    Reg::MaskReg active = Reg::CreateMask<float>();
    Reg::MaskReg positive, interior;
    Reg::RegTensor<bfloat16_t> packedInput, packedOutput;
    Reg::RegTensor<float> values, magnitude, delta, factor, base, signedZero, correction, result;
    for (uint16_t vector = 0; vector < vectors; ++vector) {
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(packedInput, input + vector * 64);
        Reg::Cast<float, bfloat16_t, geluWiden>(values, packedInput, active);
        Reg::Abs(magnitude, values, active);
        Reg::Compares<float, CMPMODE::LT>(interior, magnitude, cutoff, active);
        Reg::Compares<float, CMPMODE::GT>(positive, values, 0.0f, active);
        Reg::Muls(signedZero, values, 0.0f, active);
        Reg::Select(base, values, signedZero, positive);
        Reg::Adds(delta, magnitude, -cutoff, interior);
        Reg::Mul(delta, delta, delta, active);
        Reg::Mul(delta, delta, delta, active);
        Reg::Muls(factor, magnitude, 0.00046983f, active);
        Reg::Adds(factor, factor, 0.00356450f, active);
        Reg::Mul(factor, factor, magnitude, interior);
        Reg::Mul(correction, factor, delta, active);
        Reg::Sub(result, base, correction, active);
        Reg::Cast<bfloat16_t, float, geluNarrow>(packedOutput, result, active);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(output + vector * 64, packedOutput, active);
    }
}

template <bool MaskTail>
__simd_vf__ inline void GeluDenseBf16Registers(__ubuf__ bfloat16_t *input,
                                              __ubuf__ bfloat16_t *output, uint16_t vectors,
                                              uint32_t remaining) {
    const bfloat16_t zero = static_cast<bfloat16_t>(0.0f);
    const bfloat16_t cutoff = static_cast<bfloat16_t>(3.5f);
    const bfloat16_t slope = static_cast<bfloat16_t>(0.000469207763671875f);
    const bfloat16_t intercept = static_cast<bfloat16_t>(0.003570556640625f);
    Reg::MaskReg active = Reg::CreateMask<bfloat16_t>();
    Reg::MaskReg positive, interior;
    Reg::RegTensor<bfloat16_t> values, magnitude, delta, factor, base, signedZero, correction, result;
    Reg::RegTensor<uint16_t> magnitudeMask;
    Reg::RegTensor<bfloat16_t> zeros, slopes;
    Reg::Duplicate(magnitudeMask, static_cast<uint16_t>(0x7fff), active);
    Reg::Duplicate(zeros, zero, active);
    Reg::Duplicate(slopes, slope, active);
    for (uint16_t vector = 0; vector < vectors; ++vector) {
        if constexpr (MaskTail) {
            active = Reg::UpdateMask<bfloat16_t>(remaining);
        }
        Reg::LoadAlign(values, input + vector * 128);
        Reg::And(reinterpret_cast<Reg::RegTensor<uint16_t> &>(magnitude),
                 reinterpret_cast<Reg::RegTensor<uint16_t> &>(values), magnitudeMask, active);
        Reg::Compares<bfloat16_t, CMPMODE::LT>(interior, magnitude, cutoff, active);
        Reg::Compares<bfloat16_t, CMPMODE::GT>(positive, values, zero, active);
        Reg::Mul(signedZero, values, zeros, active);
        Reg::Select(base, values, signedZero, positive);
        Reg::Adds(delta, magnitude, static_cast<bfloat16_t>(-3.5f), interior);
        Reg::Mul(delta, delta, delta, active);
        Reg::Mul(delta, delta, delta, active);
        Reg::Mul(factor, magnitude, slopes, active);
        Reg::Adds(factor, factor, intercept, active);
        Reg::Mul(factor, factor, magnitude, interior);
        Reg::Mul(correction, factor, delta, active);
        Reg::Sub(result, base, correction, active);
        Reg::StoreAlign(output + vector * 128, result, active);
    }
}

extern "C" __global__ __aicore__ void gelu_contiguous_short(GM_ADDR input, GM_ADDR output,
                                                           uint32_t baseVectors,
                                                           uint32_t extraBlocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t segment = geluShortSegment;
    constexpr uint32_t ioBytes = segment * sizeof(bfloat16_t);
    static_assert(ioBytes % 32 == 0 && 2 * ioBytes <= 203136);
    // Preserve the original vector width and arithmetic of each parent.
    // Divide on a whole register boundary and assign two disjoint stripes.
    const uint32_t id = GetBlockIdx();
    const uint32_t block = id / 2;
    const uint32_t original = baseVectors + (block < extraBlocks);
    const bool paired = (original & 1u) == 0;
    const uint32_t split = paired ? original / 4 * 2 : original / 2;
    const uint32_t vectors = (id & 1u) ? original - split : split;
    const uint32_t start = block * baseVectors + (block < extraBlocks ? block : extraBlocks);
    const uint32_t offset = (start + ((id & 1u) ? split : 0)) * 64;
    const uint32_t count = vectors * 64;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + offset, count);
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + offset, count);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, segment);
    LocalTensor<bfloat16_t> localOutput(TPosition::VECOUT, ioBytes, segment);
    DataCopy(localInput, src, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto inputPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(localInput.GetPhyAddr());
    auto outputPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(localOutput.GetPhyAddr());
    if (paired) {
        GeluDenseBf16Registers(inputPtr, outputPtr, static_cast<uint16_t>(count / 128));
    } else {
        GeluDenseRegisters(inputPtr, outputPtr, static_cast<uint16_t>(vectors));
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, localOutput, count);
}

extern "C" __global__ __aicore__ void gelu_packed_short(GM_ADDR input, GM_ADDR output,
                                                       uint32_t rows, uint32_t width,
                                                       uint32_t pitch, uint32_t group) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t ioBytes = geluShortSegment * sizeof(bfloat16_t);
    static_assert(ioBytes % 32 == 0 && 2 * ioBytes <= 203136);
    uint32_t first = GetBlockIdx() * group;
    uint32_t height = rows - first < group ? rows - first : group;
    uint32_t count = height * width;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input) + first * pitch,
                        (height - 1) * pitch + width);
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output) + first * width, count);
    LocalTensor<bfloat16_t> localInput(TPosition::VECIN, 0, geluShortSegment);
    LocalTensor<bfloat16_t> localOutput(TPosition::VECOUT, ioBytes, geluShortSegment);
    DataCopyParams pack{static_cast<uint16_t>(height), static_cast<uint16_t>(width / 16),
                        static_cast<uint16_t>((pitch - width) / 16), 0};
    DataCopy(localInput, src, pack);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    GeluShortRegisters(reinterpret_cast<__ubuf__ bfloat16_t *>(localInput.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ bfloat16_t *>(localOutput.GetPhyAddr()),
                       static_cast<uint16_t>(count / 64));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst, localOutput, count);
}

extern "C" __global__ __aicore__ void gelu_short(GM_ADDR input, GM_ADDR output,
                                                uint32_t rows, uint32_t width, uint64_t pitch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t segment = KANON_TUNE_SEGMENT_N;
    TPipe pipe;
    GeluVector<segment, 1> kernel;
    kernel.Init(pipe, input, output);
    uint32_t perRow = (width + segment - 1) / segment;
    for (uint32_t id = GetBlockIdx(); id < rows * perRow; id += GetBlockNum()) {
        uint32_t row = rows == 1 ? 0 : id / perRow;
        uint32_t column = (id - row * perRow) * segment;
        uint32_t count = width - column < segment ? width - column : segment;
        kernel.Load(row * pitch + column, count);
        kernel.Compute(count);
        kernel.Store(row * width + column, count);
    }
}

extern "C" __global__ __aicore__ void gelu_stream(GM_ADDR input, GM_ADDR output, uint64_t total) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tile = 8192;
    uint64_t units = (total + 63) / 64;
    uint64_t blocks = GetBlockNum();
    uint64_t block = GetBlockIdx();
    uint64_t begin = units * block / blocks * 64;
    uint64_t end = units * (block + 1) / blocks * 64;
    end = end < total ? end : total;
    if (begin >= end) return;
    TPipe pipe;
    GeluVector<tile, 2> kernel;
    kernel.Init(pipe, input, output);
    kernel.ConfigureStreamingInput(total);
    kernel.Load(begin, end - begin < tile ? end - begin : tile);
    for (uint64_t offset = begin; offset < end; offset += tile) {
        uint64_t next = offset + tile;
        if (next < end) kernel.Load(next, end - next < tile ? end - next : tile);
        uint32_t count = end - offset < tile ? end - offset : tile;
        kernel.ComputeRegisters(count);
        kernel.Store(offset, count);
    }
}
