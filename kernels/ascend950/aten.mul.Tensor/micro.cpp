#include "row_quads.h"
#include "kernel_operator.h"
#include "vector_io.h"

namespace {
constexpr uint32_t tileSize = 4096;
    constexpr Reg::CastTrait ScaleWiden = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                      Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    constexpr Reg::CastTrait ScaleNarrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

enum class Factor { Host, Dense, Repeated, Strided };

template <typename Elem>
__aicore__ inline void gatherRows(LocalTensor<Elem> packed, GlobalTensor<Elem> source,
                                  LocalTensor<Elem> scratch, LocalTensor<int32_t> indices,
                                  uint32_t count, uint32_t width, int64_t pitch, uint32_t step) {
    constexpr uint32_t alignment = 32 / sizeof(Elem);
    uint32_t capacity = (tileSize - 1) / step + 1;
    uint32_t chunk = width <= capacity ? width : capacity / alignment * alignment;
    CreateVecIndex(indices, int32_t(0), chunk);
    PipeBarrier<PIPE_V>();
    Muls(indices, indices, static_cast<int32_t>(step * sizeof(Elem)), chunk);
    PipeBarrier<PIPE_V>();
    auto offsets = indices.ReinterpretCast<uint32_t>();
    uint32_t rows = count / width;
    uint32_t span = (chunk - 1) * step + 1;
    uint32_t padded = (span + alignment - 1) / alignment * alignment;
    if (chunk == width && pitch >= span && rows * padded <= tileSize) {
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(span * sizeof(Elem)),
                                 (pitch - span) * static_cast<int64_t>(sizeof(Elem)), 0, 0};
        DataCopyPad(scratch, source, params, DataCopyPadExtParams<Elem>{});
        synchronizeTile<HardEvent::MTE2_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            Gather(packed[row * width], scratch[row * padded], offsets, 0, width);
        }
    } else {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = 0; col < width; col += chunk) {
                uint32_t valid = width - col < chunk ? width - col : chunk;
                loadTile(scratch, source[row * pitch + static_cast<int64_t>(col) * step], (valid - 1) * step + 1);
                synchronizeTile<HardEvent::MTE2_V>();
                Gather(packed[row * width + col], scratch, offsets, 0, valid);
                synchronizeTile<HardEvent::V_MTE2>();
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

template <typename Elem, Factor Mode>
__aicore__ inline void micro(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count,
                            float scalar = 0, uint32_t width = 0, int64_t pitch = 0, uint32_t step = 1) {
    constexpr bool widen = sizeof(Elem) == 2;
    constexpr bool vectorFactor = Mode == Factor::Dense || Mode == Factor::Repeated || Mode == Factor::Strided;
    constexpr bool repeated = Mode == Factor::Repeated || Mode == Factor::Strided;
    constexpr uint32_t bytes = tileSize * sizeof(Elem);
    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuffer, factorBuffer, wideInput, wideFactor, scratchBuffer, indexBuffer;
    pipe.InitBuffer(inputBuffer, bytes);
    auto input = inputBuffer.Get<Elem>();
    auto source = globalView<Elem>(left);
    auto output = globalView<Elem>(result);
    if constexpr (Mode != Factor::Strided) {
        loadTile(input, source, count);
    }
    uint32_t factorCount = repeated ? width : count;
    if constexpr (vectorFactor) {
        pipe.InitBuffer(factorBuffer, bytes);
        loadTile(factorBuffer.Get<Elem>(), globalView<Elem>(right), factorCount);
    }
    if constexpr (Mode == Factor::Strided) {
        pipe.InitBuffer(scratchBuffer, bytes);
        pipe.InitBuffer(indexBuffer, tileSize * sizeof(int32_t));
        gatherRows(input, source, scratchBuffer.Get<Elem>(), indexBuffer.Get<int32_t>(), count, width, pitch, step);
    } else {
        synchronizeTile<HardEvent::MTE2_V>();
    }
    LocalTensor<float> values;
    LocalTensor<float> factors;
    if constexpr (widen) {
        pipe.InitBuffer(wideInput, tileSize * sizeof(float));
        values = wideInput.Get<float>();
        Cast(values, input, RoundMode::CAST_NONE, count);
        if constexpr (vectorFactor) {
            pipe.InitBuffer(wideFactor, tileSize * sizeof(float));
            factors = wideFactor.Get<float>();
            Cast(factors, factorBuffer.Get<Elem>(), RoundMode::CAST_NONE, factorCount);
        }
        PipeBarrier<PIPE_V>();
    } else {
        values = input;
        if constexpr (vectorFactor) factors = factorBuffer.Get<float>();
    }
    if constexpr (repeated) {
        for (uint32_t base = 0; base < count; base += width) {
            Mul(values[base], values[base], factors, width);
        }
    } else if constexpr (Mode == Factor::Dense) {
        Mul(values, values, factors, count);
    } else {
        Muls(values, values, scalar, count);
    }
    if constexpr (widen) {
        PipeBarrier<PIPE_V>();
        Cast(input, values, RoundMode::CAST_RINT, count);
    }
    synchronizeTile<HardEvent::V_MTE3>();
    storeTile(output, input, count);
}
}

extern "C" __global__ __aicore__ void mul_device_f32(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> a(TPosition::VECIN, 0, tileSize);
    LocalTensor<float> b(TPosition::VECIN, tileSize * 4, 64);
    LocalTensor<float> out(TPosition::VECOUT, tileSize * 4 + 256, tileSize);
    DataCopyPad(b, globalView<float>(right), DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{});
    loadTile(a, globalView<float>(left), count);
    synchronizeTile<HardEvent::MTE2_V>();
    auto xp = (__ubuf__ float*)a.GetPhyAddr();
    auto fp = (__ubuf__ float*)b.GetPhyAddr();
    auto yp = (__ubuf__ float*)out.GetPhyAddr();
    const uint16_t vectors = (count + 63) / 64;
    __VEC_SCOPE__ {
        Reg::RegTensor<float> v, f, r;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(f, fp);
        uint32_t remaining = count;
        for (uint16_t j = 0; j < vectors; ++j) {
            auto active = Reg::UpdateMask<float>(remaining);
            Reg::LoadAlign(v, xp + j * 64);
            Reg::Mul(r, v, f, active);
            Reg::StoreAlign(yp + j * 64, r, active);
        }
    }
    synchronizeTile<HardEvent::V_MTE3>();
    storeTile(globalView<float>(result), out, count);
}

extern "C" __global__ __aicore__ void mul_host_f32(GM_ADDR left, GM_ADDR result, uint32_t count, float scalar) {
    micro<float, Factor::Host>(left, left, result, count, scalar);
}

extern "C" __global__ __aicore__ void mul_dense_f32(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count) {
    micro<float, Factor::Dense>(left, right, result, count);
}

extern "C" __global__ __aicore__ void mul_dense_bf16(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count) {
    micro<bfloat16_t, Factor::Dense>(left, right, result, count);
}

template <bool Device>
__aicore__ inline void scaleBf16(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count, float scalar) {
    LocalTensor<bfloat16_t> a(TPosition::VECIN, 0, tileSize);
    LocalTensor<bfloat16_t> b(TPosition::VECOUT, 2 * tileSize, tileSize);
    LocalTensor<bfloat16_t> srcFactor(TPosition::VECIN, 4 * tileSize, 128);
    if constexpr (Device) {
        DataCopyPad(srcFactor, globalView<bfloat16_t>(right),
            DataCopyExtParams{1, 2, 0, 0, 0}, DataCopyPadExtParams<bfloat16_t>{});
    }
    loadTile(a, globalView<bfloat16_t>(left), count);
    synchronizeTile<HardEvent::MTE2_V>();
    auto fp = (__ubuf__ bfloat16_t*)srcFactor.GetPhyAddr();
    auto x = reinterpret_cast<__ubuf__ bfloat16_t*>(a.GetPhyAddr());
    auto y = reinterpret_cast<__ubuf__ bfloat16_t*>(b.GetPhyAddr());
    const uint16_t n = (count + 63) / 64;
    __VEC_SCOPE__ {
        uint32_t rem = count;
        Reg::RegTensor<bfloat16_t> src, dst;
        Reg::RegTensor<float> wide, multiplier;
        if constexpr (Device) {
            Reg::RegTensor<bfloat16_t> packed;
            auto valid = Reg::CreateMask<float>();
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(packed, fp);
            Reg::Cast<float, bfloat16_t, ScaleWiden>(multiplier, packed, valid);
        }
        for (uint16_t i = 0; i < n; ++i) {
            auto mask = Reg::UpdateMask<float>(rem);
            Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(src, x + i * 64);
            Reg::Cast<float, bfloat16_t, ScaleWiden>(wide, src, mask);
            if constexpr (Device) Reg::Mul(wide, wide, multiplier, mask);
            else Reg::Muls(wide, wide, scalar, mask);
            Reg::Cast<bfloat16_t, float, ScaleNarrow>(dst, wide, mask);
            Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(y + i * 64, dst, mask);
        }
    }
    synchronizeTile<HardEvent::V_MTE3>();
    storeTile(globalView<bfloat16_t>(result), b, count);
}

extern "C" __global__ __aicore__ void mul_host_bf16(GM_ADDR left, GM_ADDR result, uint32_t count, float scalar) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    scaleBf16<false>(left, left, result, count, scalar);
}

extern "C" __global__ __aicore__ void mul_device_bf16(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    scaleBf16<true>(left, right, result, count, 0.0f);
}

extern "C" __global__ __aicore__ void mul_repeat_bf16(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count, uint32_t width) {
    micro<bfloat16_t, Factor::Repeated>(left, right, result, count, 0, width);
}

extern "C" __global__ __aicore__ void mul_repeat_f32(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count, uint32_t width) {
    micro<float, Factor::Repeated>(left, right, result, count, 0, width);
}

extern "C" __global__ __aicore__ void mul_stride_bf16(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count, uint32_t width, int64_t pitch, uint32_t step) {
    micro<bfloat16_t, Factor::Strided>(left, right, result, count, 0, width, pitch, step);
}

extern "C" __global__ __aicore__ void mul_stride_f32(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count, uint32_t width, int64_t pitch, uint32_t step) {
    micro<float, Factor::Strided>(left, right, result, count, 0, width, pitch, step);
}

namespace {
template<bool GatherInput>
__aicore__ inline void packedRows(GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t count,
                                   uint32_t width, int64_t pitch, uint32_t step) {
    LocalTensor<bfloat16_t> a(TPosition::VECIN, 0, tileSize);
    LocalTensor<bfloat16_t> b(TPosition::VECIN, tileSize * 2, tileSize);
    LocalTensor<bfloat16_t> out(TPosition::VECOUT, tileSize * 4, tileSize);
    LocalTensor<bfloat16_t> storage(TPosition::VECIN, tileSize * 6, 4 * tileSize);
    LocalTensor<int32_t> offsets(TPosition::VECCALC, tileSize * 14, tileSize);
    const uint32_t rows = count / width;
    // A zero source pitch broadcasts the factor row. The destination advances by one row.
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf_align_v2((__ubuf__ uint16_t*)b.GetPhyAddr(), (__gm__ uint16_t*)right,
            0, rows, width * 2, 0, 0, false, 0, 0, width * 2);
        if constexpr (GatherInput) {
            const uint32_t span = 1 + (width - 1) * step;
            copy_gm_to_ubuf_align_v2((__ubuf__ uint16_t*)storage.GetPhyAddr(), (__gm__ uint16_t*)left,
                0, rows, span * 2, 0, 0, false, 0, pitch * 2, step * width * 2);
        } else {
            copy_gm_to_ubuf_align_v2((__ubuf__ uint16_t*)a.GetPhyAddr(), (__gm__ uint16_t*)left,
                0, 1, count * 2, 0, 0, false, 0, count * 2, count * 2);
        }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    if constexpr (GatherInput) {
        CreateVecIndex(offsets, int32_t(0), count);
        PipeBarrier<PIPE_V>();
        Muls(offsets, offsets, static_cast<int32_t>(step * 2), count);
        PipeBarrier<PIPE_V>();
    }
    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (GatherInput) {
        Gather(a, storage, offsets.ReinterpretCast<uint32_t>(), 0, count);
        PipeBarrier<PIPE_V>();
    }
    Mul(out, a, b, count);
    synchronizeTile<HardEvent::V_MTE3>();
    storeTile(globalView<bfloat16_t>(result), out, count);
}
}

extern "C" __global__ __aicore__ void mul_bf_rows(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t count, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    packedRows<false>(x, y, z, count, width, 0, 1);
}

extern "C" __global__ __aicore__ void mul_bf_gather(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t count,
                                                  uint32_t width, int64_t pitch, uint32_t step) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    packedRows<true>(x, y, z, count, width, pitch, step);
}

// Load the factor row once and reuse vector lanes over the whole matrix.
extern "C" __global__ __aicore__ void mul_factor(GM_ADDR lhs,GM_ADDR rhs,GM_ADDR dst,
                                                uint32_t count,uint32_t width,uint32_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<bfloat16_t> x(TPosition::VECIN,0,tileSize);
    LocalTensor<bfloat16_t> y(TPosition::VECIN,2*tileSize,tileSize);
    LocalTensor<bfloat16_t> result(TPosition::VECOUT,4*tileSize,tileSize);
    DataCopy(y,globalView<bfloat16_t>(rhs),width);
    DataCopy(x,globalView<bfloat16_t>(lhs),count);
    synchronizeTile<HardEvent::MTE2_V>();
    auto src = (__ubuf__ bfloat16_t*)x.GetPhyAddr();
    auto factors = (__ubuf__ bfloat16_t*)y.GetPhyAddr();
    auto out = (__ubuf__ bfloat16_t*)result.GetPhyAddr();
    const uint16_t n=rows;
    const uint16_t blocks=width/128;
    __VEC_SCOPE__ {
        Reg::RegTensor<bfloat16_t> a,b,c;
        auto mask=Reg::CreateMask<bfloat16_t>();
        for(uint16_t col=0;col<blocks;++col) {
            Reg::LoadAlign(b,factors+col*128);
            for(uint16_t i=0;i<n;++i) {
                const uint32_t at=i*width+col*128;
                Reg::LoadAlign(a,src+at);
                Reg::Mul(c,a,b,mask);
                Reg::StoreAlign(out+at,c,mask);
            }
        }
    }
    synchronizeTile<HardEvent::V_MTE3>();
    DataCopy(globalView<bfloat16_t>(dst),result,count);
}

// A complete range of aligned row groups fits in private UB on each AIV.
// Read the factor span once. The next MTE2 transfer shares the same fence.
extern "C" __global__ __aicore__ void mul_window(
    GM_ADDR left, GM_ADDR right, GM_ADDR result, uint32_t groups,
    uint32_t extras, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t capacity = 24576;
    constexpr uint32_t maxRows = capacity / 128;
    constexpr uint32_t bytes = capacity * sizeof(float);
    static_assert(2 * bytes + 512 + maxRows * sizeof(float) <= 203136);
    LocalTensor<float> in(TPosition::VECIN, 0, capacity);
    LocalTensor<float> out(TPosition::VECOUT, bytes + 256, capacity);
    LocalTensor<float> factor(TPosition::VECIN, 2 * bytes + 512, maxRows);
    const uint32_t core = GetBlockIdx();
    const uint32_t first = 8 * (groups * core + (core < extras ? core : extras));
    const uint32_t rows = 8 * (groups + (core < extras));
    const uint32_t begin = first * width;
    const uint32_t size = rows * width;
    auto src = globalView<float>(left);
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(factor, globalView<float>(right)[first], rows);
    DataCopy(in, src[begin], size);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    scaleRowQuads(out, in, factor, 0, rows, width);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(globalView<float>(result)[begin], out, size);
}
