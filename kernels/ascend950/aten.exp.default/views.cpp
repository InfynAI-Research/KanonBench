#include "axes.h"
#include "kernel_operator.h"
#include "lib/math/sin.h"
#include "lib/math/cos.h"
using namespace AscendC;

template<HardEvent event>
__aicore__ inline void syncPipe() {
    SetFlag<event>(0);
    WaitFlag<event>(0);
}

__aicore__ inline void loadTile(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t count) {
    if (count % 8 == 0 && !(reinterpret_cast<uint64_t>(src.GetPhyAddr()) & 31U))
        DataCopy(dst, src, count);
    else DataCopyPad(dst, src, DataCopyExtParams{1, count * 4, 0, 0, 0}, DataCopyPadExtParams<float>{});
}

template<class Type>
__aicore__ inline void storeTile(GlobalTensor<Type> dst, LocalTensor<Type> src, uint32_t count) {
    uint32_t bytes = count * sizeof(Type);
    if (bytes % 32 == 0 && !(reinterpret_cast<uint64_t>(dst.GetPhyAddr()) & 31U))
        DataCopy(dst, src, count);
    else DataCopyPad(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0});
}

struct Range {
    int64_t begin, end;
    __aicore__ inline Range(int64_t count) {
        int64_t vectors = (count + 63) / 64;
        int64_t block = GetBlockIdx();
        begin = vectors * block / GetBlockNum() * 64;
        end = vectors * (block + 1) / GetBlockNum() * 64;
        if (end > count) end = count;
    }
};

struct ExpLayout {
    const int64_t* meta;
    int64_t step;
    int32_t rank;
    __aicore__ inline int64_t offset(int64_t index) const {
        if (!rank) return index * step;
        int64_t result = 0;
        for (int axis = 0; axis < rank; ++axis) {
            int64_t size = meta[2 * axis];
            result += (index % size) * meta[2 * axis + 1];
            index /= size;
        }
        return result;
    }
};

template<class In, class Out, bool Negative, bool FloatInput = false, bool Boolean = false>
__aicore__ inline void gatherExp(GM_ADDR input, GM_ADDR output, Range range, ExpLayout layout) {
    constexpr int tile = 512;
    LocalTensor<float> values(TPosition::VECIN, 0, tile);
    LocalTensor<float> result(TPosition::VECOUT, 2048, tile);
    LocalTensor<Out> converted(TPosition::VECOUT, 4096, tile);
    GlobalTensor<Out> dst;
    dst.SetGlobalBuffer((__gm__ Out*)output);
    for (int64_t pos = range.begin; pos < range.end; pos += tile) {
        uint32_t valid = range.end - pos < tile ? range.end - pos : tile;
        if constexpr (Boolean) {
            for (uint32_t lane = 0; lane < valid; ++lane) {
                const uint8_t bits = ((__gm__ uint8_t*)input)[layout.offset(pos + lane)];
                values.SetValue(lane, bits != 0 ? 1.0f : 0.0f);
            }
            syncPipe<HardEvent::S_V>();
        } else if constexpr (sizeof(Out) == 2) {
            LocalTensor<uint16_t> raw(TPosition::VECIN, 5120, tile);
            for (uint32_t lane = 0; lane < valid; ++lane) {
                const uint16_t bits = ((__gm__ uint16_t*)input)[layout.offset(pos + lane)];
                if constexpr (Negative) raw.SetValue(lane, static_cast<uint16_t>(bits ^ 0x8000U));
                else raw.SetValue(lane, bits);
            }
            syncPipe<HardEvent::S_V>();
            Cast(values, raw.ReinterpretCast<In>(), RoundMode::CAST_NONE, valid);
            if constexpr (Negative) PipeBarrier<PIPE_V>();
        } else if constexpr (Negative && FloatInput) {
            // Flip the IEEE sign in storage precision before FP32 Exp. Avoid
            // multiplying by -1, which may flush subnormals or change NaNs.
            auto raw = values.ReinterpretCast<uint32_t>();
            for (uint32_t lane = 0; lane < valid; ++lane) {
                const uint32_t bits = ((__gm__ uint32_t*)input)[layout.offset(pos + lane)];
                raw.SetValue(lane, bits ^ 0x80000000U);
            }
            syncPipe<HardEvent::S_V>();
        } else if constexpr (Negative) {
            // Integer views resolve at the source width, before conversion
            // to the floating result. Unsigned subtraction handles INT_MIN.
            for (uint32_t lane = 0; lane < valid; ++lane) {
                const In value = ((__gm__ In*)input)[layout.offset(pos + lane)];
                const In logical = static_cast<In>(uint64_t(0) - static_cast<uint64_t>(value));
                values.SetValue(lane, static_cast<float>(logical));
            }
            syncPipe<HardEvent::S_V>();
        } else {
            for (uint32_t lane = 0; lane < valid; ++lane)
                values.SetValue(lane, (float)((__gm__ In*)input)[layout.offset(pos + lane)]);
            syncPipe<HardEvent::S_V>();
        }
        AscendC::Exp(result, values, valid);
        if constexpr (sizeof(Out) == 2) {
            if constexpr (Negative) PipeBarrier<PIPE_V>();
            Cast(converted, result, RoundMode::CAST_RINT, valid);
            syncPipe<HardEvent::V_MTE3>();
            storeTile(dst[pos], converted, valid);
        } else {
            syncPipe<HardEvent::V_MTE3>();
            storeTile(dst[pos], result, valid);
        }
        syncPipe<HardEvent::MTE3_S>();
    }
}

template<bool Negative>
__aicore__ inline void complexExp(GM_ADDR input, GM_ADDR output, Range range, ExpLayout layout, int sign) {
    auto src = (__gm__ float*)input;
    auto dst = (__gm__ float*)output;
    LocalTensor<float> real(TPosition::VECIN, 0, 64), angle(TPosition::VECIN, 256, 64);
    LocalTensor<float> scale(TPosition::VECOUT, 512, 64), cosine(TPosition::VECOUT, 768, 64);
    LocalTensor<float> sine(TPosition::VECOUT, 1024, 64);
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, 1280, 32768);
    for (int64_t pos = range.begin; pos < range.end; pos += 64) {
        uint32_t valid = range.end - pos < 64 ? range.end - pos : 64;
        for (uint32_t lane = 0; lane < valid; ++lane) {
            auto idx = 2 * layout.offset(pos + lane);
            if (Negative || sign < 0) {
                // For -conj(z), negation and conjugation cancel on Im(z).
                // Toggle only the sign bits to retain signed zero exactly.
                auto bits = reinterpret_cast<__gm__ uint32_t*>(input);
                auto realBits = real.ReinterpretCast<uint32_t>();
                auto imagBits = angle.ReinterpretCast<uint32_t>();
                realBits.SetValue(lane, bits[idx] ^ (Negative ? 0x80000000U : 0U));
                const bool flipImag = Negative != (sign < 0);
                imagBits.SetValue(lane, bits[idx + 1] ^ (flipImag ? 0x80000000U : 0U));
            } else {
                real.SetValue(lane, src[idx]);
                angle.SetValue(lane, sign * src[idx + 1]);
            }
        }
        syncPipe<HardEvent::S_V>();
        AscendC::Exp(scale, real, valid);
        AscendC::Cos(cosine, angle, scratch, valid);
        AscendC::Sin(sine, angle, scratch, valid);
        syncPipe<HardEvent::V_S>();
        for (uint32_t lane = 0; lane < valid; ++lane) {
            auto phase = angle.GetValue(lane);
            dst[2 * (pos + lane)] = scale.GetValue(lane) * cosine.GetValue(lane);
            dst[2 * (pos + lane) + 1] = phase == 0 ? phase : scale.GetValue(lane) * sine.GetValue(lane);
        }
    }
}

template<bool Negative>
__aicore__ inline void dispatchView(GM_ADDR input, GM_ADDR output, Range range, ExpLayout layout,
                                     int32_t kind, int32_t sign) {
    switch (kind) {
        case 0: gatherExp<float, float, Negative, true>(input, output, range, layout); break;
        case 1: gatherExp<half, half, Negative>(input, output, range, layout); break;
        case 2: gatherExp<bfloat16_t, bfloat16_t, Negative>(input, output, range, layout); break;
        case 9: gatherExp<uint8_t, float, false, false, true>(input, output, range, layout); break;
        case 3: gatherExp<uint8_t, float, Negative>(input, output, range, layout); break;
        case 4: gatherExp<int8_t, float, Negative>(input, output, range, layout); break;
        case 5: gatherExp<int16_t, float, Negative>(input, output, range, layout); break;
        case 6: gatherExp<int32_t, float, Negative>(input, output, range, layout); break;
        case 7: gatherExp<int64_t, float, Negative>(input, output, range, layout); break;
        case 8: complexExp<Negative>(input, output, range, layout, sign); break;
    }
}

extern "C" __global__ __aicore__ void exp_view(GM_ADDR input, GM_ADDR output, int64_t count,
        ViewAxes axes, int64_t step, int32_t rank, int32_t kind, int32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Range range(count);
    ExpLayout layout{axes.fields, step, rank};
    const int32_t sign = (flags & 2) ? -1 : 1;
    if (flags & 1) dispatchView<true>(input, output, range, layout, kind, sign);
    else dispatchView<false>(input, output, range, layout, kind, sign);
}
