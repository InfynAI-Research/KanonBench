#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t TileBytes = 16384;

extern "C" __global__ __aicore__ void tiny_bool_not(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<uint8_t> source, result;
    source.SetGlobalBuffer(input, count);
    result.SetGlobalBuffer(output, count);
    LocalTensor<uint8_t> localIn(TPosition::VECIN, 0, 256);
    LocalTensor<uint8_t> localOut(TPosition::VECOUT, 256, 256);
    DataCopyExtParams params{1, count, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad(localIn, source, params, pad);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = reinterpret_cast<__ubuf__ uint8_t*>(localIn.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ uint8_t*>(localOut.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<uint8_t> values, zeros, ones, inverted;
        Reg::MaskReg equal;
        Reg::MaskReg valid = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(values, src);
        Reg::Duplicate<uint8_t>(zeros, uint8_t(0));
        Reg::Duplicate<uint8_t>(ones, uint8_t(1));
        Reg::Compare<uint8_t, CMPMODE::EQ>(equal, values, zeros, valid);
        Reg::Select<uint8_t>(inverted, ones, zeros, equal);
        Reg::StoreAlign(dst, inverted, valid);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(result, localOut, params);
}

__aicore__ inline void Invert(LocalTensor<uint8_t> source, LocalTensor<uint8_t> result,
                              uint32_t count) {
    auto src = reinterpret_cast<__ubuf__ uint8_t*>(source.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ uint8_t*>(result.GetPhyAddr());
    const uint16_t repeats = (count + 255) / 256;
    __VEC_SCOPE__ {
        Reg::RegTensor<uint8_t> values, zeros, ones, inverted;
        Reg::MaskReg equal;
        Reg::Duplicate<uint8_t>(zeros, uint8_t(0));
        Reg::Duplicate<uint8_t>(ones, uint8_t(1));
        uint32_t remaining = count;
        for (uint16_t chunk = 0; chunk < repeats; ++chunk) {
            Reg::MaskReg valid = Reg::UpdateMask<uint8_t>(remaining);
            Reg::LoadAlign(values, src + chunk * 256);
            Reg::Compare<uint8_t, CMPMODE::EQ>(equal, values, zeros, valid);
            Reg::Select<uint8_t>(inverted, ones, zeros, equal);
            Reg::StoreAlign(dst + chunk * 256, inverted, valid);
        }
    }
}

__aicore__ inline void ReadTile(LocalTensor<uint8_t> local, GlobalTensor<uint8_t> global,
                               uint32_t count, bool aligned) {
    if (aligned && count % 32 == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(local, global, params, pad);
    }
}

__aicore__ inline void WriteTile(GlobalTensor<uint8_t> global, LocalTensor<uint8_t> local,
                                uint32_t count, bool aligned) {
    if (aligned && count % 32 == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

extern "C" __global__ __aicore__ void bool_not(GM_ADDR input, GM_ADDR output, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t start = int64_t(GetBlockIdx()) * TileBytes;
    const int64_t step = int64_t(GetBlockNum()) * TileBytes;
    const bool inAligned = (reinterpret_cast<uint64_t>(input) & 31) == 0;
    const bool outAligned = (reinterpret_cast<uint64_t>(output) & 31) == 0;
    GlobalTensor<uint8_t> source, result;
    source.SetGlobalBuffer(input, count);
    result.SetGlobalBuffer(output, count);
    if (count - start <= step) {
        const uint32_t length = count - start < TileBytes ? count - start : TileBytes;
        LocalTensor<uint8_t> localIn(TPosition::VECIN, 0, TileBytes);
        LocalTensor<uint8_t> localOut(TPosition::VECOUT, TileBytes, TileBytes);
        ReadTile(localIn, source[start], length, inAligned);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Invert(localIn, localOut, length);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WriteTile(result[start], localOut, length, outAligned);
        return;
    }
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 2> outputs;
    pipe.InitBuffer(inputs, 2, TileBytes);
    pipe.InitBuffer(outputs, 2, TileBytes);
    for (int64_t offset = start; offset < count; offset += step) {
        const uint32_t length = count - offset < TileBytes ? count - offset : TileBytes;
        auto load = inputs.AllocTensor<uint8_t>();
        ReadTile(load, source[offset], length, inAligned);
        inputs.EnQue(load);
        auto localIn = inputs.DeQue<uint8_t>();
        auto localOut = outputs.AllocTensor<uint8_t>();
        Invert(localIn, localOut, length);
        inputs.FreeTensor(localIn);
        outputs.EnQue(localOut);
        auto store = outputs.DeQue<uint8_t>();
        WriteTile(result[offset], store, length, outAligned);
        outputs.FreeTensor(store);
    }
}

template <typename UInt>
__aicore__ inline void Complement(GM_ADDR input, GM_ADDR output, int64_t src, int64_t dst) {
    auto source = reinterpret_cast<__gm__ UInt*>(input);
    auto result = reinterpret_cast<__gm__ UInt*>(output);
    result[dst] = static_cast<UInt>(~source[src]);
}

extern "C" __global__ __aicore__ void strided_not(GM_ADDR input, GM_ADDR output, GM_ADDR metadata,
    int64_t count, int64_t width, int64_t rank, int64_t inner, int64_t innerStride,
    int64_t outerStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    const int64_t span = (count - 1) / GetBlockNum() + 1;
    const int64_t begin = span * GetBlockIdx();
    const int64_t end = begin + span < count ? begin + span : count;
    for (int64_t index = begin; index < end; ++index) {
        int64_t src = index;
        int64_t dst = index;
        if (rank > 2) {
            int64_t remaining = index;
            src = 0;
            dst = 0;
            for (int64_t axis = rank - 1; axis >= 0; --axis) {
                const int64_t size = meta[3 * axis];
                const int64_t coord = remaining % size;
                remaining /= size;
                src += coord * meta[3 * axis + 1];
                dst += coord * meta[3 * axis + 2];
            }
        } else if (rank) {
            src = (index / inner) * outerStride + (index % inner) * innerStride;
        }
        switch (width) {
            case 0: output[dst] = input[src] == 0; break;
            case 1: Complement<uint8_t>(input, output, src, dst); break;
            case 2: Complement<uint16_t>(input, output, src, dst); break;
            case 4: Complement<uint32_t>(input, output, src, dst); break;
            case 8: Complement<uint64_t>(input, output, src, dst); break;
        }
    }
}
