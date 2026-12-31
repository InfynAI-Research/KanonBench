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
    if (count % 8 == 0) DataCopy(dst, src, count);
    else DataCopyPad(dst, src, DataCopyExtParams{1, count * 4, 0, 0, 0}, DataCopyPadExtParams<float>{});
}

template<class Type>
__aicore__ inline void storeTile(GlobalTensor<Type> dst, LocalTensor<Type> src, uint32_t count) {
    uint32_t bytes = count * sizeof(Type);
    if (bytes % 32 == 0) DataCopy(dst, src, count);
    else DataCopyPad(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0});
}

template<int capacity>
__aicore__ inline void direct(GlobalTensor<float> src, GlobalTensor<float> dst, uint32_t count) {
    LocalTensor<float> input(TPosition::VECIN, 0, capacity);
    LocalTensor<float> output(TPosition::VECOUT, capacity * 4, capacity);
    loadTile(input, src, count);
    syncPipe<HardEvent::MTE2_V>();
    AscendC::Exp(output, input, count);
    syncPipe<HardEvent::V_MTE3>();
    storeTile(dst, output, count);
}

constexpr uint32_t VECTOR_ELEMENTS = 64;

__aicore__ inline void LoadFloat(LocalTensor<float> local, GlobalTensor<float> global,
                                  uint32_t count, bool aligned) {
    if (aligned && (count & 7U) == 0) {
        DataCopy(local, global, count);
    } else {
        DataCopyExtParams params{1, count * 4U, 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(local, global, params, pad);
    }
}

__aicore__ inline void StoreFloat(GlobalTensor<float> global, LocalTensor<float> local,
                                   uint32_t count, bool aligned) {
    if (aligned && (count & 7U) == 0) {
        DataCopy(global, local, count);
    } else {
        DataCopyExtParams params{1, count * 4U, 0, 0, 0};
        DataCopyPad(global, local, params);
    }
}

__simd_vf__ inline void ExpSingleVector(__ubuf__ float *destination, __ubuf__ float *source,
                                        uint32_t count) {
    MicroAPI::RegTensor<float> inputReg;
    MicroAPI::RegTensor<float> outputReg;
    MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(count);
    MicroAPI::DataCopy(inputReg, source);
    MicroAPI::Exp(outputReg, inputReg, mask);
    MicroAPI::DataCopy(destination, outputReg, mask);
}

extern "C" __global__ __aicore__ void exp_vector(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> source(TPosition::VECCALC, 0, VECTOR_ELEMENTS);
    LocalTensor<float> result(TPosition::VECCALC, VECTOR_ELEMENTS * sizeof(float), VECTOR_ELEMENTS);
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), count);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), count);
    LoadFloat(source, inputGm, count, (reinterpret_cast<uint64_t>(input) & 31U) == 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ExpSingleVector(reinterpret_cast<__ubuf__ float *>(result.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(source.GetPhyAddr()), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreFloat(outputGm, result, count, (reinterpret_cast<uint64_t>(output) & 31U) == 0);
}

extern "C" __global__ __aicore__ void exp_medium(GM_ADDR input, GM_ADDR output, uint32_t count,
                                                uint32_t baseLength, uint32_t extraBlocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t block = GetBlockIdx();
    uint32_t begin = block * baseLength + 64 * (block < extraBlocks ? block : extraBlocks);
    uint32_t length = baseLength + (block < extraBlocks ? 64 : 0);
    if (length > count - begin) length = count - begin;
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input + begin);
    dst.SetGlobalBuffer((__gm__ float*)output + begin);
    constexpr uint32_t capacity = 16384;
    if (length < capacity / 2 || length % 128 != 0) {
        direct<capacity>(src, dst, length);
        return;
    }
    LocalTensor<float> loaded(TPosition::VECIN, 0, capacity);
    LocalTensor<float> result(TPosition::VECOUT, capacity * 4, capacity);
    if (length % 256 == 0) {
        const uint32_t quarter = length / 4;
        #pragma unroll
        for (uint32_t stage = 0; stage < 4; ++stage) {
            const uint32_t offset = stage * quarter;
            DataCopy(loaded[offset], src[offset], quarter);
            SetFlag<HardEvent::MTE2_V>(stage);
        }
        #pragma unroll
        for (uint32_t stage = 0; stage < 4; ++stage) {
            const uint32_t offset = stage * quarter;
            WaitFlag<HardEvent::MTE2_V>(stage);
            AscendC::Exp(result[offset], loaded[offset], quarter);
            SetFlag<HardEvent::V_MTE3>(stage);
            WaitFlag<HardEvent::V_MTE3>(stage);
            DataCopy(dst[offset], result[offset], quarter);
        }
        return;
    }
    const uint32_t subtile = length / 2;
    DataCopy(loaded, src, subtile);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(loaded[subtile], src[subtile], subtile);
    SetFlag<HardEvent::MTE2_V>(1);

    WaitFlag<HardEvent::MTE2_V>(0);
    AscendC::Exp(result, loaded, subtile);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dst, result, subtile);

    WaitFlag<HardEvent::MTE2_V>(1);
    AscendC::Exp(result[subtile], loaded[subtile], subtile);
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    DataCopy(dst[subtile], result[subtile], subtile);
}

__simd_vf__ inline void ExpFullVectors(__ubuf__ float *destination, __ubuf__ float *source,
                                          uint16_t repeats) {
    MicroAPI::RegTensor<float> value;
    MicroAPI::RegTensor<float> result;
    uint32_t lanes = VECTOR_ELEMENTS;
    MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(lanes);
    for (uint16_t i = 0; i < repeats; ++i) {
        MicroAPI::DataCopy(value, source + i * VECTOR_ELEMENTS);
        MicroAPI::Exp(result, value, mask);
        MicroAPI::DataCopy(destination + i * VECTOR_ELEMENTS, result, mask);
    }
}

extern "C" __global__ __aicore__ void exp_medium_stream(GM_ADDR input, GM_ADDR output, uint32_t count,
                                                       uint32_t baseLength, uint32_t extraBlocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t block = GetBlockIdx();
    const uint32_t begin = block * baseLength + 64 * (block < extraBlocks ? block : extraBlocks);
    uint32_t length = baseLength + (block < extraBlocks ? 64 : 0);
    if (length > count - begin) length = count - begin;
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input + begin, length);
    dst.SetGlobalBuffer((__gm__ float*)output + begin, length);
    constexpr uint32_t segment = 9984;
    static_assert(5 * segment * sizeof(float) <= 203136);
    const uint32_t part = (length / (3 * VECTOR_ELEMENTS)) * VECTOR_ELEMENTS;
    const uint32_t last = length - 2 * part;
    if (part != 0 && last <= segment && (length & 63U) == 0 &&
        ((reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(output)) & 31U) == 0) {
        LocalTensor<float> a(TPosition::VECCALC, 0, segment);
        LocalTensor<float> b(TPosition::VECCALC, segment * sizeof(float), segment);
        LocalTensor<float> c(TPosition::VECCALC, 2 * segment * sizeof(float), segment);
        LocalTensor<float> x(TPosition::VECCALC, 3 * segment * sizeof(float), segment);
        LocalTensor<float> y(TPosition::VECCALC, 4 * segment * sizeof(float), segment);
        const uint16_t repeats = static_cast<uint16_t>(part / VECTOR_ELEMENTS);
        DataCopy(a, src, part);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(b, src[part], part);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ExpFullVectors(reinterpret_cast<__ubuf__ float *>(x.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(a.GetPhyAddr()), repeats);
        syncPipe<HardEvent::V_MTE3>();
        DataCopy(dst, x, part);
        DataCopy(c, src[2 * part], last);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        ExpFullVectors(reinterpret_cast<__ubuf__ float *>(y.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(b.GetPhyAddr()), repeats);
        syncPipe<HardEvent::V_MTE3>();
        DataCopy(dst[part], y, part);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        ExpFullVectors(reinterpret_cast<__ubuf__ float *>(c.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(c.GetPhyAddr()),
                       static_cast<uint16_t>(last / VECTOR_ELEMENTS));
        syncPipe<HardEvent::V_MTE3>();
        DataCopy(dst[2 * part], c, last);
        return;
    }
    constexpr uint32_t tile = 4096;
    constexpr uint32_t slots = 4;
    static_assert(2 * slots * tile * sizeof(float) <= 203136);
    LocalTensor<float> loaded(TPosition::VECIN, 0, slots * tile);
    LocalTensor<float> result(TPosition::VECOUT, slots * tile * sizeof(float), slots * tile);
    #pragma unroll
    for (uint32_t i = 0; i < slots; ++i) {
        const uint32_t pos = i * tile;
        if (pos < length) {
            loadTile(loaded[pos], src[pos], length - pos < tile ? length - pos : tile);
            SetFlag<HardEvent::MTE2_V>(i);
        }
    }
    #pragma unroll
    for (uint32_t stage = 0; stage < 8; ++stage) {
        const uint32_t pos = stage * tile;
        const uint32_t slot = stage % slots;
        const uint32_t local = slot * tile;
        const uint32_t next = pos + slots * tile;
        if (pos < length) {
            const uint32_t valid = length - pos < tile ? length - pos : tile;
            WaitFlag<HardEvent::MTE2_V>(slot);
            if (stage >= slots) WaitFlag<HardEvent::MTE3_V>(slot);
            AscendC::Exp(result[local], loaded[local], valid);
            SetFlag<HardEvent::V_MTE3>(slot);
            if (next < length) {
                SetFlag<HardEvent::V_MTE2>(slot);
                WaitFlag<HardEvent::V_MTE2>(slot);
                loadTile(loaded[local], src[next], length - next < tile ? length - next : tile);
                SetFlag<HardEvent::MTE2_V>(slot);
            }
            WaitFlag<HardEvent::V_MTE3>(slot);
            storeTile(dst[pos], result[local], valid);
            if (next < length) SetFlag<HardEvent::MTE3_V>(slot);
        }
    }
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

extern "C" __global__ __aicore__ void exp_stream(GM_ADDR input, GM_ADDR output, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int tile = 8192;
    Range range(count);
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer((__gm__ float*)input + range.begin);
    dst.SetGlobalBuffer((__gm__ float*)output + range.begin);
    int64_t length = range.end - range.begin;
    if (length <= tile) {
        direct<tile>(src, dst, length);
        return;
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    pipe.InitBuffer(inputs, 2, tile * 4);
    pipe.InitBuffer(outputs, 2, tile * 4);
    for (int64_t pos = 0; pos < length; pos += tile) {
        uint32_t valid = length - pos < tile ? length - pos : tile;
        auto loaded = inputs.AllocTensor<float>();
        loadTile(loaded, src[pos], valid);
        inputs.EnQue(loaded);
        auto values = inputs.DeQue<float>();
        auto result = outputs.AllocTensor<float>();
        AscendC::Exp(result, values, valid);
        outputs.EnQue(result);
        inputs.FreeTensor(values);
        auto ready = outputs.DeQue<float>();
        storeTile(dst[pos], ready, valid);
        outputs.FreeTensor(ready);
    }
}


// Aligned FP32 contiguous input. Every AIV owns one complete contiguous
// window, including a possible extra 64-element group.
extern "C" __global__ __aicore__ void exp_one_pass(
        GM_ADDR input, GM_ADDR output, uint32_t groups, uint32_t extra) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t cap = 24576;
    static_assert(2 * cap * sizeof(float) + 256 <= 203136);
    const uint32_t id = GetBlockIdx();
    const uint32_t first = (groups * id + (id < extra ? id : extra)) * VECTOR_ELEMENTS;
    const uint32_t vectors = groups + (id < extra);
    const uint32_t count = vectors * VECTOR_ELEMENTS;
    GlobalTensor<float> x, y;
    x.SetGlobalBuffer((__gm__ float*)input + first, count);
    y.SetGlobalBuffer((__gm__ float*)output + first, count);
    LocalTensor<float> tile(TPosition::VECIN, 0, cap);
    LocalTensor<float> result(TPosition::VECOUT, cap * sizeof(float) + 256, cap);
    DataCopy(tile, x, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = (__ubuf__ float*)tile.GetPhyAddr();
    auto dst = (__ubuf__ float*)result.GetPhyAddr();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ExpFullVectors(dst, src, static_cast<uint16_t>(vectors));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y, result, count);
}

// Both endpoints and the byte extent are 32-byte aligned. The input and
// output share a single UB line group, loaded before the masked store.
extern "C" __global__ __aicore__ void exp_aligned(GM_ADDR input, GM_ADDR output, uint32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    LocalTensor<float> tile(TPosition::VECCALC, 0, VECTOR_ELEMENTS);
    GlobalTensor<float> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), count);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), count);
    DataCopy(tile, x, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto p = reinterpret_cast<__ubuf__ float*>(tile.GetPhyAddr());
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ExpSingleVector(p, p, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y, tile, count);
}
