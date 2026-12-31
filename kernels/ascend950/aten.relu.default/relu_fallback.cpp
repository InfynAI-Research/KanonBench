#include "kernel_operator.h"
#include "relu_types.h"

using namespace AscendC;

namespace {
struct ReluLayout {
    uint32_t rank;
    int64_t local[12];
    __gm__ int64_t* metadata;

    __aicore__ inline int64_t Get(uint32_t index) const
    {
        return rank <= 4 ? local[index] : metadata[index];
    }

    __aicore__ inline void Offsets(int64_t index, int64_t& source, int64_t& target) const
    {
        if (rank == 0) {
            source = index;
            target = index;
            return;
        }
        source = 0;
        target = 0;
        for (uint32_t axis = rank; axis > 0; --axis) {
            const uint32_t base = 3 * (axis - 1);
            const int64_t size = Get(base);
            const int64_t coordinate = index % size;
            index /= size;
            source += coordinate * Get(base + 1);
            target += coordinate * Get(base + 2);
        }
    }
};

template <typename Value>
__aicore__ inline Value Positive(Value value)
{
    return value < static_cast<Value>(0) ? static_cast<Value>(0) : value;
}

template <>
__aicore__ inline bfloat16_t Positive(bfloat16_t value)
{
    return ToFloat(value) < 0.0f ? ToBfloat16(0.0f) : value;
}

template <typename Value>
__aicore__ inline void Apply(GM_ADDR input, GM_ADDR output, int64_t total, const ReluLayout& layout)
{
    auto source = reinterpret_cast<__gm__ Value*>(input);
    auto target = reinterpret_cast<__gm__ Value*>(output);
    const int64_t blocks = GetBlockNum();
    const int64_t chunk = ((total - 1) / (blocks * 256) + 1) * 256;
    const int64_t start = chunk * GetBlockIdx();
    const int64_t end = start + chunk < total ? start + chunk : total;
    for (int64_t index = start; index < end; ++index) {
        int64_t sourceOffset;
        int64_t targetOffset;
        layout.Offsets(index, sourceOffset, targetOffset);
        target[targetOffset] = Positive<Value>(source[sourceOffset]);
    }
}

__aicore__ inline void ApplyDouble(GM_ADDR input, GM_ADDR output, int64_t total,
                                   const ReluLayout& layout)
{
    constexpr uint32_t capacity = 256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> valuesBuffer, zerosBuffer, maskBuffer;
    pipe.InitBuffer(valuesBuffer, capacity * sizeof(double));
    pipe.InitBuffer(zerosBuffer, capacity * sizeof(double));
    pipe.InitBuffer(maskBuffer, capacity / 8);
    auto values = valuesBuffer.Get<double>();
    auto zeros = zerosBuffer.Get<double>();
    auto mask = maskBuffer.Get<uint8_t>();
    auto source = reinterpret_cast<__gm__ double*>(input);
    auto target = reinterpret_cast<__gm__ double*>(output);
    const int64_t chunk = ((total - 1) / (GetBlockNum() * 256) + 1) * 256;
    const int64_t start = chunk * GetBlockIdx();
    const int64_t end = start + chunk < total ? start + chunk : total;
    const auto ready = pipe.FetchEventID(HardEvent::S_V);
    const auto done = pipe.FetchEventID(HardEvent::V_S);
    for (int64_t offset = start; offset < end; offset += capacity) {
        const uint32_t count = end - offset < capacity ? end - offset : capacity;
        for (uint32_t lane = 0; lane < count; ++lane) {
            int64_t sourceOffset, targetOffset;
            layout.Offsets(offset + lane, sourceOffset, targetOffset);
            values.SetValue(lane, source[sourceOffset]);
            zeros.SetValue(lane, 0.0);
        }
        SetFlag<HardEvent::S_V>(ready);
        WaitFlag<HardEvent::S_V>(ready);
        Compare(mask, values, zeros, CMPMODE::LT, count);
        SetFlag<HardEvent::V_S>(done);
        WaitFlag<HardEvent::V_S>(done);
        for (uint32_t lane = 0; lane < count; ++lane) {
            int64_t sourceOffset, targetOffset;
            layout.Offsets(offset + lane, sourceOffset, targetOffset);
            const bool negative = (mask.GetValue(lane / 8) >> (lane % 8)) & 1;
            target[targetOffset] = negative ? 0.0 : values.GetValue(lane);
        }
    }
}
}

extern "C" __global__ __aicore__ void relu_fallback(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t total, uint32_t type, uint32_t rank,
    int64_t size0, int64_t in0, int64_t out0, int64_t size1, int64_t in1, int64_t out1,
    int64_t size2, int64_t in2, int64_t out2, int64_t size3, int64_t in3, int64_t out3)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const ReluLayout layout{rank, {size0, in0, out0, size1, in1, out1, size2, in2, out2,
                               size3, in3, out3}, reinterpret_cast<__gm__ int64_t*>(metadata)};
    switch (type) {
        case ReluBF16: Apply<bfloat16_t>(input, output, total, layout); break;
        case ReluHalf: Apply<half>(input, output, total, layout); break;
        case ReluFloat: Apply<float>(input, output, total, layout); break;
        case ReluDouble: ApplyDouble(input, output, total, layout); break;
        case ReluByte: Apply<uint8_t>(input, output, total, layout); break;
        case ReluChar: Apply<int8_t>(input, output, total, layout); break;
        case ReluShort: Apply<int16_t>(input, output, total, layout); break;
        case ReluInt: Apply<int32_t>(input, output, total, layout); break;
        case ReluLong: Apply<int64_t>(input, output, total, layout); break;
        case ReluUInt16: Apply<uint16_t>(input, output, total, layout); break;
        case ReluUInt32: Apply<uint32_t>(input, output, total, layout); break;
        case ReluUInt64: Apply<uint64_t>(input, output, total, layout); break;
    }
    // Write back scalar stores. DMA-only paths do not need a cache clean.
    GlobalTensor<uint8_t> written;
    written.SetGlobalBuffer(output);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(written);
}
