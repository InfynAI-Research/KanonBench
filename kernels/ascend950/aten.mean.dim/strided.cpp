#include "kernel_operator.h"
#include "simt_api/cpp/kernel_simt_intf.h"
#include "mean_types.h"

using namespace AscendC;

namespace {
struct MeanLayout {
    __gm__ int64_t* metadata;
    int64_t direct[8];
    int32_t dimensions;
    int32_t kept;

    __simt_callee__ inline int64_t Offset(int64_t index, int32_t begin, int32_t end) const
    {
        int64_t offset = 0;
        for (int32_t axis = begin; axis < end; ++axis) {
            int64_t size = dimensions > 4 ? metadata[2 * axis] : direct[2 * axis];
            int64_t stride = dimensions > 4 ? metadata[2 * axis + 1] : direct[2 * axis + 1];
            offset += (index % size) * stride;
            index /= size;
        }
        return offset;
    }
};

template <typename Acc>
__simt_callee__ inline Acc Read(GM_ADDR source, int32_t type, int64_t offset)
{
    switch (type) {
        case MEAN_BOOL:
        case MEAN_U8: return reinterpret_cast<__gm__ uint8_t*>(source)[offset];
        case MEAN_I8: return reinterpret_cast<__gm__ int8_t*>(source)[offset];
        case MEAN_I16: return reinterpret_cast<__gm__ int16_t*>(source)[offset];
        case MEAN_I32: return reinterpret_cast<__gm__ int32_t*>(source)[offset];
        case MEAN_I64: return reinterpret_cast<__gm__ int64_t*>(source)[offset];
        case MEAN_U16: return reinterpret_cast<__gm__ uint16_t*>(source)[offset];
        case MEAN_U32: return reinterpret_cast<__gm__ uint32_t*>(source)[offset];
        case MEAN_U64: return reinterpret_cast<__gm__ uint64_t*>(source)[offset];
        case MEAN_C16:
        case MEAN_F16: return static_cast<float>(reinterpret_cast<__gm__ half*>(source)[offset]);
        case MEAN_BF16: return static_cast<float>(reinterpret_cast<__gm__ bfloat16_t*>(source)[offset]);
        default: return reinterpret_cast<__gm__ float*>(source)[offset];
    }
}

template <typename Acc>
__simt_callee__ inline void Store(GM_ADDR destination, int32_t type, int64_t offset, Acc value)
{
    switch (type) {
        case MEAN_C16:
        case MEAN_F16:
            reinterpret_cast<__gm__ half*>(destination)[offset] = static_cast<half>(static_cast<float>(value));
            break;
        case MEAN_BF16:
            reinterpret_cast<__gm__ bfloat16_t*>(destination)[offset] = static_cast<bfloat16_t>(static_cast<float>(value));
            break;
        default:
            reinterpret_cast<__gm__ float*>(destination)[offset] = static_cast<float>(value);
    }
}

template <typename Acc>
__simt_callee__ inline void Compute(GM_ADDR source, GM_ADDR destination, const MeanLayout& layout,
                               int64_t count, int64_t domain, int32_t inputType, int32_t outputType, int32_t flags)
{
    bool complexInput = inputType >= MEAN_C16 && inputType <= MEAN_C64;
    bool complexOutput = outputType >= MEAN_C16 && outputType <= MEAN_C64;
    int64_t step = static_cast<int64_t>(Simt::GetBlockNum()) * Simt::GetThreadNum<>();
    int64_t first = static_cast<int64_t>(Simt::GetBlockIdx()) * Simt::GetThreadNum<>() + Simt::GetThreadIdx<>();
    for (int64_t row = first; row < count; row += step) {
            int64_t base = layout.Offset(row, 0, layout.kept);
            Acc real = 0;
            Acc imaginary = 0;
            for (int64_t index = 0; index < domain; ++index) {
                int64_t offset = base + layout.Offset(index, layout.kept, layout.dimensions);
                if (complexInput) offset *= 2;
                Acc value = Read<Acc>(source, inputType, offset);
                if (outputType == MEAN_F16 || outputType == MEAN_C16) {
                    value = static_cast<float>(static_cast<half>(static_cast<float>(value)));
                } else if (outputType == MEAN_BF16) {
                    value = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(value)));
                }
                real += value;
                if (complexInput && complexOutput) {
                    Acc part = Read<Acc>(source, inputType, offset + 1);
                    if (outputType == MEAN_C16) part = static_cast<float>(static_cast<half>(static_cast<float>(part)));
                    imaginary += part;
                }
            }
            if (flags & 1) imaginary = -imaginary;
            if (flags & 2) {
                real = -real;
                imaginary = -imaginary;
            }
            Acc divisor = static_cast<Acc>(domain);
            Acc nanValue = static_cast<Acc>(__builtin_nanf(""));
            Store(destination, outputType, complexOutput ? row * 2 : row, domain ? real / divisor : nanValue);
            if (complexOutput) Store(destination, outputType, row * 2 + 1, domain ? imaginary / divisor : nanValue);
    }
}

__simt_vf__ inline void StridedMean(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t count, int64_t domain,
    int32_t inputType, int32_t outputType, int32_t dimensions, int32_t kept, int32_t flags,
    int64_t size0, int64_t stride0, int64_t size1, int64_t stride1,
    int64_t size2, int64_t stride2, int64_t size3, int64_t stride3)
{
    MeanLayout layout{reinterpret_cast<__gm__ int64_t*>(metadata),
                  {size0, stride0, size1, stride1, size2, stride2, size3, stride3}, dimensions, kept};
    Compute<float>(input, output, layout, count, domain, inputType, outputType, flags);
}
}

extern "C" __global__ __aicore__ void mean_strided(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t count, int64_t domain,
    int32_t inputType, int32_t outputType, int32_t dimensions, int32_t kept, int32_t flags,
    int64_t size0, int64_t stride0, int64_t size1, int64_t stride1,
    int64_t size2, int64_t stride2, int64_t size3, int64_t stride3)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Simt::VF_CALL<StridedMean>(Simt::Dim3(64), input, output, metadata, count, domain,
        inputType, outputType, dimensions, kept, flags, size0, stride0, size1, stride1,
        size2, stride2, size3, stride3);
}
