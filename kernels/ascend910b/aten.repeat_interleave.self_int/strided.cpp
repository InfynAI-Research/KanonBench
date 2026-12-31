#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void replicate_strided(
    GM_ADDR input, GM_ADDR output, GM_ADDR metadata, int64_t total, int64_t inner,
    int64_t repeats, int64_t width, int64_t rank, int64_t size0, int64_t size1,
    int64_t size2, int64_t size3, int64_t stride0, int64_t stride1, int64_t stride2,
    int64_t stride3, uint32_t flags) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, 256 * 16);
    auto local = buffer.Get<uint8_t>();
    GlobalTensor<uint8_t> source, target;
    source.SetGlobalBuffer(input);
    target.SetGlobalBuffer(output);
    const int64_t sizes[4] = {size0, size1, size2, size3};
    const int64_t strides[4] = {stride0, stride1, stride2, stride3};
    const __gm__ int64_t* meta = reinterpret_cast<__gm__ int64_t*>(metadata);
    const bool neg = flags & 1u;
    const bool conj = flags & 2u;
    const bool complexValue = flags & 4u;
    const bool intNeg = flags & 8u;
    const int64_t component = complexValue ? width / 2 : width;
    const int64_t step = int64_t(GetBlockNum()) * 256;
    for (int64_t start = int64_t(GetBlockIdx()) * 256; start < total; start += step) {
        const uint32_t count = total - start < 256 ? total - start : 256;
        for (uint32_t element = 0; element < count; ++element) {
            const int64_t position = start + element;
            int64_t logical = position / inner / repeats * inner + position % inner;
            int64_t offset = rank == 0 ? logical : 0;
            for (int64_t index = rank - 1; index >= 0; --index) {
                const int64_t extent = rank > 4 ? meta[index] : sizes[index];
                const int64_t stride = rank > 4 ? meta[rank + index] : strides[index];
                offset += (logical % extent) * stride;
                logical /= extent;
            }
            // Ordinary values are copied bit for bit, including NaN payloads.
            // Materialize lazy signs only in this path, on little-endian data.
            uint32_t carry = 1;
            for (int64_t byte = 0; byte < width; ++byte) {
                uint8_t value = source.GetValue(offset * width + byte);
                if (intNeg) {
                    const uint32_t result = 255u - value + carry;
                    value = static_cast<uint8_t>(result);
                    carry = result >> 8;
                } else if ((neg && byte + 1 == component) ||
                           (complexValue && neg != conj && byte + 1 == width)) {
                    value ^= 0x80u;
                }
                local.SetValue(element * width + byte, value);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        const DataCopyExtParams params{1, uint32_t(count * width), 0, 0, 0};
        DataCopyPad(target[start * width], local, params);
        if (start + step < total) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}
