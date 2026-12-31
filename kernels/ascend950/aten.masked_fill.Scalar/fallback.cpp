#include "kernel_operator.h"

using namespace AscendC;

template <typename Word>
__aicore__ inline void ApplyStrided(GM_ADDR input, GM_ADDR mask, GM_ADDR output, GM_ADDR metadata,
        int64_t count, uint64_t fill, uint64_t fillHigh, uint32_t words, uint32_t rank,
        int64_t inner, int64_t xs0, int64_t ms0, int64_t xs1, int64_t ms1) {
    auto source = reinterpret_cast<__gm__ Word *>(input);
    auto result = reinterpret_cast<__gm__ Word *>(output);
    auto meta = reinterpret_cast<__gm__ int64_t *>(metadata);
    int64_t chunk = (count - 1) / GetBlockNum() + 1;
    int64_t first = chunk * GetBlockIdx();
    int64_t last = first + chunk < count ? first + chunk : count;
    for (int64_t index = first; index < last; ++index) {
        int64_t inputOffset = 0;
        int64_t maskOffset = 0;
        if (rank <= 2) {
            int64_t row = index / inner;
            int64_t column = index % inner;
            inputOffset = row * xs1 + column * xs0;
            maskOffset = row * ms1 + column * ms0;
        } else {
            int64_t remaining = index;
            for (uint32_t axis = 0; axis < rank; ++axis) {
                int64_t extent = meta[3 * axis];
                int64_t coordinate = remaining % extent;
                remaining /= extent;
                inputOffset += coordinate * meta[3 * axis + 1];
                maskOffset += coordinate * meta[3 * axis + 2];
            }
        }
        bool replace = mask[maskOffset] != 0;
        result[index * words] = replace ? static_cast<Word>(fill) : source[inputOffset * words];
        if (words == 2) {
            result[index * words + 1] = replace ? static_cast<Word>(fillHigh) : source[inputOffset * words + 1];
        }
    }
}

extern "C" __global__ __aicore__ void masked_strided(GM_ADDR input, GM_ADDR mask, GM_ADDR output,
        GM_ADDR metadata, int64_t count, uint64_t fill, uint64_t fillHigh, uint32_t bytes,
        uint32_t rank, int64_t inner, int64_t xs0, int64_t ms0, int64_t xs1, int64_t ms1) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (bytes == 1) {
        ApplyStrided<uint8_t>(input, mask, output, metadata, count, fill, fillHigh, 1, rank, inner, xs0, ms0, xs1, ms1);
    } else if (bytes == 2) {
        ApplyStrided<uint16_t>(input, mask, output, metadata, count, fill, fillHigh, 1, rank, inner, xs0, ms0, xs1, ms1);
    } else if (bytes == 4) {
        ApplyStrided<uint32_t>(input, mask, output, metadata, count, fill, fillHigh, 1, rank, inner, xs0, ms0, xs1, ms1);
    } else {
        ApplyStrided<uint64_t>(input, mask, output, metadata, count, fill, fillHigh, bytes / 8, rank, inner, xs0, ms0, xs1, ms1);
    }
}
