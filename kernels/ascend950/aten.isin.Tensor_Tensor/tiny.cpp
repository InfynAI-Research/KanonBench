#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void isin_tiny(
    GM_ADDR elements, GM_ADDR tests, GM_ADDR output,
    uint32_t elementCount, uint32_t testCount, uint32_t invert) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    auto queries = reinterpret_cast<__gm__ const int64_t *>(elements);
    auto candidates = reinterpret_cast<__gm__ const int64_t *>(tests);
    LocalTensor<uint8_t> tile(TPosition::VECOUT, 0, 32);
    if (elementCount == 1) {
        const int64_t value = queries[0];
        const int64_t candidate0 = candidates[0];
        const int64_t candidate1 = testCount > 1 ? candidates[1] : candidate0;
        const int64_t candidate2 = testCount > 2 ? candidates[2] : candidate0;
        const int64_t candidate3 = testCount > 3 ? candidates[3] : candidate0;
        const uint32_t match0 = value == candidate0;
        const uint32_t match1 = value == candidate1;
        const uint32_t match2 = value == candidate2;
        const uint32_t match3 = value == candidate3;
        const uint32_t found = (match0 | match1) | (match2 | match3);
        tile.SetValue(0, static_cast<uint8_t>(found ^ invert));
    } else {
        int64_t resident[4] = {};
#pragma unroll
        for (uint32_t index = 0; index < 4; ++index) {
            if (index < testCount) {
                resident[index] = candidates[index];
            }
        }

        for (uint32_t query = 0; query < elementCount; ++query) {
            const int64_t value = queries[query];
            uint32_t found = 0;
#pragma unroll
            for (uint32_t index = 0; index < 4; ++index) {
                found |= (index < testCount) & (value == resident[index]);
            }
            tile.SetValue(query, static_cast<uint8_t>(found ^ invert));
        }
    }

    GlobalTensor<uint8_t> result;
    result.SetGlobalBuffer(output, elementCount);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyExtParams transfer{1, elementCount, 0, 0, 0};
    DataCopyPad(result, tile, transfer);
}
