#include "kernel_operator.h"
#include "c_api/defs/enum.h"
#include "c_api/utils/sys_init.h"
#include "c_api/vector_datamove/vector_datamove.h"
using namespace AscendC;

// One GM read and one GM write per aligned input tile. Full register
// vectors only, with separate input and output in local memory.
extern "C" __global__ __aicore__ void pow_square_aligned(GM_ADDR input, GM_ADDR output, uint32_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_init();
    constexpr uint32_t page = 32768 / sizeof(float);
    static_assert(2 * page * sizeof(float) + 256 <= 203136);
    LocalTensor<float> tile(TPosition::VECIN, 0, page);
    LocalTensor<float> result(TPosition::VECOUT, page * sizeof(float) + 256, page);
    auto src = (__ubuf__ float*)tile.GetPhyAddr();
    auto dst = (__ubuf__ float*)result.GetPhyAddr();
    // The host supplies a byte count divisible by a whole FP32 vector.
    // One burst per direction with the same byte count and no padding.
    asc_copy_gm2ub_align(src, (__gm__ float*)input, 1, bytes, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint16_t steps = bytes / (64 * sizeof(float));
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __VEC_SCOPE__ {
        Reg::RegTensor<float> v, answer;
        auto valid = Reg::CreateMask<float>();
        for (uint16_t i = 0; i < steps; ++i) {
            Reg::LoadAlign(v, src + i * 64);
            Reg::Mul(answer, v, v, valid);
            Reg::StoreAlign(dst + i * 64, answer, valid);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    asc_copy_ub2gm_align((__gm__ float*)output, dst, 1, bytes,
                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
}
