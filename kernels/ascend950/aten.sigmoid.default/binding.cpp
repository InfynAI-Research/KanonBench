#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>

extern "C" uint32_t aclrtlaunch_bf_register(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_bf_direct(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_fp_direct(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_bf_padded(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_fp_padded(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_bf_grid(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_fp_grid(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_bf_negative(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_fp_negative(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_sigmoid_word(uint32_t, void*, void*, void*, uint32_t);

static at::Tensor sigmoid(const at::Tensor& input) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                input.layout() == at::kStrided && input.is_contiguous(),
                "expected a contiguous NPU tensor");
    const bool bf = input.scalar_type() == at::kBFloat16;
    TORCH_CHECK(bf || input.scalar_type() == at::kFloat, "expected BF16 or FP32");
    TORCH_CHECK(input.numel() <= UINT32_MAX, "tensor exceeds 32-bit index range");
    const c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    const auto count = static_cast<uint32_t>(input.numel());
    if (!count) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "stream setup failed");
    const bool negative = input.is_neg();
    constexpr uint32_t tile = 2048;
    const uint32_t tiles = 1 + (count - 1) / tile;
    const uint32_t blocks = tiles < 56 ? tiles : 56;
    const bool aligned = count % (32 / (bf ? 2 : 4)) == 0 &&
        !((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) & 31U);
    auto launch = negative ? (bf ? aclrtlaunch_bf_negative : aclrtlaunch_fp_negative) :
                  bf && count <= 64 ? aclrtlaunch_bf_register :
                  count > tile ? (bf ? aclrtlaunch_bf_grid : aclrtlaunch_fp_grid) :
                  bf ? (aligned ? aclrtlaunch_bf_direct : aclrtlaunch_bf_padded) :
                       (aligned ? aclrtlaunch_fp_direct : aclrtlaunch_fp_padded);
    at_npu::native::OpCommand::RunOpApiV2("KanonSigmoid", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        if (bf && count == 1)
            return aclrtlaunch_sigmoid_word(1, stream, input.data_ptr(), output.data_ptr(), negative ? 0x8000u : 0u);
        return launch(blocks, stream, input.data_ptr(), output.data_ptr(), count);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("sigmoid", &sigmoid, pybind11::arg("self"));
}
