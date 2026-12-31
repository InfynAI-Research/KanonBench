#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <cstdint>

extern "C" void launch_tiles(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, float, float);

static at::Tensor softplus(const at::Tensor& input, float beta, float threshold) {
    const bool bf = input.scalar_type() == at::kBFloat16;
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 && input.is_contiguous() &&
                (bf || input.scalar_type() == at::kFloat), "expected contiguous FP32 or BF16 NPU input");
    TORCH_CHECK(input.numel() <= UINT32_MAX - 57344, "input too large for 32-bit tile offsets");
    const c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    const auto length = static_cast<uint32_t>(input.numel());
    if (!length) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const bool enqueue_use = c10_npu::check_enqueue_need_use(stream);
    at_npu::native::OpCommand::RunOpApiV2("KanonSoftplus", [input, output, stream, enqueue_use, length, bf, beta, threshold]() -> aclError {
        const bool dequeue_use = c10_npu::check_dequeue_need_use(stream);
        if (enqueue_use || dequeue_use) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        launch_tiles(stream, static_cast<uint8_t*>(input.data_ptr()),
                     static_cast<uint8_t*>(output.data_ptr()), length, bf, beta, threshold);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    });
    return output;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("softplus", &softplus, pybind11::arg("self"), pybind11::arg("beta") = 1.0f,
               pybind11::arg("threshold") = 20.0f);
}
