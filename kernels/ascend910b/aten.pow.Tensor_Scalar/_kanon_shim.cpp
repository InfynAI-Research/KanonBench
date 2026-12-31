#include <torch/extension.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_power(void*, uint8_t*, uint8_t*, uint32_t);
extern "C" void launch_power_rsqrt(void*, uint8_t*, uint8_t*, uint32_t);

static at::Tensor power(const at::Tensor& input, double exponent) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                input.scalar_type() == at::kFloat && input.is_contiguous(),
                "expected contiguous FP32 NPU input");
    const auto count = input.numel();
    TORCH_CHECK(exponent == 2.0 || exponent == -0.5, "unsupported exponent");
    auto output = at::empty_like(input);
    if (count == 0) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "NPU stream binding failed: ", status);
    }
    at_npu::native::OpCommand::RunOpApiV2("KanonPower", [input, output, stream, count, exponent]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        const auto launch = exponent == 2.0 ? launch_power : launch_power_rsqrt;
        constexpr int64_t chunk = int64_t{1} << 30;
        for (int64_t offset = 0; offset < count;) {
            const int64_t len = count - offset < chunk ? count - offset : chunk;
            launch(stream, reinterpret_cast<uint8_t*>(input.data_ptr<float>() + offset),
                   reinterpret_cast<uint8_t*>(output.data_ptr<float>() + offset),
                   static_cast<uint32_t>(len));
            const aclError status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (status != ACL_SUCCESS) return status;
            offset += len;
        }
        return ACL_SUCCESS;
    });
    return output;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("power", &power, pybind11::arg("self"), pybind11::arg("exponent"));
}
