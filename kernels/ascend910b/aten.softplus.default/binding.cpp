#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>

extern "C" void softplus_launch(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, float, float);

static at::Tensor run(const at::Tensor& input, float beta, float threshold) {
    if (input.device().type() != c10::DeviceType::PrivateUse1 || input.layout() != at::kStrided)
        throw pybind11::value_error("expected contiguous NPU input");
    c10::DeviceGuard guard(input.device());
    const bool bf16 = input.scalar_type() == at::kBFloat16;
    if (!bf16 && input.scalar_type() != at::kFloat)
        throw pybind11::value_error("expected BF16 or FP32");
    if (!input.is_contiguous() || input.is_neg())
        throw pybind11::value_error("expected contiguous non-negated storage");
    auto output = at::empty(input.sizes(), input.options(), at::MemoryFormat::Contiguous);
    if (!input.numel()) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "Softplus stream binding failed: ", status);
    }
    auto launch = [input, output, stream, bf16, beta, threshold]() -> aclError {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        // The device ABI counts elements in uint32_t. Split larger dense
        // tensors at a tile-aligned address and pass the exact last length.
        constexpr int64_t chunk = int64_t{1} << 30;
        const int64_t count = input.numel();
        const int64_t bytes = input.element_size();
        auto src = static_cast<uint8_t*>(input.data_ptr());
        auto dst = static_cast<uint8_t*>(output.data_ptr());
        for (int64_t begin = 0; begin < count; begin += chunk) {
            const int64_t n = count - begin < chunk ? count - begin : chunk;
            softplus_launch(stream, src + begin * bytes, dst + begin * bytes,
                            static_cast<uint32_t>(n), bf16, beta, threshold);
            const aclError status = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
            if (status != ACL_SUCCESS) return status;
        }
        return ACL_SUCCESS;
    };
    at_npu::native::OpCommand::RunOpApiV2("KanonSoftplus", launch);
    return output;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("beta") = 1.0f,
               pybind11::arg("threshold") = 20.0f);
}
