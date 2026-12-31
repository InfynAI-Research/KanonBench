#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>

extern "C" aclError scatter_rows_direct(void *, uint8_t *, uint8_t *, uint32_t, float);

static at::Tensor scatter_value(at::Tensor self, int64_t dim, at::Tensor index, double value) {
    TORCH_CHECK(self.dim() == 2 && (dim == 1 || dim == -1) && self.size(1) == 1 &&
                self.sizes() == index.sizes() && self.scalar_type() == at::kFloat &&
                index.scalar_type() == at::kLong && self.is_contiguous() && index.is_contiguous() &&
                self.device().type() == c10::DeviceType::PrivateUse1 && self.device() == index.device() &&
                self.size(0) <= INT32_MAX, "expected matching contiguous NPU float32 and int64 columns");
    const auto rows = static_cast<uint32_t>(self.size(0));
    if (!rows) return self;
    const c10_npu::NPUGuard guard(self.device());
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "scatter enqueue stream binding failed: ", status);
    }
    const float scalar = static_cast<float>(value);
    auto launch = [self, index, stream, rows, scalar]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        return scatter_rows_direct(stream, static_cast<uint8_t *>(self.data_ptr()),
                                   static_cast<uint8_t *>(index.data_ptr()), rows, scalar);
    };
    at_npu::native::OpCommand::RunOpApiV2("scatter_value", launch);
    return self;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("scatter_value", &scatter_value, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("index"), pybind11::arg("value"));
}
