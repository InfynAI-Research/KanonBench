#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <optional>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <algorithm>

namespace py = pybind11;

extern "C" void launch_sum(int, int, void*, void*, void*, int, int);

static at::Tensor sum_dim(const at::Tensor& self, py::object dim, bool keepdim,
                          std::optional<at::ScalarType> dtype) {
    TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1 && self.is_contiguous(),
                "expected contiguous NPU input");
    TORCH_CHECK(!dtype || *dtype == self.scalar_type(), "expected unchanged dtype");
    int64_t axis;
    if (py::isinstance<py::int_>(dim)) {
        axis = dim.cast<int64_t>();
    } else {
        auto dims = dim.cast<std::vector<int64_t>>();
        TORCH_CHECK(dims.size() == 1, "expected a single reduction axis");
        axis = dims.front();
    }
    if (axis < 0) axis += self.dim();
    TORCH_CHECK(axis >= 0 && axis < self.dim(), "invalid axis");
    auto shape = self.sizes().vec();
    const bool fp = self.scalar_type() == at::kFloat;
    TORCH_CHECK(fp || self.scalar_type() == at::kBFloat16, "expected float or bfloat16");
    const uint64_t reduction = shape[axis];
    if (keepdim) shape[axis] = 1;
    else shape.erase(shape.begin() + axis);
    auto output = at::empty(shape, self.options());
    if (output.numel() == 0) return output;
    uint64_t inner = 1;
    for (int64_t i = axis + 1; i < self.dim(); ++i) inner *= self.size(i);
    const uint64_t outer = static_cast<uint64_t>(output.numel()) / inner;
    const uint64_t extent = reduction ? reduction : 1;
    const int ib = 63 - __builtin_clzll(inner);
    const int rb = 63 - __builtin_clzll(extent);
    const uint64_t packed = (((outer << rb) | (extent ^ (uint64_t(1) << rb))) << ib) |
                            (inner ^ (uint64_t(1) << ib));
    const int rows = static_cast<int>(static_cast<uint32_t>(packed));
    const int width = static_cast<int>(static_cast<uint32_t>(packed >> 32));
    const bool tiny = fp && output.numel() <= 8 && reduction <= 8;
    const bool row = fp && inner == 1 && reduction && reduction <= 1024 &&
                     reduction % 64 == 0 &&
                     (reinterpret_cast<uintptr_t>(self.data_ptr()) & 31) == 0;
    const int mode = ib | (rb << 6) | ((!fp) << 12) | ((reduction == 0) << 13) |
                     (tiny << 14) | (row << 15);
    const uint64_t jobs = tiny ? 1 : row ? 1 + (outer - 1) / 8 :
                          outer * (1 + (inner - 1) / 64);
    const int blocks = static_cast<int>(std::min<uint64_t>(40, jobs));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "stream binding failed: ", status);
    }
    auto callback = [self, output, stream, mode, blocks, rows, width]() -> aclError {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        launch_sum(mode, blocks, stream, self.data_ptr(), output.data_ptr(), rows, width);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("KanonSumDim", callback);
    return output;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("sum_dim", &sum_dim, py::arg("self"), py::arg("dim"),
               py::arg("keepdim") = false, py::kw_only(), py::arg("dtype") = py::none());
}
