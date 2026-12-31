#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_grouped_cube.h"
#include "aclrtlaunch_grouped_vector.h"

namespace {
using OptionalTensor = std::optional<at::Tensor>;

at::Tensor run(at::Tensor left, at::Tensor right, OptionalTensor offsets,
               OptionalTensor bias, std::optional<at::ScalarType> outType) {
    c10::DeviceGuard guard(left.device());
    TORCH_CHECK(left.device() == right.device(), "Input devices must match");
    TORCH_CHECK(left.dim() >= 2 && left.dim() <= 3 && right.dim() >= 2 && right.dim() <= 3,
                "Expected 2D or 3D matrices");
    TORCH_CHECK(left.scalar_type() == at::kBFloat16 && right.scalar_type() == at::kBFloat16,
                "Expected BF16 matrices");
    TORCH_CHECK(!bias.has_value(), "Bias is unsupported");
    TORCH_CHECK(!outType || *outType == at::kBFloat16, "Expected BF16 output");
    const bool batchA = left.dim() == 3;
    const bool batchB = right.dim() == 3;
    const int64_t mode = (batchA ? 2 : 0) | (batchB ? 1 : 0);
    const int64_t rows = left.size(-2);
    const int64_t width = right.size(-1);
    const int64_t depth = left.size(-1);
    TORCH_CHECK(depth == right.size(-2), "Contraction dimensions must match");
    TORCH_CHECK(offsets.has_value() == (mode != 3), "Expected offsets only for grouped inputs");
    if (offsets) {
        TORCH_CHECK(offsets->device() == left.device() && offsets->dim() == 1 &&
                    offsets->scalar_type() == at::kInt, "Expected device int32 cumulative offsets");
    }
    const int64_t groups = offsets ? offsets->numel() : left.size(0);
    TORCH_CHECK((!batchA || left.size(0) == groups) && (!batchB || right.size(0) == groups),
                "Group counts must match");
    auto output = batchA == batchB ? at::empty({groups, rows, width}, left.options())
                                   : at::empty({rows, width}, left.options());
    if (output.numel() == 0) return output;
    const bool cube = mode == 1 && groups > 0 && groups <= INT32_MAX && rows <= INT32_MAX &&
        depth > 0 && depth <= UINT16_MAX && width <= INT32_MAX && depth % 16 == 0 &&
        width % 16 == 0 && left.is_contiguous() && offsets->is_contiguous() &&
        right.stride(0) == depth * width && right.stride(1) == 1 && right.stride(2) == depth &&
        ((reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr()) |
          reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(cube ? "grouped_cube" : "grouped_vector", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        void *ends = offsets ? offsets->data_ptr() : nullptr;
        if (cube) {
            return ACLRT_LAUNCH_KERNEL(grouped_cube)(24, stream, left.data_ptr(), right.data_ptr(),
                ends, output.data_ptr(), static_cast<uint32_t>(groups), static_cast<uint32_t>(rows),
                static_cast<uint32_t>(width), static_cast<uint32_t>(depth));
        }
        return ACLRT_LAUNCH_KERNEL(grouped_vector)(48, stream, left.data_ptr(), right.data_ptr(),
            ends, output.data_ptr(), mode, groups, rows, width, depth,
            batchA ? left.stride(0) : 0, left.stride(-2), left.stride(-1),
            batchB ? right.stride(0) : 0, right.stride(-2), right.stride(-1),
            offsets ? offsets->stride(0) : 0);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("self"), py::arg("mat2"), py::arg("offs") = py::none(),
               py::arg("bias") = py::none(), py::arg("out_dtype") = py::none());
}
