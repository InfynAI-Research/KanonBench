#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_grouped_cube.h"
#include "aclrtlaunch_grouped_vector.h"

namespace {
using OptionalTensor = std::optional<at::Tensor>;

bool aligned(const at::Tensor& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0;
}

at::Tensor run(at::Tensor left, at::Tensor right, OptionalTensor offs,
               OptionalTensor bias, std::optional<at::ScalarType> out_dtype) {
    TORCH_CHECK((left.dim() == 2 || left.dim() == 3) &&
                (right.dim() == 2 || right.dim() == 3),
                "Expected rank-two or rank-three operands");
    TORCH_CHECK(left.device() == right.device(), "Operand device mismatch");
    TORCH_CHECK(left.scalar_type() == at::kBFloat16 &&
                right.scalar_type() == at::kBFloat16, "Expected BF16 operands");
    TORCH_CHECK(!bias.has_value(), "_grouped_mm does not support bias");
    TORCH_CHECK(out_dtype.value_or(left.scalar_type()) == at::kBFloat16,
                "Expected BF16 output");
    const bool batchedLeft = left.dim() == 3;
    const bool batchedRight = right.dim() == 3;
    const int64_t mode = 2 * batchedLeft + batchedRight;
    const int64_t rows = left.size(-2);
    const int64_t cols = right.size(-1);
    const int64_t depth = left.size(-1);
    TORCH_CHECK(depth == right.size(-2), "Contraction dimension mismatch");
    TORCH_CHECK(offs.has_value() == (mode != 3), "Invalid offsets argument");
    if (offs) {
        TORCH_CHECK(offs->dim() == 1 && offs->scalar_type() == at::kInt &&
                    offs->device() == left.device(), "Expected device int32 offsets");
    }
    const int64_t groups = offs ? offs->numel() : left.size(0);
    TORCH_CHECK((!batchedLeft || left.size(0) == groups) &&
                (!batchedRight || right.size(0) == groups), "Group count mismatch");
    const bool cube = mode == 1 && groups > 0 && depth > 0 &&
        depth % 16 == 0 && cols % 16 == 0 && cols <= UINT32_MAX &&
        left.stride(1) == 1 && left.stride(0) >= depth &&
        left.stride(0) % 16 == 0 && right.stride(1) == 1 &&
        right.stride(2) >= depth && right.stride(2) % 16 == 0 &&
        right.stride(0) % 16 == 0 && offs->is_contiguous() &&
        aligned(left) && aligned(right) && aligned(*offs);
    c10::DeviceGuard guard(left.device());
    auto output = batchedLeft == batchedRight
        ? at::empty({groups, rows, cols}, left.options())
        : at::empty({rows, cols}, left.options());
    if (output.numel() == 0) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (cube) {
        at_npu::native::OpCommand::RunOpApiV2("grouped_cube", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(grouped_cube)(28, stream, left.data_ptr(),
                right.data_ptr(), offs->data_ptr(), output.data_ptr(), rows, cols,
                depth, groups, left.stride(0), right.stride(2), right.stride(0));
        });
    } else {
        at_npu::native::OpCommand::RunOpApiV2("grouped_vector", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(grouped_vector)(56, stream, left.data_ptr(),
                right.data_ptr(), offs ? offs->data_ptr() : nullptr, output.data_ptr(),
                rows, cols, depth, groups, mode,
                batchedLeft ? left.stride(0) : 0, left.stride(-2), left.stride(-1),
                batchedRight ? right.stride(0) : 0, right.stride(-2), right.stride(-1),
                offs ? offs->stride(0) : 0);
        });
    }
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("mat2"),
               pybind11::arg("offs") = pybind11::none(),
               pybind11::arg("bias") = pybind11::none(),
               pybind11::arg("out_dtype") = pybind11::none());
}
