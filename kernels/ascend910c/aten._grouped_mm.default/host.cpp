#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_grouped_cube.h"
#include "aclrtlaunch_grouped_fallback.h"

namespace {
uint32_t TypeCode(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return 0;
        case at::kHalf: return 1;
        case at::kFloat: return 2;
        default: TORCH_CHECK(false, "Unsupported grouped_mm dtype ", type);
    }
}

at::Tensor Run(at::Tensor lhs, at::Tensor rhs, std::optional<at::Tensor> offs,
               std::optional<at::Tensor> bias, std::optional<at::ScalarType> out_dtype) {
    c10::DeviceGuard guard(lhs.device());
    TORCH_CHECK((lhs.dim() == 2 || lhs.dim() == 3) &&
                (rhs.dim() == 2 || rhs.dim() == 3), "Expected rank 2 or 3");
    TORCH_CHECK(lhs.device() == rhs.device() && lhs.scalar_type() == rhs.scalar_type(),
                "Expected matching operand devices and dtypes");
    const bool leftBatch = lhs.dim() == 3;
    const bool rightBatch = rhs.dim() == 3;
    const uint32_t mode = (leftBatch ? 2u : 0u) | (rightBatch ? 1u : 0u);
    const int64_t rows = lhs.size(-2);
    const int64_t depth = lhs.size(-1);
    const int64_t width = rhs.size(-1);
    TORCH_CHECK(mode == 0 || depth == rhs.size(-2), "Mismatched contraction dimensions");
    TORCH_CHECK(offs.has_value() == (mode != 3), "Invalid offsets for operand ranks");
    if (offs) {
        TORCH_CHECK(offs->dim() == 1 && offs->scalar_type() == at::kInt &&
                    offs->device() == lhs.device(), "Expected a device int32 offset vector");
    }
    const int64_t groups = offs ? offs->numel() : lhs.size(0);
    TORCH_CHECK((!leftBatch || lhs.size(0) == groups) &&
                (!rightBatch || rhs.size(0) == groups), "Mismatched group counts");
    const auto dtype = out_dtype.value_or(lhs.scalar_type());
    const auto inputType = TypeCode(lhs.scalar_type());
    const auto outputType = TypeCode(dtype);
    const bool cube = mode == 1 && inputType == 0 && outputType == 0 && !bias &&
                      groups > 0 && rows > 0 && depth > 0 && depth <= 65535 &&
                      width > 0 && width <= UINT32_MAX && depth % 16 == 0 && width % 16 == 0 &&
                      lhs.stride(0) == depth && lhs.stride(1) == 1 &&
                      rhs.stride(0) == depth * width && rhs.stride(1) == 1 &&
                      rhs.stride(2) == depth && offs->stride(0) == 1 &&
                      (reinterpret_cast<uintptr_t>(lhs.data_ptr()) & 31) == 0 &&
                      (reinterpret_cast<uintptr_t>(rhs.data_ptr()) & 31) == 0;
    auto options = lhs.options().dtype(dtype);
    auto output = leftBatch == rightBatch ? at::empty({groups, rows, width}, options)
                                          : at::empty({rows, width}, options);
    if (output.numel() == 0 || groups == 0) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (cube) {
        at_npu::native::OpCommand::RunOpApiV2("grouped_cube", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            return ACLRT_LAUNCH_KERNEL(grouped_cube)(24, stream, lhs.data_ptr(), rhs.data_ptr(),
                offs->data_ptr(), output.data_ptr(), rows, groups, uint32_t(depth), uint32_t(width));
        });
        return output;
    }
    int64_t biasGroup = 0, biasRow = 0, biasCol = 0;
    uint32_t biasType = 0;
    if (bias) {
        TORCH_CHECK(bias->device() == lhs.device() && bias->dim() <= 3, "Invalid bias");
        biasType = TypeCode(bias->scalar_type());
        if (bias->dim() >= 1 && bias->size(-1) != 1) {
            TORCH_CHECK(bias->size(-1) == width, "Invalid bias width");
            biasCol = bias->stride(-1);
        }
        if (bias->dim() == 2 && bias->size(0) == groups) {
            biasGroup = bias->stride(0);
        } else if (bias->dim() >= 2 && bias->size(-2) != 1) {
            TORCH_CHECK(bias->size(-2) == rows, "Invalid bias height");
            biasRow = bias->stride(-2);
        }
        if (bias->dim() == 3 && bias->size(0) != 1) {
            TORCH_CHECK(bias->size(0) == groups, "Invalid bias batch");
            biasGroup = bias->stride(0);
        }
    }
    const int64_t leftGroup = leftBatch ? lhs.stride(0) : 0;
    const int64_t rightGroup = rightBatch ? rhs.stride(0) : 0;
    const int64_t offsetStride = offs ? offs->stride(0) : 0;
    at_npu::native::OpCommand::RunOpApiV2("grouped_fallback", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        }
        return ACLRT_LAUNCH_KERNEL(grouped_fallback)(48, stream, lhs.data_ptr(), rhs.data_ptr(),
            offs ? offs->data_ptr() : nullptr, bias ? bias->data_ptr() : nullptr, output.data_ptr(),
            mode, inputType, outputType, biasType, groups, rows, width, depth,
            leftGroup, lhs.stride(-2), lhs.stride(-1), rightGroup, rhs.stride(-2), rhs.stride(-1),
            offsetStride, biasGroup, biasRow, biasCol);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &Run, py::arg("self"), py::arg("mat2"), py::arg("offs") = py::none(),
               py::arg("bias") = py::none(), py::arg("out_dtype") = py::none());
}
