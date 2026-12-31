#include "bool_lines.h"
#include "aclrtlaunch_bool_core_lines.h"
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_bool_not.h"
#include "aclrtlaunch_tiny_bool_not.h"
#include "aclrtlaunch_strided_not.h"

at::Tensor run(at::Tensor input) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    TORCH_CHECK(at::isIntegralType(dtype, true), "bitwise_not requires bool or integral input");
    auto output = dtype == at::kBool && input.is_non_overlapping_and_dense()
        ? at::empty_strided(input.sizes(), input.strides(), input.options())
        : at::empty(input.sizes(), input.options());
    const bool fast = dtype == at::kBool && input.is_non_overlapping_and_dense() &&
                      input.strides().equals(output.strides());
    const int64_t count = input.numel();
    if (!count) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (fast) {
        const bool lineAligned = ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
                                   reinterpret_cast<uintptr_t>(output.data_ptr())) & (boolLineBytes - 1)) == 0;
        if (lineAligned && count <= boolCoreBytes) {
            at_npu::native::OpCommand::RunOpApiV2("bool_core_lines", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                return ACLRT_LAUNCH_KERNEL(bool_core_lines)(1, stream, input.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(count));
            });
            return output;
        }
        if (count <= 256) {
            at_npu::native::OpCommand::RunOpApiV2("tiny_bool_not", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                return ACLRT_LAUNCH_KERNEL(tiny_bool_not)(1, stream, input.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(count));
            });
            return output;
        }
        const uint32_t blocks = std::min<int64_t>(56, 1 + (count - 1) / 16384);
        at_npu::native::OpCommand::RunOpApiV2("bool_not", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(bool_not)(blocks, stream, input.data_ptr(),
                                                output.data_ptr(), count);
        });
        return output;
    }

    const int64_t rank = input.is_contiguous() ? 0 : input.dim();
    const int64_t inner = rank ? input.size(-1) : count;
    const int64_t innerStride = rank ? input.stride(-1) : 1;
    const int64_t outerStride = rank > 1 ? input.stride(-2) : 0;
    const int64_t width = dtype == at::kBool ? 0 : input.element_size();
    at::Tensor metadata;
    if (rank > 2) {
        std::vector<int64_t> meta;
        for (int64_t axis = 0; axis < rank; ++axis) {
            meta.push_back(input.size(axis));
            meta.push_back(input.stride(axis));
            meta.push_back(output.stride(axis));
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    const uint32_t blocks = std::min<int64_t>(56, 1 + (count - 1) / 256);
    at_npu::native::OpCommand::RunOpApiV2("strided_not", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(strided_not)(blocks, stream, input.data_ptr(),
            output.data_ptr(), metadata.defined() ? metadata.data_ptr() : input.data_ptr(),
            count, width, rank, inner, innerStride, outerStride);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run);
}
