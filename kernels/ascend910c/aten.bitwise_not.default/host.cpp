#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include "invert_layout.h"
#include <vector>
#include "aclrtlaunch_bool_counted.h"
#include "aclrtlaunch_bool_lines.h"
#include "aclrtlaunch_bool_scalar_block.h"
#include "aclrtlaunch_bool_stream.h"
#include "aclrtlaunch_strided_not.h"

static std::vector<int64_t> collapseAxes(const at::Tensor& input, const at::Tensor& output) {
    std::vector<int64_t> axes;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        const int64_t size = input.size(axis);
        if (size == 1) continue;
        const int64_t inStride = input.stride(axis);
        const int64_t outStride = output.stride(axis);
        if (!axes.empty()) {
            auto* inner = axes.data() + axes.size() - 3;
            if (inStride % inner[0] == 0 && inStride / inner[0] == inner[1] &&
                outStride % inner[0] == 0 && outStride / inner[0] == inner[2]) {
                inner[0] *= size;
                continue;
            }
        }
        axes.insert(axes.end(), {size, inStride, outStride});
    }
    if (axes.empty()) axes = {1, 1, 1};
    return axes;
}

at::Tensor run(at::Tensor input) {
    TORCH_CHECK(input.layout() == at::kStrided && at::isIntegralType(input.scalar_type(), true),
                "bitwise_not expects a strided bool or integer tensor");
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                (!input.is_neg() || input.scalar_type() != at::kBool),
                "expected an NPU integer or non-negated boolean tensor");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    const int64_t count = input.numel();
    if (count == 0) return output;
    const bool logical = input.scalar_type() == at::kBool;
    const bool flatBool = logical && input.is_contiguous() && output.is_contiguous();
    const uint32_t aligned = ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
                               reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (flatBool) {
        const uint32_t cores = std::min<int64_t>(48, 1 + (count - 1) / 8192);
        at_npu::native::OpCommand::RunOpApiV2("bool_not", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            // A scalar block fits one 32-byte output transfer and is
            // exactly covered by naturally aligned register-width loads.
            const uint64_t width = std::min<uint64_t>(count, sizeof(uint64_t));
            if (count <= 32 && (count & (width - 1)) == 0 &&
                (reinterpret_cast<uintptr_t>(input.data_ptr()) & (width - 1)) == 0) {
                return ACLRT_LAUNCH_KERNEL(bool_scalar_block)(1, stream, input.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(count));
            }
            // One UB tile has room for every contiguous short input and tail.
            if (count <= 16384) {
                if (aligned && (count & 31) == 0)
                    return ACLRT_LAUNCH_KERNEL(bool_lines)(1, stream, input.data_ptr(),
                        output.data_ptr(), static_cast<uint32_t>(count >> 5));
                return ACLRT_LAUNCH_KERNEL(bool_counted)(1, stream, input.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(count));
            }
            return ACLRT_LAUNCH_KERNEL(bool_stream)(cores, stream, input.data_ptr(),
                output.data_ptr(), static_cast<uint64_t>(count), aligned);
        });
        return output;
    }
    auto meta = collapseAxes(input, output);
    InvertLayout layout{};
    TORCH_CHECK(meta.size() <= sizeof(layout.axes)/sizeof(layout.axes[0]), "rank exceeds the tensor limit");
    layout.rank = meta.size() / 3;
    layout.width = logical ? 0 : input.element_size();
    layout.negative = input.is_neg();
    std::copy(meta.begin(), meta.end(), layout.axes);
    const uint32_t cores = std::min<int64_t>(48, 1 + (count - 1) / 1024);
    at_npu::native::OpCommand::RunOpApiV2("strided_not", [=]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        }
        return ACLRT_LAUNCH_KERNEL(strided_not)(cores, stream, input.data_ptr(), output.data_ptr(),
            count, &layout);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
