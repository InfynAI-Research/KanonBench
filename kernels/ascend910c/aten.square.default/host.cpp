#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_square_small.h"
#include "aclrtlaunch_square_stream.h"
#include "aclrtlaunch_square_generic.h"

namespace {
constexpr int64_t kCores = 48;
constexpr int64_t kTile = 8192;

uint32_t dtype_code(at::ScalarType dtype) {
    switch (dtype) {
        case at::kBFloat16: return 0;
        case at::kHalf: return 1;
        case at::kFloat: return 2;
        case at::kByte:
        case at::kChar: return 4;
        case at::kShort: return 5;
        case at::kInt: return 6;
        case at::kLong: return 7;
        case at::kBool: return 8;
        case at::kComplexFloat: return 9;
        case at::kComplexHalf: return 11;
        default: TORCH_CHECK(false, "Unsupported square dtype: ", dtype);
    }
}

at::Tensor square(at::Tensor input) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    const int64_t numel = input.numel();
    const bool contiguous = input.is_contiguous();
    const auto options = input.options().dtype(dtype == at::kBool ? at::kLong : dtype);
    auto output = at::empty_like(input, options, at::MemoryFormat::Preserve);
    if (!numel) return output;
    const bool fast = dtype == at::kBFloat16 && contiguous &&
        ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
          reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    const uint32_t blocks = std::min<int64_t>(kCores, (numel - 1) / 2048 + 1);
    if (fast) {
        at_npu::native::OpCommand::RunOpApiV2("square_bf16", [input, output, stream, blocks, numel]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            if (numel <= kCores * kTile)
                return ACLRT_LAUNCH_KERNEL(square_small)(blocks, stream, input.data_ptr(),
                    output.data_ptr(), static_cast<uint32_t>(numel), blocks);
            return ACLRT_LAUNCH_KERNEL(square_stream)(blocks, stream, input.data_ptr(),
                output.data_ptr(), numel, blocks);
        });
        return output;
    }

    const uint32_t kind = dtype_code(dtype);
    const uint32_t conjugate = input.is_conj();
    int64_t run = numel;
    int64_t inputStep = 1, outputStep = 1;
    std::vector<int64_t> meta;
    if (!contiguous && !(input.is_non_overlapping_and_dense() && input.strides() == output.strides())) {
        std::vector<int64_t> axes;
        for (int64_t axis = 0; axis < input.dim(); ++axis)
            if (input.size(axis) > 1) axes.push_back(axis);
        std::stable_sort(axes.begin(), axes.end(), [&](int64_t left, int64_t right) {
            return output.stride(left) < output.stride(right);
        });
        for (auto axis : axes) {
            const auto size = input.size(axis);
            const auto sourceStride = input.stride(axis);
            const auto targetStride = output.stride(axis);
            const auto length = meta.size();
            if (length && meta[length - 2] * meta[length - 3] == sourceStride &&
                meta[length - 1] * meta[length - 3] == targetStride) {
                meta[length - 3] *= size;
            } else {
                meta.insert(meta.end(), {size, sourceStride, targetStride});
            }
        }
        if (!meta.empty()) {
            run = meta[0];
            inputStep = meta[1];
            outputStep = meta[2];
            meta.erase(meta.begin(), meta.begin() + 3);
        }
    }
    const uint32_t rank = meta.size() / 3;
    at::Tensor metadata;
    if (rank) metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    at_npu::native::OpCommand::RunOpApiV2("square_generic", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        return ACLRT_LAUNCH_KERNEL(square_generic)(blocks, stream, input.data_ptr(),
            output.data_ptr(), rank ? metadata.data_ptr() : input.data_ptr(), numel, run,
            inputStep, outputStep, rank, kind, conjugate, blocks);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("square", &square, pybind11::arg("self"));
}
