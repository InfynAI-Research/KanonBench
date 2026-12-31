#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_exp_tiny.h"
#include "aclrtlaunch_exp_lines.h"
#include "aclrtlaunch_exp_dense.h"
#include "aclrtlaunch_exp_dense_aligned.h"
#include "aclrtlaunch_exp_dense_uniform.h"
#include "aclrtlaunch_exp_dense_uniform_full.h"
#include "aclrtlaunch_exp_general.h"
#include "exp_types.h"

namespace {
int32_t TypeCode(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return ExpFloat;
        case at::kHalf: return ExpHalf;
        case at::kBFloat16: return ExpBFloat;
        case at::kByte: return ExpByte;
        case at::kChar: return ExpChar;
        case at::kShort: return ExpShort;
        case at::kInt: return ExpInt;
        case at::kLong: return ExpLong;
        case at::kBool: return ExpBool;
        case at::kComplexHalf: return ExpComplexHalf;
        case at::kComplexFloat: return ExpComplexFloat;
        case at::ScalarType::UInt16: return ExpUInt16;
        case at::ScalarType::UInt32: return ExpUInt32;
        case at::ScalarType::UInt64: return ExpUInt64;
        default: TORCH_CHECK(false, "Unsupported exp dtype: ", type);
    }
}

std::vector<int64_t> GatherLayout(const at::Tensor& input, const at::Tensor& output) {
    std::vector<int64_t> axes;
    for (int64_t axis = 0; axis < input.dim(); ++axis) {
        if (input.size(axis) > 1) axes.push_back(axis);
    }
    std::sort(axes.begin(), axes.end(), [&](int64_t left, int64_t right) {
        return output.stride(left) < output.stride(right);
    });
    std::vector<int64_t> layout;
    for (auto axis : axes) {
        const auto stride = input.stride(axis);
        if (!layout.empty() && static_cast<__int128>(layout.back()) * layout[layout.size() - 2] == stride) {
            layout[layout.size() - 2] *= input.size(axis);
        } else {
            layout.push_back(input.size(axis));
            layout.push_back(stride);
        }
    }
    if (layout.empty()) layout = {1, 0};
    return layout;
}
}

at::Tensor run(const at::Tensor& input) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
                "exp expects an NPU tensor");
    c10::DeviceGuard guard(input.device());
    const auto count = input.numel();
    const auto dtype = input.scalar_type();
    const bool dense = dtype == at::kFloat && input.is_contiguous() && !input.is_neg();
    TORCH_CHECK(dtype != at::kBool || !input.is_neg(),
                "Negation is unsupported for boolean tensors");
    const auto resultType = at::isIntegralType(dtype, true) ? c10::get_default_dtype_as_scalartype() : dtype;
    auto output = at::empty_like(input, input.options().dtype(resultType), at::MemoryFormat::Preserve);
    if (count == 0) return output;
    const uint32_t blocks = std::min<int64_t>(48, (count - 1) / 64 + 1);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Cannot activate NPU stream");
    }
    if (dense) {
        at_npu::native::OpCommand::RunOpApiV2("exp_dense", [input, output, stream, blocks, count]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            if (count <= 64) {
                const auto addresses = reinterpret_cast<uintptr_t>(input.data_ptr()) |
                                       reinterpret_cast<uintptr_t>(output.data_ptr());
                if (!(addresses & 31) && count % (32 / sizeof(float)) == 0) {
                    // A nonempty transfer has the first eight lanes active.
                    // Store the 32-byte block count in their redundant bits.
                    const uint64_t lanes = ~uint64_t{0} >> (64 - count);
                    const uint64_t descriptor = (lanes & ~uint64_t{0xff}) | (count / (32 / sizeof(float)));
                    return ACLRT_LAUNCH_KERNEL(exp_lines)(1, stream, input.data_ptr(), output.data_ptr(), descriptor);
                }
                return ACLRT_LAUNCH_KERNEL(exp_tiny)(1, stream, input.data_ptr(), output.data_ptr(), static_cast<uint32_t>(count));
            }
            if (count % 64 == 0 && count / 64 <= blocks * (16384 / 64) &&
                ((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
                const uint32_t units = static_cast<uint32_t>(count / 64);
                uint32_t divisor = blocks;
                while (units % divisor != 0) --divisor;
                const uint32_t repeats = units / divisor;
                if (repeats == 16384 / 64) {
                    return ACLRT_LAUNCH_KERNEL(exp_dense_uniform_full)(divisor, stream, input.data_ptr(), output.data_ptr());
                }
                if (repeats < 16384 / 64) {
                    return ACLRT_LAUNCH_KERNEL(exp_dense_uniform)(divisor, stream, input.data_ptr(), output.data_ptr(),
                        repeats);
                }
                const uint32_t quotient = units / blocks;
                const uint32_t remainder = units % blocks;
                return ACLRT_LAUNCH_KERNEL(exp_dense_aligned)(blocks, stream, input.data_ptr(), output.data_ptr(),
                    quotient, remainder);
            }
            return ACLRT_LAUNCH_KERNEL(exp_dense)(blocks, stream, input.data_ptr(), output.data_ptr(), count);
        });
        return output;
    }
    auto layout = GatherLayout(input, output);
    const int32_t rank = layout.size() / 2;
    at::Tensor metadata;
    if (rank > 3) metadata = at::tensor(at::ArrayRef<int64_t>(layout), input.options().dtype(at::kLong));
    layout.resize(6, 0);
    const int32_t sourceType = TypeCode(dtype);
    const int32_t targetType = TypeCode(resultType);
    const int32_t flags = (input.is_neg() ? 1 : 0) | (input.is_conj() ? 2 : 0);
    at_npu::native::OpCommand::RunOpApiV2("exp_general", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(exp_general)(blocks, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, count, sourceType, targetType, flags, rank,
            layout[0], layout[1], layout[2], layout[3], layout[4], layout[5]);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("run", &run); }
