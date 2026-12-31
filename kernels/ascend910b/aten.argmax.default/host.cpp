#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_argmax_dense.h"
#include "aclrtlaunch_argmax_dense_merge.h"
#include "aclrtlaunch_argmax_generic.h"

at::Tensor run(const at::Tensor& input, std::optional<int64_t> dim, bool keepdim) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
                "argmax expects an NPU tensor");
    TORCH_CHECK(input.layout() == at::kStrided && !input.is_nested(),
                "argmax expects a strided tensor");
    c10::DeviceGuard guard(input.device());
    const int64_t rank = input.dim();
    const int64_t ndim = std::max<int64_t>(rank, 1);
    int64_t axis = dim.value_or(0);
    TORCH_CHECK_INDEX(axis >= -ndim && axis < ndim, "argmax dimension out of range");
    if (axis < 0) axis += ndim;
    const bool flatten = !dim.has_value();
    const int64_t length = flatten || !rank ? input.numel() : input.size(axis);
    TORCH_CHECK_INDEX(length > 0, "argmax requires a nonempty reduction dimension");
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16 ||
                dtype == at::kByte || dtype == at::kChar ||
                dtype == at::kShort || dtype == at::kInt || dtype == at::kLong,
                "argmax unsupported dtype: ", dtype);
    std::vector<int64_t> shape;
    if (flatten) {
        if (keepdim) shape.assign(rank, 1);
    } else if (rank) {
        shape = input.sizes().vec();
        if (keepdim) shape[axis] = 1;
        else shape.erase(shape.begin() + axis);
    }
    auto output = at::empty(shape, input.options().dtype(at::kLong));
    const int64_t rows = output.numel();
    if (!rows) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    const bool negative = input.is_neg();
    const bool dense = !negative && dtype == at::kFloat && rows == 1 && length <= INT32_MAX &&
        input.is_contiguous() && (flatten || !rank || (axis == rank - 1 && input.stride(axis) == 1)) &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0;
    if (dense && length > 8192) {
        const uint32_t blocks = std::min<int64_t>(48, (length + 8191) / 8192);
        auto workspace = at::empty({static_cast<int64_t>(blocks), 32}, input.options().dtype(at::kByte));
        at_npu::native::OpCommand::RunOpApiV2("argmax_dense_parallel",
            [input, output, workspace, stream, length, blocks]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                if (auto error = ACLRT_LAUNCH_KERNEL(argmax_dense)(
                        blocks, stream, input.data_ptr(), workspace.data_ptr(), length)) return error;
                return ACLRT_LAUNCH_KERNEL(argmax_dense_merge)(
                    1, stream, workspace.data_ptr(), output.data_ptr(), blocks);
            });
        return output;
    }
    if (dense) {
        at_npu::native::OpCommand::RunOpApiV2("argmax_dense", [input, output, stream, length]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(argmax_dense)(1, stream, input.data_ptr(), output.data_ptr(), length);
        });
        return output;
    }
    const int64_t stride = flatten || !rank ? 1 : input.stride(axis);
    int64_t inner = 1;
    if (!flatten) {
        for (int64_t index = axis + 1; index < rank; ++index) inner *= input.size(index);
    }
    at::Tensor metadata;
    int64_t dimensions = 0;
    if (!input.is_contiguous()) {
        std::vector<int64_t> meta;
        for (int64_t index = rank - 1; index >= 0; --index) {
            if ((!flatten && index == axis) || input.size(index) == 1) continue;
            meta.push_back(input.size(index));
            meta.push_back(input.stride(index));
        }
        dimensions = meta.size() / 2;
        if (dimensions) metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    const int32_t type = static_cast<int32_t>(dtype);
    const int32_t mode = (flatten ? 1 : 0) | (negative ? 2 : 0);
    // Generic stores are scalar. Keep 512-byte output sectors private to one core.
    const bool aligned = (reinterpret_cast<uintptr_t>(output.data_ptr()) & 511) == 0;
    const uint32_t blocks = aligned ? std::min<int64_t>((rows - 1) / 64 + 1, 48) : 1;
    at_npu::native::OpCommand::RunOpApiV2("argmax_generic", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(argmax_generic)(blocks, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, rows, length, stride, inner, dimensions,
            mode, type);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("dim") = pybind11::none(),
               pybind11::arg("keepdim") = false);
}
