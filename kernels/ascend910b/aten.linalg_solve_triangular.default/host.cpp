#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_resident_solve.h"
#include "aclrtlaunch_strided_solve.h"
#include "solve_config.h"

namespace {

bool aligned(const at::Tensor &tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0;
}

int64_t batchSize(const at::Tensor &tensor, int64_t axis, int64_t rank) {
    const int64_t index = axis + tensor.dim() - 2 - rank;
    return index < 0 ? 1 : tensor.size(index);
}

int64_t batchStride(const at::Tensor &tensor, int64_t axis, int64_t rank) {
    const int64_t index = axis + tensor.dim() - 2 - rank;
    return index < 0 || tensor.size(index) == 1 ? 0 : tensor.stride(index);
}

at::Tensor run(at::Tensor matrix, at::Tensor right, bool upper, bool left, bool unitriangular) {
    TORCH_CHECK(matrix.dim() >= 2 && right.dim() >= 2, "Expected matrix inputs");
    TORCH_CHECK(matrix.device() == right.device() && matrix.scalar_type() == right.scalar_type(),
                "Inputs must have the same device and dtype");
    TORCH_CHECK(matrix.device().type() == c10::DeviceType::PrivateUse1 &&
                matrix.layout() == at::kStrided && right.layout() == at::kStrided,
                "Expected strided NPU inputs");
    const auto dtype = matrix.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kComplexFloat ||
                dtype == at::kHalf || dtype == at::kBFloat16,
                "Supported AscendC solve dtypes are float32, complex64, float16 and bfloat16");
    c10::DeviceGuard guard(matrix.device());
    const int64_t order = matrix.size(-1);
    const int64_t width = right.size(left ? -1 : -2);
    TORCH_CHECK(matrix.size(-2) == order && right.size(left ? -2 : -1) == order,
                "Incompatible triangular solve dimensions");
    const int64_t rank = std::max(matrix.dim(), right.dim()) - 2;
    const bool sameBatch = matrix.sizes().slice(0, matrix.dim() - 2).equals(
        right.sizes().slice(0, right.dim() - 2));
    std::vector<int64_t> shape;
    shape.reserve(rank + 2);
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t aSize = batchSize(matrix, axis, rank);
        const int64_t bSize = batchSize(right, axis, rank);
        TORCH_CHECK(aSize == bSize || aSize == 1 || bSize == 1, "Incompatible batch dimensions");
        shape.push_back(aSize == 1 ? bSize : aSize);
    }
    shape.push_back(right.size(-2));
    shape.push_back(right.size(-1));
    auto output = at::empty(shape, right.options());
    if (output.numel() == 0) return output;
    const int64_t batches = output.numel() / order / width;
    // Use one vector per panel when all panels fit in one launch wave.
    // Otherwise amortize coefficient gathering across two vector columns.
    constexpr int64_t maxBlocks = 48;
    const int64_t narrowPanels = 1 + (width - 1) / kVectorLanes;
    const int32_t panelWidth = batches <= maxBlocks / narrowPanels ? kVectorLanes : kTileN;
    const bool resident = left && !upper && unitriangular && dtype == at::kFloat && sameBatch &&
        !matrix.is_neg() && !right.is_neg() && matrix.is_contiguous() && right.is_contiguous() &&
        aligned(matrix) && aligned(right) && aligned(output) && order % 8 == 0 && width % 8 == 0 &&
        order <= kVectorLanes && order <= kPanelCapacity / panelWidth &&
        width / 8 <= 65535;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (resident) {
        const int64_t tasks = batches * (1 + (width - 1) / panelWidth);
        const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(maxBlocks, tasks));
        at_npu::native::OpCommand::RunOpApiV2("resident_solve", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(resident_solve)(blocks, stream, matrix.data_ptr(),
                right.data_ptr(), output.data_ptr(), static_cast<int32_t>(order), width, tasks, panelWidth);
        });
        return output;
    }

    const int rowDim = left ? -2 : -1;
    const int columnDim = left ? -1 : -2;
    std::vector<int64_t> meta{matrix.stride(rowDim), matrix.stride(columnDim),
                              right.stride(rowDim), right.stride(columnDim),
                              output.stride(rowDim), output.stride(columnDim)};
    for (int64_t axis = rank; axis-- > 0;) {
        meta.push_back(shape[axis]);
        meta.push_back(batchStride(matrix, axis, rank));
        meta.push_back(batchStride(right, axis, rank));
    }
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), matrix.options().dtype(at::kLong));
    const int32_t flags = static_cast<int32_t>(upper != !left) | (unitriangular << 1) |
        (matrix.is_conj() << 2) | (right.is_conj() << 3) | (matrix.is_neg() << 4) |
        (right.is_neg() << 5);
    const int32_t kind = dtype == at::kFloat ? 0 : dtype == at::kComplexFloat ? 2 :
        dtype == at::kHalf ? 4 : 5;
    const int64_t tasks = batches * (1 + (width - 1) / kVectorLanes);
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(maxBlocks, tasks));
    at_npu::native::OpCommand::RunOpApiV2("strided_solve", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(strided_solve)(blocks, stream, matrix.data_ptr(),
            right.data_ptr(), output.data_ptr(), metadata.data_ptr(), order, width, tasks,
            rank, flags, kind);
    });
    return output;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("self"), py::arg("B"), py::arg("upper"),
               py::arg("left") = true, py::arg("unitriangular") = false);
}
