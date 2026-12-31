#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_row_fused.h"
#include "aclrtlaunch_argmax_views.h"

at::Tensor rowArgmax(at::Tensor row, int64_t dim, bool keepdim) {
    TORCH_CHECK(row.device().is_privateuseone() && row.scalar_type() == at::kFloat, "expected FP32 NPU tensor");
    const int64_t rank = row.dim();
    const int64_t n = rank ? rank : 1;
    TORCH_CHECK(dim >= -n && dim < n, "invalid axis");
    if (dim < 0) dim += n;
    int64_t extent = rank ? row.size(dim) : 1;
    TORCH_CHECK(extent > 0, "cannot reduce an empty axis");
    c10::DeviceGuard guard(row.device());
    auto shape = row.sizes().vec();
    if (rank && keepdim) shape[dim] = 1;
    else if (rank) shape.erase(shape.begin() + dim);
    auto output = at::empty(shape, row.options().dtype(at::kLong));
    if (!output.numel()) return output;
    if (row.is_neg() || !row.is_contiguous() || extent > UINT32_MAX || output.numel() > 1) {
        std::vector<int64_t> meta;
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            if (axis == dim || row.size(axis) == 1) continue;
            meta.push_back(row.size(axis));
            meta.push_back(row.stride(axis));
        }
        const int32_t dims = meta.size() / 2;
        const int64_t pitch = rank ? row.stride(dim) : 0, count = output.numel();
        const int32_t neg = row.is_neg();
        auto storage = dims ? at::tensor(at::ArrayRef<int64_t>(meta), row.options().dtype(at::kLong)) : at::Tensor();
        const uint32_t grid = std::min<int64_t>(56, (count - 1) / 32 + 1);
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
        at_npu::native::OpCommand::RunOpApiV2("argmax_views", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            return ACLRT_LAUNCH_KERNEL(argmax_views)(grid, stream, row.data_ptr(), output.data_ptr(),
                dims ? storage.data_ptr() : nullptr, count, extent, pitch, dims, neg);
        });
        return output;
    }
    constexpr uint32_t smallGrid = 16, largeGrid = 32, capacity = 16384;
    TORCH_CHECK(row.numel() > 0 && row.numel() <= UINT32_MAX, "expected a positive 32-bit row span");
    uint32_t width = row.numel();
    uint32_t blocks = width / smallGrid <= capacity || width % (largeGrid * 8) ||
        reinterpret_cast<uintptr_t>(row.data_ptr()) % 32 ? smallGrid : largeGrid;
    auto scratch = at::empty({blocks * 16}, row.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("row_fused", [row, scratch, output, stream, blocks, width]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return ACLRT_LAUNCH_KERNEL(row_fused)(blocks, stream, row.data_ptr(), scratch.data_ptr(), output.data_ptr(), width);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("argmax", &rowArgmax, pybind11::arg("self"), pybind11::arg("dim"), pybind11::arg("keepdim") = false);
}
