#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "selection_meta.h"
#include "aclrtlaunch_select_row.h"
#include "aclrtlaunch_select_singleton.h"
#include "aclrtlaunch_select_strided.h"

namespace {
uint32_t FormatFor(at::ScalarType dtype)
{
    switch (dtype) {
        case at::kByte:
        case at::kBool:
        case at::kUInt16:
        case at::kUInt32:
        case at::kUInt64:
            return 0;
        case at::kChar:
        case at::kShort:
        case at::kInt:
        case at::kLong:
            return 1;
        case at::kHalf: return 2;
        case at::kBFloat16: return 3;
        case at::kFloat: return 4;
        case at::kDouble: return 5;
        default: TORCH_CHECK(false, "Unsupported topk dtype: ", dtype);
    }
}

std::tuple<at::Tensor, at::Tensor> Run(at::Tensor input, int64_t take, int64_t dim,
                                       bool largest, bool sorted)
{
    c10::DeviceGuard guard(input.device());
    const int64_t rank = input.dim();
    const int64_t effectiveRank = std::max<int64_t>(rank, 1);
    TORCH_CHECK(dim >= -effectiveRank && dim < effectiveRank, "Dimension out of range");
    if (dim < 0) {
        dim += effectiveRank;
    }
    const int64_t extent = rank ? input.size(dim) : 1;
    TORCH_CHECK(take >= 0 && take <= extent, "selected index k out of range");
    auto shape = input.sizes().vec();
    if (rank) {
        shape[dim] = take;
    } else {
        take = 1;
    }
    auto values = at::empty(shape, input.options());
    auto indices = at::empty(shape, input.options().dtype(at::kLong));
    if (values.numel() == 0) {
        return {values, indices};
    }
    const int64_t rows = input.numel() / extent;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (extent == 1 && take == 1 && input.scalar_type() == at::kFloat && input.is_contiguous()) {
        const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(1 + (rows - 1) / 2048, 56));
        at_npu::native::OpCommand::RunOpApiV2("select_singleton", [input, values, indices, stream, rows, blocks]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(select_singleton)(blocks, stream, input.data_ptr(),
                values.data_ptr(), indices.data_ptr(), static_cast<uint64_t>(rows));
        });
        return {values, indices};
    }
    if (input.scalar_type() == at::kFloat && input.is_contiguous() && rank > 0 &&
        dim == rank - 1 && input.stride(dim) == 1 && rows <= 65535 &&
        (rows == 1 || sorted) &&
        extent <= 1024 && take <= 16 && largest) {
        at_npu::native::OpCommand::RunOpApiV2("select_row", [input, values, indices, stream, extent, take, sorted, rows]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(select_row)(static_cast<uint32_t>(rows), stream, input.data_ptr(), values.data_ptr(),
                indices.data_ptr(), static_cast<uint32_t>(extent), static_cast<uint32_t>(take),
                static_cast<uint32_t>(sorted));
        });
        return {values, indices};
    }
    SelectionMeta meta{};
    meta.rows = rows;
    meta.extent = extent;
    meta.take = take;
    meta.inner = 1;
    meta.axisStride = rank ? input.stride(dim) : 0;
    meta.width = input.element_size();
    meta.format = FormatFor(input.scalar_type());
    meta.largest = largest;
    meta.sorted = sorted;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (axis == dim || input.size(axis) == 1) continue;
        TORCH_CHECK(meta.dimensions < 64, "Too many non-singleton dimensions");
        meta.sizes[meta.dimensions] = input.size(axis);
        meta.strides[meta.dimensions] = input.stride(axis);
        ++meta.dimensions;
        if (axis > dim) meta.inner *= input.size(axis);
    }
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 56));
    at_npu::native::OpCommand::RunOpApiV2("select_strided", [input, values, indices, stream, meta, blocks]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(select_strided)(blocks, stream, input.data_ptr(),
            values.data_ptr(), indices.data_ptr(), &meta);
    });
    return {values, indices};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("run", &Run, pybind11::arg("self"), pybind11::arg("k"),
               pybind11::arg("dim") = -1, pybind11::arg("largest") = true,
               pybind11::arg("sorted") = true);
}
