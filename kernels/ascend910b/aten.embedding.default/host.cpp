#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include "embedding_meta.h"
#include "aclrtlaunch_embedding_row.h"
#include "aclrtlaunch_embedding_row_equal.h"
#include "aclrtlaunch_embedding_general.h"

#ifndef KANON_TUNE_ROW_CORES
#define KANON_TUNE_ROW_CORES 2
#endif

at::Tensor embedding(at::Tensor weight, at::Tensor indices, int64_t padding_idx,
                     bool scale_grad_by_freq, bool sparse) {
    TORCH_CHECK(weight.dim() == 2, "weight must be two-dimensional");
    TORCH_CHECK(indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
                "indices must be int32 or int64");
    TORCH_CHECK(weight.device() == indices.device(), "inputs must share a device");
    c10::DeviceGuard guard(weight.device());
    const int64_t width = weight.size(1);
    auto shape = indices.sizes().vec();
    shape.push_back(width);
    auto output = at::empty(shape, weight.options());
    if (output.numel() == 0) return output;

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                           reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
    if (weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
        weight.stride(1) == 1 && indices.scalar_type() == at::kLong &&
        indices.numel() == 1 && indices.is_contiguous() && width % 16 == 0 && aligned) {
        const uint32_t blocks = std::min<int64_t>({KANON_TUNE_ROW_CORES, 48, width / 16});
        if (blocks == 2 && width % 32 == 0 && width / 2 <= 8192) {
            const uint32_t halfWidth = static_cast<uint32_t>(width / 2);
            at_npu::native::OpCommand::RunOpApiV2("embedding_row_equal",
                [weight, indices, output, halfWidth, blocks, stream]() -> int {
                    if (c10_npu::check_dequeue_need_use(stream)) {
                        if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                    }
                    return ACLRT_LAUNCH_KERNEL(embedding_row_equal)(blocks, stream,
                        weight.data_ptr(), indices.data_ptr(), output.data_ptr(), halfWidth);
                });
            return output;
        }
        at_npu::native::OpCommand::RunOpApiV2("embedding_row",
            [weight, indices, output, width, blocks, stream]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                return ACLRT_LAUNCH_KERNEL(embedding_row)(blocks, stream, weight.data_ptr(),
                    indices.data_ptr(), output.data_ptr(), width);
            });
        return output;
    }

    EmbeddingMeta meta{};
    meta.rows = indices.numel();
    meta.width = width;
    meta.rowStride = weight.stride(0);
    meta.columnStride = weight.stride(1);
    meta.elementBytes = weight.element_size();
    meta.indexBytes = indices.element_size();
    TORCH_CHECK(indices.dim() <= 64, "index rank exceeds tensor dimension limit");
    if (indices.is_contiguous()) {
        meta.rank = 1;
        meta.sizes[0] = meta.rows;
        meta.strides[0] = 1;
    } else {
        for (int64_t axis = 0; axis < indices.dim(); ++axis) {
            if (indices.size(axis) == 1) continue;
            meta.sizes[meta.rank] = indices.size(axis);
            meta.strides[meta.rank++] = indices.stride(axis);
        }
    }
    const uint32_t blocks = (width * meta.elementBytes) % 32 == 0 &&
        meta.columnStride == 1 ? std::min<int64_t>(48, meta.rows) : 1;
    at_npu::native::OpCommand::RunOpApiV2("embedding_general",
        [weight, indices, output, meta, blocks, stream]() mutable -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(embedding_general)(blocks, stream, weight.data_ptr(),
                indices.data_ptr(), output.data_ptr(), &meta);
        });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("embedding", &embedding, py::arg("weight"), py::arg("indices"),
               py::arg("padding_idx") = -1, py::arg("scale_grad_by_freq") = false,
               py::arg("sparse") = false);
}
