#include <algorithm>
#include <torch/extension.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "embedding_meta.h"
#include "row_config.h"
#include "aclrtlaunch_embedding_row_direct.h"
#include "aclrtlaunch_embedding_row_dma.h"
#include "aclrtlaunch_embedding_general.h"

namespace {

at::Tensor embedding(const at::Tensor &weight, const at::Tensor &indices,
                     int64_t padding_idx, bool scale_grad_by_freq, bool sparse)
{
    TORCH_CHECK(weight.dim() == 2, "weight must be 2-D");
    TORCH_CHECK(indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
                "indices must be int32 or int64");
    TORCH_CHECK(weight.device() == indices.device(), "embedding inputs must share a device");
    const c10::DeviceGuard guard(weight.device());
    auto shape = indices.sizes().vec();
    shape.push_back(weight.size(1));
    auto output = at::empty(shape, weight.options());
    if (output.numel() == 0) {
        return output;
    }
    const int64_t rowBytes = weight.size(1) * static_cast<int64_t>(weight.element_size());
    const bool single = indices.numel() == 1 && indices.scalar_type() == at::kLong &&
                        weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
                        weight.size(1) % 128 == 0 &&
                        reinterpret_cast<uintptr_t>(weight.data_ptr()) % 32 == 0 &&
                        reinterpret_cast<uintptr_t>(output.data_ptr()) % 32 == 0;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "Embedding stream binding failed with code ", status);
    }
    if (single) {
        const uint32_t blocks = std::min<int64_t>({KANON_TUNE_ROW_CORES, rowBytes / 256, 48});
        at_npu::native::OpCommand::RunOpApiV2("EmbeddingRowDma",
            [weight, indices, output, stream, blocks, rowBytes]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    const aclError status = aclrtUseStreamResInCurrentThread(stream);
                    if (status != ACL_SUCCESS) {
                        return status;
                    }
                }
                if (rowBytes <= 16384) {
                    return ACLRT_LAUNCH_KERNEL(embedding_row_direct)(
                        1, stream, weight.data_ptr(), indices.data_ptr(), output.data_ptr(), rowBytes);
                }
                const aclError status = ACLRT_LAUNCH_KERNEL(embedding_row_dma)(
                    blocks, stream, weight.data_ptr(), indices.data_ptr(), output.data_ptr(), rowBytes);
                return status;
            });
        return output;
    }
    EmbeddingMeta meta{};
    meta.rows = indices.numel();
    meta.rowBytes = rowBytes;
    meta.rowStride = weight.size(0) == 1 ? 0 : weight.stride(0) * weight.element_size();
    meta.featureStride = weight.size(1) == 1 ? 1 : weight.stride(1);
    meta.tilesPerRow = 1 + (rowBytes - 1) / 32768;
    meta.elementBytes = weight.element_size();
    meta.indexBytes = indices.element_size();
    meta.contiguousIndices = indices.is_contiguous();
    if (!meta.contiguousIndices) {
        for (int64_t axis = 0; axis < indices.dim(); ++axis) {
            if (indices.size(axis) > 1) {
                meta.sizes[meta.rank] = indices.size(axis);
                meta.strides[meta.rank++] = indices.stride(axis);
            }
        }
    }
    const uint32_t blocks = std::min<int64_t>(48, meta.rows * meta.tilesPerRow);
    at_npu::native::OpCommand::RunOpApiV2("EmbeddingGeneral",
        [weight, indices, output, stream, blocks, meta]() mutable -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                const aclError status = aclrtUseStreamResInCurrentThread(stream);
                if (status != ACL_SUCCESS) {
                    return status;
                }
            }
            const aclError status = ACLRT_LAUNCH_KERNEL(embedding_general)(
                blocks, stream, weight.data_ptr(), indices.data_ptr(), output.data_ptr(), &meta);
            return status;
        });
    return output;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("embedding", &embedding, pybind11::arg("weight"), pybind11::arg("indices"),
               pybind11::arg("padding_idx") = -1, pybind11::arg("scale_grad_by_freq") = false,
               pybind11::arg("sparse") = false);
}
