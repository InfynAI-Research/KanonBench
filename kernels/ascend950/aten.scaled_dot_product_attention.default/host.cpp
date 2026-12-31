#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/aten/NPUGeneratorImpl.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include "tuning.h"
#include "aclrtlaunch_attention_stream.h"
#include "aclrtlaunch_attention_grouped.h"
#include "aclrtlaunch_attention_merge.h"
#include "aclrtlaunch_attention_generic.h"
#include "aclrtlaunch_attention_prefill.h"

namespace {
using at::Tensor;
using Shape = std::vector<int64_t>;

int64_t dimension(const Tensor& tensor, int64_t axis) {
    return axis < -tensor.dim() ? 1 : tensor.size(axis);
}

int64_t broadcastStride(const Tensor& tensor, int64_t axis) {
    return axis < -tensor.dim() || tensor.size(axis) == 1 ? 0 : tensor.stride(axis);
}

int64_t broadcast(int64_t left, int64_t right) {
    TORCH_CHECK(left == right || left == 1 || right == 1, "Incompatible attention dimensions");
    return left == 1 ? right : left;
}

int dtypeCode(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return 1;
        case at::kHalf: return 2;
        case at::kFloat: return 3;
        case at::kBool: return 5;
        default: TORCH_CHECK(false, "Unsupported attention dtype");
    }
}

bool alignedRows(const Tensor& tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0 &&
        tensor.stride(-1) == 1 && broadcastStride(tensor, -2) % 16 == 0 &&
        broadcastStride(tensor, -3) % 16 == 0 && broadcastStride(tensor, -4) % 16 == 0;
}

Tensor run(Tensor query, Tensor key, Tensor value, std::optional<Tensor> attnMask,
           double dropout, bool causal, std::optional<double> scale, bool gqa) {
    c10::DeviceGuard guard(query.device());
    Tensor mask = attnMask.value_or(Tensor());
    TORCH_CHECK(query.dim() >= 2 && key.dim() >= 2 && value.dim() >= 2, "Expected at least two dimensions");
    TORCH_CHECK(query.device() == key.device() && query.device() == value.device() &&
                (!mask.defined() || mask.device() == query.device()), "Attention device mismatch");
    TORCH_CHECK(query.scalar_type() == key.scalar_type() && query.scalar_type() == value.scalar_type() &&
                query.scalar_type() != at::kBool, "Invalid attention dtypes");
    TORCH_CHECK(dropout >= 0 && dropout <= 1, "Invalid dropout probability");
    const int64_t width = query.size(-1), outWidth = value.size(-1);
    const int64_t rows = query.size(-2), keys = key.size(-2);
    TORCH_CHECK(width == key.size(-1) && keys == value.size(-2), "Incompatible attention shapes");
    const double factor = scale.value_or(width ? 1.0 / std::sqrt(double(width)) : 1.0);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "NPU stream setup failed");
    }
    const bool simple = query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        query.scalar_type() == at::kBFloat16 && !causal && dropout == 0 &&
        width == outWidth && width > 0 && width <= 256 && width % 16 == 0 &&
        rows > 0 && keys > 0 && query.size(0) > 0 && query.size(1) > 0 &&
        query.size(0) == key.size(0) && query.size(0) == value.size(0) &&
        key.size(1) == value.size(1) && key.size(1) > 0 &&
        (query.size(1) == key.size(1) || (gqa && query.size(1) % key.size(1) == 0)) &&
        alignedRows(query) && alignedRows(key) && alignedRows(value) &&
        (keys == 1 || key.stride(2) == width) &&
        (keys == 1 || (value.stride(2) >= width && value.stride(2) - width < (1LL << 39))) &&
        (!mask.defined() || (mask.scalar_type() == at::kBool && mask.dim() <= 4 &&
          (dimension(mask, -1) == keys || dimension(mask, -1) == 1) &&
          (dimension(mask, -2) == rows || dimension(mask, -2) == 1) &&
          (dimension(mask, -3) == query.size(1) || dimension(mask, -3) == 1) &&
          (dimension(mask, -4) == query.size(0) || dimension(mask, -4) == 1)));
    if (simple) {
        const int64_t batches = query.size(0), heads = query.size(1), kvHeads = key.size(1);
        const int64_t valueStep = keys == 1 ? width : value.stride(2);
        const bool tuned = rows == 1 && valueStep > width && heads == kvHeads && !mask.defined();
        const bool grouped = rows == 1 && gqa && !mask.defined() && valueStep == width &&
            (heads / kvHeads) % 4 == 0;
        const int tile = tuned ? KANON_TUNE_TILE_S :
            (grouped && width % 64 == 0 && width <= 128 ? 64 : 32);
        const int64_t totalRows = batches * heads * rows;
        const int64_t tasksPerPartition = grouped ? totalRows / 4 : totalRows;
        const int64_t partitions = std::min<int64_t>((keys - 1) / tile + 1,
            grouped ? 1 + 55 / tasksPerPartition :
            (tuned ? KANON_TUNE_KV_SPLITS : (rows == 1 ? 3 : 1)));
        auto output = at::empty({batches, heads, rows, width}, query.options());
        if (rows > 1 && heads == kvHeads && valueStep == width && query.stride(2) > 0 &&
            mask.defined() && dimension(mask, -1) == keys && mask.stride(-1) == 1) {
            constexpr int64_t tileRows = 64;
            constexpr int64_t workspaceFloats = tileRows * tileRows * 3 / 2 + tileRows * 256;
            const int64_t tasks = batches * heads * ((rows - 1) / tileRows + 1);
            const int64_t cubeBlocks = std::min<int64_t>(28, tasks);
            auto exchange = at::empty({cubeBlocks, workspaceFloats}, query.options().dtype(at::kFloat));
            at_npu::native::OpCommand::RunOpApiV2("attention_prefill", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                return ACLRT_LAUNCH_KERNEL(attention_prefill)(cubeBlocks, stream,
                    query.data_ptr(), key.data_ptr(), value.data_ptr(), mask.data_ptr(),
                    output.data_ptr(), exchange.data_ptr(), batches, heads, rows, keys, width,
                    query.stride(0), query.stride(1), query.stride(2), key.stride(0), key.stride(1),
                    value.stride(0), value.stride(1), broadcastStride(mask, -4),
                    broadcastStride(mask, -3), broadcastStride(mask, -2), cubeBlocks, float(factor));
            });
            return output;
        }
        Tensor workspace;
        if (partitions > 1) {
            workspace = at::empty({totalRows, partitions, width + 8}, query.options().dtype(at::kFloat));
        }
        const int blocks = std::min<int64_t>(56, tasksPerPartition * partitions);
        const int mergeBlocks = std::min<int64_t>(56, totalRows);
        at_npu::native::OpCommand::RunOpApiV2("attention_stream", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            auto error = grouped ? ACLRT_LAUNCH_KERNEL(attention_grouped)(blocks, stream,
                query.data_ptr(), key.data_ptr(), value.data_ptr(), output.data_ptr(),
                workspace.defined() ? workspace.data_ptr() : nullptr,
                batches, heads, kvHeads, keys, width, partitions, float(factor),
                query.stride(0), query.stride(1), key.stride(0), key.stride(1),
                value.stride(0), value.stride(1)) :
                ACLRT_LAUNCH_KERNEL(attention_stream)(blocks, stream,
                query.data_ptr(), key.data_ptr(), value.data_ptr(), mask.defined() ? mask.data_ptr() : nullptr,
                output.data_ptr(), workspace.defined() ? workspace.data_ptr() : nullptr,
                batches, heads, kvHeads, rows, keys, width, partitions, tile, float(factor),
                query.stride(0), query.stride(1), query.stride(2), key.stride(0), key.stride(1),
                value.stride(0), value.stride(1), valueStep,
                mask.defined() ? broadcastStride(mask, -4) : 0, mask.defined() ? broadcastStride(mask, -3) : 0,
                mask.defined() ? broadcastStride(mask, -2) : 0, mask.defined() ? broadcastStride(mask, -1) : 0);
            if (error || partitions == 1) return error;
            return ACLRT_LAUNCH_KERNEL(attention_merge)(mergeBlocks, stream, workspace.data_ptr(),
                output.data_ptr(), totalRows, width, partitions);
        });
        return output;
    }
    const int64_t rank = std::max({query.dim(), key.dim(), value.dim(), mask.defined() ? mask.dim() : int64_t(0)});
    Shape shape(rank, 1), metadata;
    int64_t keyGroup = 1, valueGroup = 1;
    for (int64_t axis = -rank; axis < -2; ++axis) {
        int64_t querySize = dimension(query, axis), keySize = dimension(key, axis), valueSize = dimension(value, axis);
        int64_t size;
        if (axis == -3 && gqa && (querySize != keySize || querySize != valueSize)) {
            TORCH_CHECK(keySize > 0 && valueSize > 0 && querySize % keySize == 0 && querySize % valueSize == 0,
                        "Invalid grouped attention heads");
            keyGroup = querySize / keySize;
            valueGroup = querySize / valueSize;
            size = querySize;
        } else {
            size = broadcast(broadcast(querySize, keySize), valueSize);
        }
        if (mask.defined()) size = broadcast(size, dimension(mask, axis));
        shape[rank + axis] = size;
        metadata.insert(metadata.end(), {size, broadcastStride(query, axis), broadcastStride(key, axis),
                                        broadcastStride(value, axis), mask.defined() ? broadcastStride(mask, axis) : 0});
    }
    if (mask.defined()) {
        TORCH_CHECK((dimension(mask, -2) == 1 || dimension(mask, -2) == rows) &&
                    (dimension(mask, -1) == 1 || dimension(mask, -1) == keys), "Invalid attention mask shape");
    }
    shape[rank - 2] = rows;
    shape[rank - 1] = outWidth;
    auto output = at::empty(shape, query.options());
    if (!output.numel()) return output;
    const int64_t totalRows = output.numel() / outWidth;
    metadata.insert(metadata.end(), {query.stride(-2), query.stride(-1), key.stride(-2), key.stride(-1),
        value.stride(-2), value.stride(-1), mask.defined() ? broadcastStride(mask, -2) : 0,
        mask.defined() ? broadcastStride(mask, -1) : 0});
    auto meta = at::tensor(at::ArrayRef<int64_t>(metadata), query.options().dtype(at::kLong));
    uint64_t seed = 0, offset = 0;
    if (dropout > 0 && dropout < 1 && keys > 0) {
        auto generator = at_npu::detail::getDefaultNPUGenerator(query.get_device());
        auto* impl = generator.get<at_npu::NPUGeneratorImpl>();
        std::lock_guard<std::mutex> lock(impl->mutex_);
        std::tie(seed, offset) = impl->philox_engine_inputs((uint64_t(totalRows) * keys + 3) & ~uint64_t(3));
    }
    const int type = dtypeCode(query.scalar_type());
    const int maskType = mask.defined() ? dtypeCode(mask.scalar_type()) : 0;
    const int blocks = std::min<int64_t>(56, totalRows * ((outWidth - 1) / 64 + 1));
    at_npu::native::OpCommand::RunOpApiV2("attention_generic", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(attention_generic)(blocks, stream, query.data_ptr(), key.data_ptr(),
            value.data_ptr(), mask.defined() ? mask.data_ptr() : nullptr, output.data_ptr(), meta.data_ptr(),
            rank - 2, totalRows, rows, keys, width, outWidth, keyGroup, valueGroup, type, maskType,
            int(causal), float(factor), float(dropout), seed, offset);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("query"), py::arg("key"), py::arg("value"),
               py::arg("attn_mask") = py::none(), py::arg("dropout_p") = 0.0,
               py::arg("is_causal") = false, py::arg("scale") = py::none(), py::arg("enable_gqa") = false);
}
