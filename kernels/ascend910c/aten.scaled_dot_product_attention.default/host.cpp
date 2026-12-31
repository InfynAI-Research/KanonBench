#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <vector>
#include "aclrtlaunch_attention_stream.h"
#include "aclrtlaunch_attention_prefill.h"
#include "aclrtlaunch_attention_gqa.h"
#include "aclrtlaunch_attention_merge.h"
#include "aclrtlaunch_attention_general.h"
#include "tuning.h"

using at::Tensor;
using OptionalTensor = std::optional<Tensor>;
namespace py = pybind11;

static int64_t extent(const Tensor &tensor, int64_t axis) {
    return axis < -tensor.dim() ? 1 : tensor.size(axis);
}

static int64_t broadcastStride(const Tensor &tensor, int64_t axis) {
    return extent(tensor, axis) == 1 ? 0 : tensor.stride(axis);
}

static int64_t broadcast(int64_t left, int64_t right) {
    TORCH_CHECK(left == right || left == 1 || right == 1, "Incompatible attention dimensions");
    return left == 1 ? right : left;
}

static int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return 0;
        case at::kHalf: return 1;
        case at::kFloat: return 2;
        case at::kBool: return 4;
        default: TORCH_CHECK(false, "Unsupported attention dtype");
    }
}

static bool streamLayout(const Tensor &query, const Tensor &key, const Tensor &value,
                         const OptionalTensor &mask, double dropout, bool causal, bool gqa) {
    if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
        query.scalar_type() != at::kBFloat16 || dropout != 0.0 || causal ||
        query.stride(3) != 1 || key.stride(3) != 1 || value.stride(3) != 1 ||
        query.size(3) <= 0 || query.size(3) > 256 || query.size(3) % 16 ||
        value.size(3) != query.size(3) || key.size(2) <= 0 || query.size(2) <= 0 ||
        query.size(0) != key.size(0) || query.size(0) != value.size(0) ||
        key.size(1) <= 0 || key.size(1) != value.size(1) || query.size(1) <= 0) return false;
    if (query.size(1) != key.size(1) &&
        (!gqa || query.size(2) != 1 || query.size(1) % key.size(1) || mask ||
         key.stride(2) != key.size(3) || value.stride(2) != value.size(3))) return false;
    if (mask) {
        if (mask->scalar_type() != at::kBool || mask->dim() > 4 || broadcastStride(*mask, -1) > 1)
            return false;
        for (int64_t axis = -4; axis < 0; ++axis) {
            int64_t size = extent(*mask, axis);
            if (size != 1 && size != (axis == -1 ? key.size(2) : query.size(axis))) return false;
        }
    }
    return true;
}

static Tensor streamAttention(Tensor query, Tensor key, Tensor value, OptionalTensor mask,
                              float scale, aclrtStream stream) {
    const int64_t batches = query.size(0), heads = query.size(1), kvHeads = key.size(1);
    const int64_t queries = query.size(2), keys = key.size(2);
    const int32_t width = query.size(3);
    if (mask && queries > 1 && heads == kvHeads && width % 64 == 0 &&
        key.stride(2) == width && value.stride(2) == width) {
        auto output = at::empty(query.sizes(), query.options());
        const int64_t tasks = batches * heads * ((queries + 31) / 32);
        if (!tasks) return output;
        const int32_t blocks = std::min<int64_t>(24, tasks);
        constexpr int64_t coreBytes = 32 * 64 * 6 + 32 * 256 * 4;
        auto workspace = at::empty({blocks, coreBytes}, query.options().dtype(at::kByte));
        const int64_t maskBatch = broadcastStride(*mask, -4);
        const int64_t maskHead = broadcastStride(*mask, -3);
        const int64_t maskRow = broadcastStride(*mask, -2);
        const int64_t maskKey = broadcastStride(*mask, -1);
        at_npu::native::OpCommand::RunOpApiV2("attention_prefill", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            return ACLRT_LAUNCH_KERNEL(attention_prefill)(blocks, stream,
                query.data_ptr(), key.data_ptr(), value.data_ptr(), mask->data_ptr(),
                output.data_ptr(), workspace.data_ptr(), batches, heads, queries, keys,
                width, blocks, scale, query.stride(0), query.stride(1), query.stride(2),
                key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                maskBatch, maskHead, maskRow, maskKey);
        });
        return output;
    }
    const int64_t ratio = heads / kvHeads;
    if (queries == 1 && !mask && width % 64 == 0 && ratio >= 4 && ratio <= 16) {
        auto output = at::empty(query.sizes(), query.options());
        const int64_t groups = batches * kvHeads;
        if (!groups) return output;
        const int64_t rows = batches * heads;
        const int64_t tiles = 1 + (keys - 1) / 256;
        const int32_t splits = std::min<int64_t>({8, tiles, 1 + 23 / groups});
        const int32_t blocks = std::min<int64_t>(24, groups * splits);
        constexpr int64_t coreBytes = 16 * 256 * 10;
        auto workspace = at::empty({blocks, coreBytes}, query.options().dtype(at::kByte));
        Tensor partials;
        if (splits > 1) partials = at::empty({rows, splits, width + 8}, query.options().dtype(at::kFloat));
        at_npu::native::OpCommand::RunOpApiV2("attention_gqa", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            auto error = ACLRT_LAUNCH_KERNEL(attention_gqa)(blocks, stream,
                query.data_ptr(), key.data_ptr(), value.data_ptr(), output.data_ptr(),
                splits > 1 ? partials.data_ptr() : nullptr, workspace.data_ptr(),
                groups, kvHeads, keys, static_cast<int32_t>(ratio), width, splits, blocks, scale,
                query.stride(0), query.stride(1), key.stride(0), key.stride(1),
                value.stride(0), value.stride(1));
            if (error || splits == 1) return error;
            return ACLRT_LAUNCH_KERNEL(attention_merge)(std::min<int64_t>(48, rows), stream,
                partials.data_ptr(), output.data_ptr(), rows, width, splits);
        });
        return output;
    }
    const bool decode = queries == 1 && heads == kvHeads;
    const int64_t maskKey = mask ? broadcastStride(*mask, -1) : 0;
    const bool wideMaskTile = decode && maskKey == 1 && width <= 128 && keys >= 64;
    const bool wideDecodeTile = decode && !mask && width > 128 && width <= 256 && keys >= 48;
    const int32_t tile = wideMaskTile ? 64 : wideDecodeTile ? 48 :
        (decode ? KANON_TUNE_TILE_N : 32);
    const int32_t subgroup = decode ? 1 : 4;
    const int64_t span = queries == 1 ? heads / kvHeads : queries;
    const int64_t groups = (span + subgroup - 1) / subgroup;
    const int64_t tasks = batches * kvHeads * groups;
    auto output = at::empty(query.sizes(), query.options());
    if (!tasks) return output;
    const int64_t rows = batches * heads * queries;
    const bool sevenSplits = decode && !mask && tile == 48 && tasks > 0 &&
        tasks * 2 < 48 && tasks * 7 <= 3 * 48 && (keys + tile - 1) / tile >= 7;
    const int64_t requested = sevenSplits ? 7 : decode ? KANON_TUNE_KV_SPLITS :
        (queries == 1 ? std::min<int64_t>(8, (48 + tasks - 1) / tasks) : 1);
    const int32_t splits = std::min<int64_t>(requested, (keys + tile - 1) / tile);
    const uint32_t blocks = std::min<int64_t>(48, tasks * splits);
    Tensor partials;
    if (splits > 1) partials = at::empty({rows, splits, width + 8}, query.options().dtype(at::kFloat));
    const int64_t maskBatch = mask ? broadcastStride(*mask, -4) : 0;
    const int64_t maskHead = mask ? broadcastStride(*mask, -3) : 0;
    const int64_t maskRow = mask ? broadcastStride(*mask, -2) : 0;
    at_npu::native::OpCommand::RunOpApiV2("attention_stream", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        auto error = ACLRT_LAUNCH_KERNEL(attention_stream)(blocks, stream,
            query.data_ptr(), key.data_ptr(), value.data_ptr(), mask ? mask->data_ptr() : nullptr,
            output.data_ptr(), splits > 1 ? partials.data_ptr() : nullptr,
            batches, heads, kvHeads, queries, keys, width, tile, splits, subgroup, scale,
            query.stride(0), query.stride(1), query.stride(2),
            key.stride(0), key.stride(1), key.stride(2),
            value.stride(0), value.stride(1), value.stride(2),
            maskBatch, maskHead, maskRow, maskKey);
        if (error || splits == 1) return error;
        return ACLRT_LAUNCH_KERNEL(attention_merge)(std::min<int64_t>(48, rows), stream,
            partials.data_ptr(), output.data_ptr(), rows, width, splits);
    });
    return output;
}

static Tensor generalAttention(Tensor query, Tensor key, Tensor value, OptionalTensor mask,
                               double dropout, bool causal, double scale, bool gqa,
                               aclrtStream stream) {
    const int64_t rank = std::max({query.dim(), key.dim(), value.dim(), mask ? mask->dim() : 0L});
    const int64_t queries = query.size(-2), keys = key.size(-2);
    const int64_t width = query.size(-1), valueWidth = value.size(-1);
    std::vector<int64_t> shape, meta;
    int64_t keyGroup = 1, valueGroup = 1;
    for (int64_t axis = -rank; axis < -2; ++axis) {
        int64_t size = extent(query, axis);
        if (axis == -3 && gqa && size > 0) {
            int64_t keyHeads = extent(key, axis), valueHeads = extent(value, axis);
            TORCH_CHECK(keyHeads > 0 && valueHeads > 0 && size % keyHeads == 0 &&
                        size % valueHeads == 0, "Invalid grouped attention head counts");
            keyGroup = size / keyHeads;
            valueGroup = size / valueHeads;
        } else {
            size = broadcast(size, broadcast(extent(key, axis), extent(value, axis)));
        }
        if (mask) size = broadcast(size, extent(*mask, axis));
        shape.push_back(size);
        meta.insert(meta.end(), {size, broadcastStride(query, axis), broadcastStride(key, axis),
                                 broadcastStride(value, axis), mask ? broadcastStride(*mask, axis) : 0});
    }
    if (mask) {
        TORCH_CHECK(broadcast(queries, extent(*mask, -2)) == queries &&
                    broadcast(keys, extent(*mask, -1)) == keys, "Invalid attention mask shape");
    }
    shape.push_back(queries);
    shape.push_back(valueWidth);
    Tensor output = at::empty(shape, query.options());
    if (!output.numel()) return output;
    meta.insert(meta.end(), {query.stride(-2), query.stride(-1), key.stride(-2), key.stride(-1),
                             value.stride(-2), value.stride(-1), mask ? broadcastStride(*mask, -2) : 0,
                             mask ? broadcastStride(*mask, -1) : 0, keyGroup, valueGroup});
    Tensor metadata = at::tensor(at::ArrayRef<int64_t>(meta), query.options().dtype(at::kLong));
    const int64_t rows = output.numel() / valueWidth;
    const int32_t dtype = typeCode(query.scalar_type());
    const int32_t maskType = mask ? typeCode(mask->scalar_type()) : -1;
    uint64_t seed = 0;
    if (dropout > 0.0 && dropout < 1.0) {
        static thread_local std::mt19937_64 generator(std::random_device{}());
        seed = generator();
    }
    const uint32_t blocks = std::min<int64_t>(48, rows * ((valueWidth + 63) / 64));
    at_npu::native::OpCommand::RunOpApiV2("attention_general", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        return ACLRT_LAUNCH_KERNEL(attention_general)(blocks, stream, query.data_ptr(),
            key.data_ptr(), value.data_ptr(), mask ? mask->data_ptr() : nullptr,
            output.data_ptr(), metadata.data_ptr(), rank - 2, rows, queries, keys, width,
            valueWidth, dtype, maskType, static_cast<int32_t>(causal), static_cast<float>(scale),
            static_cast<float>(dropout), seed);
    });
    return output;
}

static Tensor run(Tensor query, Tensor key, Tensor value, OptionalTensor mask, double dropout,
                  bool causal, std::optional<double> scale, bool gqa) {
    TORCH_CHECK(query.dim() >= 2 && key.dim() >= 2 && value.dim() >= 2, "Attention requires matrices");
    TORCH_CHECK(query.scalar_type() == key.scalar_type() && query.scalar_type() == value.scalar_type() &&
                query.size(-1) == key.size(-1) && key.size(-2) == value.size(-2),
                "Incompatible attention inputs");
    TORCH_CHECK(query.device() == key.device() && query.device() == value.device() &&
                (!mask || query.device() == mask->device()), "Attention device mismatch");
    TORCH_CHECK(dropout >= 0.0 && dropout <= 1.0, "Invalid dropout probability");
    c10::DeviceGuard guard(query.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    double factor = scale.value_or(query.size(-1) ? 1.0 / std::sqrt(double(query.size(-1))) : 1.0);
    if (streamLayout(query, key, value, mask, dropout, causal, gqa))
        return streamAttention(query, key, value, mask, static_cast<float>(factor), stream);
    return generalAttention(query, key, value, mask, dropout, causal, factor, gqa, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("query"), py::arg("key"), py::arg("value"),
               py::arg("attn_mask") = py::none(), py::arg("dropout_p") = 0.0,
               py::arg("is_causal") = false, py::arg("scale") = py::none(),
               py::arg("enable_gqa") = false);
}
