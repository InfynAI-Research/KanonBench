#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DynamicCast.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <optional>
#include "aclrtlaunch_dense_pad.h"
#include "aclrtlaunch_permuted_pad.h"
#include "aclrtlaunch_general_pad.h"
#include "aclrtlaunch_strided_rows.h"
#include "tuning.h"

namespace {
template<class Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

int64_t ceilDiv(int64_t number, int64_t divisor) {
    return number / divisor + (number % divisor != 0);
}

bool suffixKernel(const at::Tensor& input, const at::Tensor& output, int64_t axis) {
    if (!input.numel() || !output.is_contiguous()) return false;
    int64_t width = 1;
    for (int64_t dim = input.dim() - 1; dim > axis; --dim) width *= input.size(dim);
    const int64_t length = input.size(axis);
    const int64_t expanded = output.size(axis);
    const int64_t slabs = input.numel() / length / width;
    if (input.is_contiguous()) {
        if (width % 8 || (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) ||
            (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31)) return false;
        constexpr uint32_t tileBytes = KANON_TUNE_TILE_BYTES;
        static_assert(tileBytes % 256 == 0 && tileBytes * 2 + 32768 <= 203161);
        const int64_t payload = length * width * 4;
        const int64_t suffix = (expanded - length) * width * 4;
        const int64_t payloadTiles = ceilDiv(payload, tileBytes);
        const int64_t perSlab = payloadTiles + ceilDiv(suffix, 32768);
        const uint32_t cores = std::min<int64_t>(KANON_TUNE_CORES, slabs * perSlab);
        enqueue("dense_pad", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(dense_pad)(cores, stream, input.data_ptr(), output.data_ptr(),
                slabs, payload, suffix, tileBytes, payloadTiles, perSlab);
        });
        return true;
    }
    if (input.stride(axis) != 1 || input.numel() < 8192 || width <= 1) return false;
    int64_t expected = length;
    for (int64_t dim = input.dim() - 1; dim >= 0; --dim) {
        if (dim == axis || input.size(dim) == 1) continue;
        if (input.stride(dim) != expected) return false;
        expected *= input.size(dim);
    }
    const int64_t tiles = slabs * ceilDiv(expanded, 64) * ceilDiv(width, 128);
    const uint32_t cores = std::min<int64_t>(56, tiles);
    enqueue("permuted_pad", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(permuted_pad)(cores, stream, input.data_ptr(), output.data_ptr(),
            length, expanded, width, slabs);
    });
    return true;
}

at::Tensor run(at::Tensor input, const std::vector<int64_t>& pad,
               const std::string& mode, std::optional<double> value) {
    c10::DeviceGuard guard(input.device());
    const int64_t rank = input.dim();
    const int64_t pairs = pad.size() / 2;
    TORCH_CHECK(pad.size() % 2 == 0 && pairs <= rank, "Invalid padding length");
    const int64_t kind = mode == "constant" ? 0 : mode == "replicate" ? 1 :
                         mode == "reflect" ? 2 : mode == "circular" ? 3 : -1;
    TORCH_CHECK(kind >= 0, "Unsupported padding mode");
    const double scalar = value.value_or(0.0);
    if (kind) {
        TORCH_CHECK(scalar == 0.0 && pairs >= 1 && pairs <= 3 &&
                    (rank == pairs + 1 || rank == pairs + 2), "Invalid nonconstant padding");
    }
    auto shape = input.sizes().vec();
    int64_t suffixAxis = -1;
    bool suffixOnly = !kind && scalar == 0.0 && input.scalar_type() == at::kFloat;
    bool positive = false;
    bool lastOnly = true;
    for (int64_t pair = 0; pair < pairs; ++pair) {
        const int64_t axis = rank - 1 - pair;
        const int64_t before = pad[2 * pair];
        const int64_t after = pad[2 * pair + 1];
        if (!before && !after) continue;
        const int64_t size = shape[axis];
        const __int128 extent = static_cast<__int128>(size) + before + after;
        TORCH_CHECK(extent >= 0 && extent <= INT64_MAX, "Invalid padded extent");
        if (!kind) {
            TORCH_CHECK(static_cast<__int128>(size) + std::min<int64_t>(before, 0) +
                        std::min<int64_t>(after, 0) >= 0, "Cropping exceeds input size");
        } else if (kind == 2) {
            TORCH_CHECK(before < size && after < size, "Reflection padding exceeds input");
        } else if (kind == 3) {
            TORCH_CHECK(before <= size && after <= size, "Circular padding wraps more than once");
        }
        shape[axis] = static_cast<int64_t>(extent);
        positive |= before > 0 || after > 0;
        lastOnly &= pair == 0;
        suffixOnly &= before == 0 && after > 0 && suffixAxis < 0;
        suffixAxis = axis;
    }
    if (kind == 1 || kind == 2) {
        for (int64_t axis = rank - pairs - 1; axis < rank; ++axis) {
            TORCH_CHECK(input.size(axis) > 0, "Empty non-batch dimension");
        }
    }
    auto format = kind == 3 ? at::MemoryFormat::Contiguous : input.suggest_memory_format();
    at::Tensor output;
    if (!kind && !positive && input.is_non_overlapping_and_dense() && shape == input.sizes().vec()) {
        output = at::empty_strided(shape, input.strides(), input.options());
    } else {
        output = at::empty(shape, input.options().memory_format(format));
    }
    const int64_t count = output.numel();
    if (!count) return output;
    if (suffixOnly && suffixAxis >= 0 && suffixKernel(input, output, suffixAxis)) return output;

    alignas(16) uint64_t bits[2] = {};
    if (!kind && positive) c10::cast_and_store<double>(input.scalar_type(), bits, scalar);
    const uint64_t fill = bits[0];
    if (!kind && lastOnly && rank >= 2 && input.scalar_type() == at::kFloat &&
        output.is_contiguous() && shape.back() <= 1024 && input.numel() > 0) {
        const int64_t width = input.size(-1);
        const int64_t expanded = shape.back();
        const int64_t rows = count / expanded;
        const int64_t colStride = input.stride(-1);
        int64_t rowStride = 0;
        int64_t span = 1;
        bool regular = true;
        for (int64_t axis = rank - 2; axis >= 0; --axis) {
            if (input.size(axis) == 1) continue;
            if (span == 1) rowStride = input.stride(axis);
            regular &= input.stride(axis) == span * rowStride;
            span *= input.size(axis);
        }
        if (regular) {
            const int64_t before = pairs ? pad[0] : 0;
            const uint32_t cores = std::min<int64_t>(expanded <= 256 ? 32 : 16, rows);
            enqueue("strided_rows", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(strided_rows)(cores, stream, input.data_ptr(), output.data_ptr(),
                    rows, width, expanded, rowStride, colStride, before, static_cast<uint32_t>(fill));
            });
            return output;
        }
    }
    std::vector<int64_t> axes(rank);
    std::iota(axes.begin(), axes.end(), 0);
    std::sort(axes.begin(), axes.end(), [&](int64_t first, int64_t second) {
        return output.stride(first) < output.stride(second);
    });
    std::vector<int64_t> meta;
    meta.reserve(rank * 5 + 1);
    for (int64_t axis : axes) {
        const int64_t pair = rank - 1 - axis;
        meta.insert(meta.end(), {shape[axis], input.size(axis), input.stride(axis),
            pair < pairs ? pad[2 * pair] : 0, pair < pairs ? pad[2 * pair + 1] : 0});
    }
    if (meta.empty()) meta.push_back(0);
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    const int64_t bytes = input.element_size();
    const int64_t words = input.is_complex() ? 2 : 1;
    const int64_t wordBytes = bytes / words;
    const uint32_t cores = std::min<int64_t>(56, ceilDiv(count, 4096 / bytes));
    enqueue("general_pad", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(general_pad)(cores, stream, input.data_ptr(), output.data_ptr(),
            metadata.data_ptr(), count, rank, kind, wordBytes, words, fill);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("pad"),
               pybind11::arg("mode") = "constant", pybind11::arg("value") = pybind11::none());
}
