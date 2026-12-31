#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include "rows.h"
#include "aclrtlaunch_copy_slabs.h"
#include "aclrtlaunch_compact_rows.h"
#include "aclrtlaunch_copy_indexed.h"

namespace {
using Tensor = at::Tensor;

struct Axis {
    int64_t size, source, destination;
};

std::vector<Axis> layout(const Tensor& dst, const Tensor& src) {
    const int64_t shift = dst.dim() - src.dim();
    TORCH_CHECK(shift >= 0, "source rank exceeds destination rank");
    std::vector<Axis> axes;
    for (int64_t dim = dst.dim() - 1; dim >= 0; --dim) {
        const int64_t sourceDim = dim - shift;
        const int64_t size = dst.size(dim);
        const int64_t extent = sourceDim < 0 ? 1 : src.size(sourceDim);
        TORCH_CHECK(extent == 1 || extent == size, "incompatible copy dimensions");
        if (size == 1) continue;
        const int64_t source = extent == 1 ? 0 : src.stride(sourceDim);
        const int64_t destination = dst.stride(dim);
        if (!axes.empty() && axes.back().source * axes.back().size == source &&
            axes.back().destination * axes.back().size == destination) {
            axes.back().size *= size;
        } else {
            axes.push_back({size, source, destination});
        }
    }
    if (axes.empty()) axes.push_back({1, 1, 1});
    return axes;
}

bool sameValues(const Tensor& dst, const Tensor& src) {
    return dst.scalar_type() == src.scalar_type() && dst.is_neg() == src.is_neg() &&
           dst.is_conj() == src.is_conj();
}

bool tryDirect(const Tensor& dst, const Tensor& src, const std::vector<Axis>& axes,
               aclrtStream stream) {
    if (!sameValues(dst, src) || axes.size() > 2 || axes[0].source != 1 ||
        axes[0].destination != 1) return false;
    const int64_t bytes = dst.element_size();
    const int64_t width = axes[0].size;
    const int64_t slabs = axes.size() == 2 ? axes[1].size : 1;
    const int64_t source = axes.size() == 2 ? axes[1].source : width;
    const int64_t destination = axes.size() == 2 ? axes[1].destination : width;
    if (destination < width) return false;
    if (bytes == 2 && width <= 128 && destination == width && source > width &&
        source <= 2 * width && slabs >= 32) {
        const int64_t capacity = std::min<int64_t>(8192 / width, 16384 / source);
        const int64_t target = 1 + (slabs - 1) / 48;
        const int64_t quantum = 128 / std::gcd<int64_t>(128, width);
        const uint32_t tileRows = std::min<int64_t>(capacity, ((target + quantum - 1) / quantum) * quantum);
        const uint32_t cores = std::min<int64_t>(48, 1 + (slabs - 1) / tileRows);
        at_npu::native::OpCommand::RunOpApiV2("compact_rows", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            return ACLRT_LAUNCH_KERNEL(compact_rows)(cores, stream, src.data_ptr(), dst.data_ptr(),
                slabs, static_cast<uint32_t>(width), static_cast<uint32_t>(source), tileRows);
        });
        return true;
    }
    const int64_t slabBytes = width * bytes;
    if (axes.size() == 1 &&
        ((reinterpret_cast<uintptr_t>(src.data_ptr()) | reinterpret_cast<uintptr_t>(dst.data_ptr())) & 31) == 0) {
        constexpr int64_t dmaBytes = 32;
        constexpr int64_t residentBytes = 2 * 32768;
        const int64_t blocks = 1 + (slabBytes - 1) / dmaBytes;
        const uint32_t denseCores = static_cast<uint32_t>(std::min<int64_t>(48, 1 + (slabBytes - 1) / 256));
        const int64_t blocksPerCore = blocks / denseCores;
        const int64_t extraBlocks = blocks % denseCores;
        const int64_t maxBlocks = blocksPerCore + (extraBlocks != 0);
        if (maxBlocks <= residentBytes / dmaBytes) {
            const uint32_t denseBytes = static_cast<uint32_t>(maxBlocks * dmaBytes);
            at_npu::native::OpCommand::RunOpApiV2("copy_slabs", [=]() -> int {
                if (c10_npu::check_dequeue_need_use(stream))
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                return ACLRT_LAUNCH_KERNEL(copy_slabs)(denseCores, stream, src.data_ptr(), dst.data_ptr(),
                    slabBytes, blocksPerCore, extraBlocks, int64_t{0}, static_cast<int64_t>(denseCores), denseBytes);
            });
            return true;
        }
    }
    const int64_t srcPitch = source * bytes, dstPitch = destination * bytes;
    const int64_t needed = 1 + (slabBytes - 1) / (1 + 47 / slabs);
    const uint32_t tileBytes = std::min<int64_t>(32768, ((needed + 255) / 256) * 256);
    const int64_t chunks = 1 + (slabBytes - 1) / tileBytes;
    const int64_t tasks = slabs * chunks;
    const uint32_t cores = std::min<int64_t>(48, tasks);
    at_npu::native::OpCommand::RunOpApiV2("copy_slabs", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        return ACLRT_LAUNCH_KERNEL(copy_slabs)(cores, stream, src.data_ptr(), dst.data_ptr(),
            slabBytes, srcPitch, dstPitch, chunks, tasks, tileBytes);
    });
    return true;
}

int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kByte: return 0;
        case at::kChar: return 1;
        case at::kShort: return 2;
        case at::kInt: return 3;
        case at::kLong: return 4;
        case at::kHalf: return 5;
        case at::kFloat: return 6;
        case at::kDouble: return 7;
        case at::kBool: return 8;
        case at::kBFloat16: return 9;
        case at::kComplexFloat: return 10;
        case at::kComplexDouble: return 11;
        case at::kComplexHalf: return 12;
        default: TORCH_CHECK(false, "unsupported copy dtype: ", type);
    }
}

void dispatch(const Tensor& dst, const Tensor& src, aclrtStream stream, bool serial) {
    if (!serial && tryRows(dst, src, stream)) return;
    const auto axes = layout(dst, src);
    if (!serial && tryDirect(dst, src, axes, stream)) return;
    const int64_t count = dst.numel();
    const int64_t rank = axes.size();
    const uint32_t cores = serial ? 1 : std::min<int64_t>(48, 1 + (count - 1) / 256);
    const int32_t sourceType = typeCode(src.scalar_type());
    const int32_t destinationType = typeCode(dst.scalar_type());
    const int32_t flags = (src.is_neg() ? 1 : 0) | (dst.is_neg() ? 2 : 0) |
                          (src.is_conj() ? 4 : 0) | (dst.is_conj() ? 8 : 0);
    const int32_t rawBytes = sameValues(dst, src) ? dst.element_size() : 0;
    TORCH_CHECK(rawBytes || (sourceType != 7 && sourceType != 11 &&
                            destinationType != 7 && destinationType != 11),
                "FP64 conversion requires a separate native route");
    std::array<Axis, 4> small{};
    Tensor metadata;
    if (rank <= 4) {
        std::copy(axes.begin(), axes.end(), small.begin());
    } else {
        std::vector<int64_t> meta;
        meta.reserve(rank * 3);
        for (const auto& axis : axes) {
            meta.push_back(axis.size);
            meta.push_back(axis.source);
            meta.push_back(axis.destination);
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), dst.options().dtype(at::kLong));
    }
    at_npu::native::OpCommand::RunOpApiV2("copy_indexed", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        return ACLRT_LAUNCH_KERNEL(copy_indexed)(cores, stream, src.data_ptr(), dst.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, count, rank, sourceType,
            destinationType, flags, rawBytes,
            small[0].size, small[0].source, small[0].destination,
            small[1].size, small[1].source, small[1].destination,
            small[2].size, small[2].source, small[2].destination,
            small[3].size, small[3].source, small[3].destination);
    });
}

Tensor run(Tensor dst, const Tensor& src, bool nonBlocking) {
    TORCH_CHECK(dst.device() == src.device() && dst.device().type() == c10::DeviceType::PrivateUse1,
                "copy requires tensors on the same NPU");
    TORCH_CHECK(dst.layout() == at::kStrided && src.layout() == at::kStrided,
                "copy requires strided tensors");
    if (dst.is_same(src)) return dst;
    if (dst.numel() == 0) {
        layout(dst, src);
        return dst;
    }
    const bool alias = dst.is_alias_of(src);
    if (alias && sameValues(dst, src) && dst.data_ptr() == src.data_ptr() &&
        dst.sizes().equals(src.sizes()) && dst.strides().equals(src.strides())) return dst;
    at::assert_no_internal_overlap(dst);
    if (alias) at::assert_no_partial_overlap(dst, src);
    c10::DeviceGuard guard(dst.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    if (!alias && tryRows(dst, src, stream)) return dst;
    const bool uncertain = at::has_internal_overlap(dst) == at::MemOverlap::TooHard;
    bool serial = false;
    if (uncertain) {
        std::vector<std::pair<int64_t, int64_t>> dimensions;
        for (int64_t dim = 0; dim < dst.dim(); ++dim)
            if (dst.size(dim) > 1) dimensions.emplace_back(dst.stride(dim), dst.size(dim));
        std::sort(dimensions.begin(), dimensions.end());
        int64_t span = 1;
        for (const auto& dimension : dimensions) {
            if (dimension.first < span) serial = true;
            span += (dimension.second - 1) * dimension.first;
        }
    }
    if (alias && at::get_overlap_status(dst, src) != at::MemOverlapStatus::No) {
        layout(dst, src);
        auto staged = at::empty(src.sizes(), src.options());
        dispatch(staged, src, stream, false);
        dispatch(dst, staged, stream, serial);
    } else {
        dispatch(dst, src, stream, serial);
    }
    return dst;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("src"),
               pybind11::arg("non_blocking") = false);
}
