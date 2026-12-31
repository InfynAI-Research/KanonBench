#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <ATen/MemoryOverlap.h>
#include <array>
#include "types.h"
#include "transfer.h"
#include "aclrtlaunch_slab_copy.h"
#include "aclrtlaunch_compact_records.h"
#include "aclrtlaunch_strided_copy.h"

static int32_t kindOf(at::ScalarType type) {
    switch (type) {
        case at::kByte: return Byte;
        case at::kChar: return Char;
        case at::kShort: return Short;
        case at::kInt: return Int;
        case at::kLong: return Long;
        case at::kHalf: return Half;
        case at::kFloat: return Float;
        case at::kDouble: return Double;
        case at::kBool: return Bool;
        case at::kBFloat16: return BFloat;
        case at::kUInt16: return UShort;
        case at::kUInt32: return UInt;
        case at::kUInt64: return ULong;
        case at::kComplexHalf: return ComplexHalf;
        case at::kComplexFloat: return ComplexFloat;
        case at::kComplexDouble: return ComplexDouble;
        default: return Raw;
    }
}

template <typename Launch>
static void enqueue(const char* name, aclrtStream stream, Launch launch) {
    at_npu::native::OpCommand::RunOpApiV2(name, [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch();
    });
}

static bool tryCompact(const at::Tensor& dst, const at::Tensor& src,
                       const std::vector<int64_t>& dims, aclrtStream stream) {
    if (dims.empty() || dims.size() > 6 || dims[1] != 1 || dims[2] != 1) return false;
    const int64_t width = dims[0];
    const int64_t slabs = dims.size() == 6 ? dims[3] : 1;
    const int64_t srcStride = slabs == 1 ? width : dims[4];
    const int64_t dstStride = slabs == 1 ? width : dims[5];
    if (dstStride < width) return false;
    const int64_t count = dst.numel();
    if (dst.scalar_type() == at::kBFloat16 && width < 16 && (width & (width - 1)) == 0 &&
        dstStride == width && srcStride > width && srcStride <= 2 * width) {
        const int32_t shift = __builtin_ctzll(width);
        const int32_t padding = srcStride - width;
        const uint32_t cores = std::min<int64_t>(56, (count - 1) / 1024 + 1);
        enqueue("compact_records", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(compact_records)(cores, stream, src.data_ptr(),
                dst.data_ptr(), count, shift, padding);
        });
        return true;
    }
    const int64_t item = dst.element_size();
    const int64_t bytes = width * item;
    const int64_t srcPitch = srcStride * item;
    const int64_t dstPitch = dstStride * item;
    const int64_t target = slabs >= 28 ? bytes : (bytes - 1) / ((55 / slabs) + 1) + 1;
    const int64_t chunk = std::clamp<int64_t>(((target + 255) / 256) * 256, 4096, 98304);
    const uint32_t cores = std::min<int64_t>(56, slabs * ((bytes - 1) / chunk + 1));
    if (((reinterpret_cast<uintptr_t>(src.data_ptr()) | reinterpret_cast<uintptr_t>(dst.data_ptr()) |
          srcPitch | dstPitch | bytes) & 31) == 0) {
        const int64_t rowBytes = bytes % 256 == 0 ? 256 : 32;
        const int64_t sequences = bytes / rowBytes;
        const int64_t tileRows = chunk / rowBytes;
        enqueue("pitched_copy", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(pitched_copy)(cores, stream, src.data_ptr(), dst.data_ptr(),
                slabs, 1, sequences, rowBytes, srcPitch, 0, rowBytes, dstPitch, 0, rowBytes,
                tileRows, 1);
        });
        return true;
    }
    enqueue("slab_copy", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(slab_copy)(cores, stream, src.data_ptr(), dst.data_ptr(),
            slabs, bytes, srcPitch, dstPitch, chunk);
    });
    return true;
}

static at::Tensor run(at::Tensor dst, const at::Tensor& src, bool non_blocking) {
    TORCH_CHECK(dst.device().is_privateuseone() && dst.device() == src.device(),
                "copy requires tensors on the same NPU");
    const int64_t offset = dst.dim() - src.dim();
    TORCH_CHECK(offset >= 0, "source rank exceeds destination rank");
    const bool sameType = dst.scalar_type() == src.scalar_type();
    const bool alias = dst.is_alias_of(src);
    bool identity = alias && sameType && dst.storage_offset() == src.storage_offset();
    for (int64_t axis = 0; axis < dst.dim(); ++axis) {
        const int64_t extent = axis < offset ? 1 : src.size(axis - offset);
        TORCH_CHECK(extent == 1 || extent == dst.size(axis), "incompatible broadcast extent");
        if (dst.size(axis) > 1 && (extent == 1 || src.stride(axis - offset) != dst.stride(axis)))
            identity = false;
    }
    if (identity || dst.numel() == 0) return dst;
    at::assert_no_internal_overlap(dst);
    if (alias) at::assert_no_partial_overlap(dst, src);
    c10::DeviceGuard guard(dst.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (!alias && tryPitched(dst, src, stream)) return dst;
    std::vector<int64_t> dims;
    dims.reserve(dst.dim() * 3);
    for (int64_t axis = dst.dim() - 1; axis >= 0; --axis) {
        const int64_t extent = dst.size(axis);
        if (extent == 1) continue;
        const int64_t input = axis < offset || src.size(axis - offset) == 1 ? 0 : src.stride(axis - offset);
        const int64_t output = dst.stride(axis);
        if (!dims.empty()) {
            const size_t last = dims.size() - 3;
            if (dims[last] * dims[last + 1] == input && dims[last] * dims[last + 2] == output) {
                dims[last] *= extent;
                continue;
            }
        }
        dims.insert(dims.end(), {extent, input, output});
    }
    if (!alias && sameType && tryCompact(dst, src, dims, stream)) return dst;
    const int64_t count = dst.numel();
    const int32_t rank = dims.size() / 3;
    const int32_t srcKind = kindOf(src.scalar_type());
    const int32_t dstKind = kindOf(dst.scalar_type());
    TORCH_CHECK(sameType || (srcKind != Raw && dstKind != Raw), "unsupported conversion");
    TORCH_CHECK(sameType || (srcKind != Double && dstKind != Double &&
                             srcKind != ComplexDouble && dstKind != ComplexDouble),
                "FP64 conversions are unavailable on this AIV target");
    const int32_t srcBytes = src.element_size();
    const int32_t dstBytes = dst.element_size();
    std::array<int64_t, 12> args{};
    at::Tensor metadata;
    if (rank > 4) metadata = at::tensor(at::ArrayRef<int64_t>(dims), src.options().dtype(at::kLong));
    else std::copy(dims.begin(), dims.end(), args.begin());
    auto launch = [=](at::Tensor input, at::Tensor output, int32_t stage) {
        enqueue("strided_copy", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(strided_copy)(1, stream, input.data_ptr(), output.data_ptr(),
                metadata.defined() ? metadata.data_ptr() : input.data_ptr(), count, rank, srcKind,
                stage == 1 ? srcKind : dstKind, srcBytes, stage == 1 ? srcBytes : dstBytes, stage,
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8],
                args[9], args[10], args[11]);
        });
    };
    if (alias) {
        auto workspace = at::empty({count}, src.options());
        launch(src, workspace, 1);
        launch(workspace, dst, 2);
    } else {
        launch(src, dst, 0);
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("src"),
               pybind11::arg("non_blocking") = false);
}
