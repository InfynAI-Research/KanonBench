#include "aclrtlaunch_even_output.h"
#include <cstdint>
#include "aclrtlaunch_cast_row.h"
#include "aclrtlaunch_cast_rows.h"
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_cast_once.h"
#include "aclrtlaunch_cast_equal.h"
#include "aclrtlaunch_cast_single.h"
#include "aclrtlaunch_cast_stream.h"
#include "aclrtlaunch_cast_view.h"
#define KANON_TUNE_ELEMENTS_PER_CORE 4096

constexpr unsigned kOnceChunk = KANON_TUNE_ELEMENTS_PER_CORE;
constexpr unsigned kOnceLimit = 48 * 256;
static_assert(kOnceChunk * 48 >= kOnceLimit && kOnceChunk <= 8192 && kOnceChunk % 16 == 0,
              "Single-shot chunks must cover the bucket in 48 aligned blocks or fewer");

static std::vector<int64_t> mapping(const at::Tensor& source, const at::Tensor& target) {
    std::vector<int64_t> axes, meta;
    for (int64_t dim = 0; dim < source.dim(); ++dim)
        if (source.size(dim) > 1) axes.push_back(dim);
    std::sort(axes.begin(), axes.end(), [&](auto left, auto right) {
        return target.stride(left) < target.stride(right);
    });
    for (auto dim : axes) {
        auto len = meta.size();
        if (len && source.stride(dim) == meta[len-2] * meta[len-1]) {
            meta[len-2] *= source.size(dim);
        } else {
            meta.push_back(source.size(dim));
            meta.push_back(source.stride(dim));
        }
    }
    return meta;
}

at::Tensor run(at::Tensor source, at::Tensor other) {
    auto from = source.scalar_type(), to = other.scalar_type();
    bool sameDevice = source.device() == other.device();
    if (sameDevice && from == to) return source;
    c10::DeviceGuard guard(other.device());
    int64_t size = source.numel();
    bool dense = sameDevice && from == at::kFloat && to == at::kBFloat16 && source.is_contiguous();
    auto options = source.options().dtype(to).device(other.device());
    auto target = dense ? at::empty(source.sizes(), options)
                        : at::empty_like(source, options, at::MemoryFormat::Preserve);
    if (!size) return target;
    bool once = dense && size <= kOnceLimit && !(size % 16) &&
        !((uintptr_t(source.data_ptr()) | uintptr_t(target.data_ptr())) & 31);
    at::Tensor layout;
    int64_t rank = 0;
    std::array<int64_t, 6> small{};
    if (!dense) {
        auto supported = [](at::ScalarType type) {
            return type <= at::kFloat || type == at::kBool || type == at::kBFloat16 ||
                   (type >= at::kUInt16 && type <= at::kUInt64);
        };
        TORCH_CHECK(sameDevice && supported(from) && supported(to), "Unsupported AIV conversion: ", from, " to ", to);
        auto meta = mapping(source, target);
        rank = meta.size() / 2;
        if (rank <= 3) std::copy(meta.begin(), meta.end(), small.begin());
        else layout = at::tensor(at::ArrayRef<int64_t>(meta), source.options().dtype(at::kLong));
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("type_as_cast", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        auto input = source.data_ptr(), output = target.data_ptr();
        if (dense && size <= 48 * 16384) {
            const uint32_t count = size;
            if (count <= 3072)
                return ACLRT_LAUNCH_KERNEL(cast_row)(1, stream, input, output, 4*count);
            uint32_t cores = std::min<uint32_t>(48, (count + 3071u) / 3072u);
            while (cores > 1 && count % (16u * cores)) --cores;
            const uint32_t span = count / cores;
            // A pair shares a 512-byte-aligned BF16 interval. Move its
            // interior cut by 128 elements, keeping the outer ends fixed.
            if (!(cores & 1u) && span > 128u && span <= 16384u - 128u &&
                (span & 255u) == 128u &&
                !((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 511u))
                return ACLRT_LAUNCH_KERNEL(even_output)(cores, stream, input, output, 4u * span);
            if (span <= 16384)
                return ACLRT_LAUNCH_KERNEL(cast_rows)(cores, stream, input, output, 4*span);
        }
        if (once) {
            if (size <= kOnceChunk && size <= 4096 && size % 64 == 0)
                return ACLRT_LAUNCH_KERNEL(cast_single)(1, stream, input, output, static_cast<uint32_t>(size / 64));
            uint32_t chunks = (size + kOnceChunk - 1) / kOnceChunk;
            if (size % (chunks * 64u) == 0) {
                const uint32_t count = size / chunks;
                const uint32_t inputBlocks = count / 8;
                const uint32_t outputBlocks = count / 16;
                return ACLRT_LAUNCH_KERNEL(cast_equal)(chunks, stream, input, output, count, inputBlocks, outputBlocks);
            }
            return ACLRT_LAUNCH_KERNEL(cast_once)(chunks, stream, input, output, size, kOnceChunk);
        }
        int blocks = std::min<int64_t>(48, (size+63)/64);
        if (dense) return ACLRT_LAUNCH_KERNEL(cast_stream)(blocks, stream, input, output, size);
        return ACLRT_LAUNCH_KERNEL(cast_view)(blocks, stream, input, output,
            layout.defined() ? layout.data_ptr() : nullptr, size, int(from), int(to), rank,
            small[0], small[1], small[2], small[3], small[4], small[5]);
    });
    return target;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("other"));
}
