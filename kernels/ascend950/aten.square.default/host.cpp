#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "aclrtlaunch_square_contiguous.h"
#include "aclrtlaunch_square_small.h"
#include "aclrtlaunch_square_small_aligned.h"
#include "aclrtlaunch_square_stream.h"
#include "aclrtlaunch_square_generic.h"

#define KANON_TUNE_ALIGNED_ELEMENTS_PER_CORE 4096

namespace {
constexpr int64_t cores = 56;
constexpr int64_t tileSize = 12288;
constexpr int64_t groupSize = 128;
int64_t arithmetic(at::ScalarType dtype) {
    switch (dtype) {
        case at::kBool: return 0;
        case at::kByte:
        case at::kChar: return 1;
        case at::kShort: return 2;
        case at::kInt: return 3;
        case at::kLong: return 4;
        case at::kHalf: return 5;
        case at::kBFloat16: return 6;
        case at::kFloat: return 7;
        case at::kComplexFloat: return 8;
        default: TORCH_CHECK(false, "Unsupported square dtype: ", dtype);
    }
}

at::Tensor run(at::Tensor input) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    const bool contiguous = input.is_contiguous();
    const bool denseBF16 = dtype == at::kBFloat16 && contiguous;
    const int64_t numel = input.numel();
    const auto options = input.options().dtype(dtype == at::kBool ? at::kLong : dtype);
    auto output = contiguous || !numel ? at::empty(input.sizes(), options)
                                       : at::empty_like(input, options, at::MemoryFormat::Preserve);
    if (!numel) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    const uint32_t blocks = std::min<int64_t>(cores, (numel - 1) / 2048 + 1);
    if (denseBF16) {
        const bool small = numel <= cores * tileSize;
        if (small && numel % groupSize == 0 &&
            ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
              reinterpret_cast<uintptr_t>(output.data_ptr())) & 31u) == 0) {
            if (numel <= tileSize) {
                const uint32_t length = static_cast<uint32_t>(numel);
                at_npu::native::OpCommand::RunOpApiV2("square_contiguous",
                    [input, output, stream, length]() -> int {
                        if (c10_npu::check_dequeue_need_use(stream))
                            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                        return ACLRT_LAUNCH_KERNEL(square_contiguous)(1, stream, input.data_ptr(), output.data_ptr(), length);
                    });
                return output;
            }
            const uint32_t groups = static_cast<uint32_t>(numel / 128);
            const uint32_t alignedBlocks = std::min<int64_t>(cores,
                (numel - 1) / KANON_TUNE_ALIGNED_ELEMENTS_PER_CORE + 1);
            const uint32_t quotient = groups / alignedBlocks;
            const uint32_t remainder = groups % alignedBlocks;
            at_npu::native::OpCommand::RunOpApiV2("square_small_aligned",
                [input, output, stream, alignedBlocks, quotient, remainder]() -> int {
                    if (c10_npu::check_dequeue_need_use(stream))
                        if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                    return ACLRT_LAUNCH_KERNEL(square_small_aligned)(alignedBlocks, stream,
                        input.data_ptr(), output.data_ptr(), quotient, remainder);
                });
            return output;
        }
        at_npu::native::OpCommand::RunOpApiV2(small ? "square_small" : "square_stream",
            [input, output, stream, blocks, numel, small]() -> int {
                if (c10_npu::check_dequeue_need_use(stream))
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                if (small)
                    return ACLRT_LAUNCH_KERNEL(square_small)(blocks, stream, input.data_ptr(), output.data_ptr(), numel);
                return ACLRT_LAUNCH_KERNEL(square_stream)(blocks, stream, input.data_ptr(), output.data_ptr(), numel);
            });
        return output;
    }

    const int64_t mode = arithmetic(dtype);
    const int64_t conjugate = input.is_conj();
    std::vector<int64_t> axes;
    for (int64_t axis = 0; axis < input.dim(); ++axis)
        if (input.size(axis) > 1) axes.push_back(axis);
    std::sort(axes.begin(), axes.end(), [&](int64_t left, int64_t right) {
        return output.stride(left) < output.stride(right);
    });
    std::vector<int64_t> meta;
    for (auto axis : axes) {
        const int64_t extent = input.size(axis);
        const int64_t stride = input.stride(axis);
        if (!meta.empty() && stride == meta[meta.size() - 2] * meta.back()) {
            meta[meta.size() - 2] *= extent;
        } else {
            meta.push_back(extent);
            meta.push_back(stride);
        }
    }
    const int64_t rank = meta.size() / 2;
    std::array<int64_t, 8> args{};
    at::Tensor metadata;
    if (rank <= 4) std::copy(meta.begin(), meta.end(), args.begin());
    else metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    at_npu::native::OpCommand::RunOpApiV2("square_generic",
        [input, output, metadata, args, rank, mode, conjugate, numel, blocks, stream]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            return ACLRT_LAUNCH_KERNEL(square_generic)(blocks, stream, input.data_ptr(), output.data_ptr(),
                metadata.defined() ? metadata.data_ptr() : input.data_ptr(), numel, mode, conjugate, rank,
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]);
        });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
