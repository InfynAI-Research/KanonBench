#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "gelu_config.h"
#include "gelu_layout.h"
#include "aclrtlaunch_gelu_single_segment.h"
#include "aclrtlaunch_gelu_contiguous_short.h"
#include "aclrtlaunch_gelu_short.h"
#include "aclrtlaunch_gelu_packed_short.h"
#include "aclrtlaunch_gelu_stream.h"
#include "aclrtlaunch_gelu_general.h"

namespace {
constexpr uint32_t cores = 56;
constexpr uint64_t shortLimit = cores * 1024;

bool rowLayout(const at::Tensor &input, uint32_t &rows, uint32_t &width, uint64_t &pitch) {
    width = 1;
    rows = 1;
    pitch = 0;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        uint64_t size = input.size(axis);
        if (size == 1) continue;
        int64_t stride = input.stride(axis);
        if (stride <= 0) return false;
        if (pitch == 0 && static_cast<uint64_t>(stride) == width) {
            width *= size;
            continue;
        }
        if (width == 1) return false;
        if (pitch == 0) pitch = stride;
        if (static_cast<uint64_t>(stride) != pitch * rows) return false;
        rows *= size;
    }
    if (pitch == 0) pitch = width;
    return true;
}

template <typename Launch>
void enqueue(const char *name, const at::Tensor &input, const at::Tensor &output, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [input, output, stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream, input.data_ptr(), output.data_ptr());
    });
}

at::Tensor run(const at::Tensor &input, const std::string &approximate) {
    TORCH_CHECK(approximate == "none" || approximate == "tanh",
                "approximate argument must be either none or tanh.");
    TORCH_CHECK(!input.is_neg(), "expected materialized real input");
    TORCH_CHECK(input.layout() == at::kStrided, "GELU requires a strided tensor");
    uint32_t dtype;
    switch (input.scalar_type()) {
        case at::kBFloat16: dtype = 0; break;
        case at::kHalf: dtype = 1; break;
        case at::kFloat: dtype = 2; break;
        case at::kDouble: dtype = 3; break;
        default: TORCH_CHECK(false, "GELU is not implemented for ", input.scalar_type());
    }
    c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    uint64_t total = input.numel();
    if (!total) return output;
    bool tanhMode = approximate == "tanh";
    if (dtype == 0 && tanhMode && output.is_contiguous()) {
        if (total <= shortLimit && total % 64 == 0 && input.is_contiguous() &&
            (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
            (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0) {
            uint32_t count = static_cast<uint32_t>(total);
            if (count <= geluShortSegment) {
                enqueue("gelu_single_segment", input, output,
                        [=](aclrtStream stream, void *src, void *dst) {
                    return ACLRT_LAUNCH_KERNEL(gelu_single_segment)(count > geluPageWords ? 2 : 1, stream, src, dst, count);
                });
                return output;
            }
            static_assert(shortLimit <= cores * geluShortSegment);
            static_assert(2 * ((shortLimit + geluDenseElementsPerCore - 1) / geluDenseElementsPerCore) <= cores);
            static_assert(geluDenseElementsPerCore >= 8 * 64);
            const uint32_t vectors = count / 64;
            const uint32_t requested = (count + geluDenseElementsPerCore - 1) / geluDenseElementsPerCore;
            const uint32_t blocks = std::min(requested, std::min(cores, vectors));
            const uint32_t baseVectors = vectors / blocks;
            const uint32_t extraBlocks = vectors % blocks;
            enqueue("gelu_contiguous_short", input, output,
                    [=](aclrtStream stream, void *src, void *dst) {
                return ACLRT_LAUNCH_KERNEL(gelu_contiguous_short)(
                    2 * blocks, stream, src, dst, baseVectors, extraBlocks);
            });
            return output;
        }
        uint32_t rows, width;
        uint64_t pitch;
        if (total <= shortLimit && rowLayout(input, rows, width, pitch)) {
            uint32_t group = std::max(2u, (rows + cores - 1) / cores);
            if (rows >= 2 && width % 64 == 0 && pitch > width && pitch % 16 == 0 &&
                (pitch - width) / 16 <= UINT16_MAX && width / 16 <= UINT16_MAX &&
                group <= 4095 && group <= geluShortSegment / width &&
                (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
                (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0) {
                uint32_t blocks = (rows + group - 1) / group;
                uint32_t rowPitch = static_cast<uint32_t>(pitch);
                enqueue("gelu_packed_short", input, output,
                        [=](aclrtStream stream, void *src, void *dst) {
                    return ACLRT_LAUNCH_KERNEL(gelu_packed_short)(
                        blocks, stream, src, dst, rows, width, rowPitch, group);
                });
                return output;
            }
            constexpr uint32_t segment = KANON_TUNE_SEGMENT_N;
            uint32_t segments = rows * ((width + segment - 1) / segment);
            uint32_t blocks = std::min(cores, segments);
            enqueue("gelu_short", input, output, [=](aclrtStream stream, void *src, void *dst) {
                return ACLRT_LAUNCH_KERNEL(gelu_short)(blocks, stream, src, dst, rows, width, pitch);
            });
            return output;
        }
        if (total > shortLimit && input.is_contiguous()) {
            enqueue("gelu_stream", input, output, [=](aclrtStream stream, void *src, void *dst) {
                return ACLRT_LAUNCH_KERNEL(gelu_stream)(cores, stream, src, dst, total);
            });
            return output;
        }
    }
    GeluLayout layout{};
    layout.total = total;
    layout.dtype = dtype;
    layout.tanhMode = tanhMode;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        TORCH_CHECK(layout.rank < 64, "Too many nontrivial dimensions");
        uint32_t index = layout.rank++;
        layout.sizes[index] = input.size(axis);
        layout.inputStrides[index] = input.stride(axis);
        layout.outputStrides[index] = output.stride(axis);
    }
    uint32_t blocks = output.is_contiguous() ? std::min<uint64_t>(cores, (total + 63) / 64) : 1;
    enqueue("gelu_general", input, output, [=](aclrtStream stream, void *src, void *dst) {
        GeluLayout launchLayout = layout;
        return ACLRT_LAUNCH_KERNEL(gelu_general)(blocks, stream, src, dst, &launchLayout);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::kw_only(),
               pybind11::arg("approximate") = "none");
}
