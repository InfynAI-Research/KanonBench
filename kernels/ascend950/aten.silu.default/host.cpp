#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_silu_dense.h"
#include "aclrtlaunch_silu_single_bf16.h"
#include "aclrtlaunch_silu_single_fp32.h"
#include "aclrtlaunch_silu_aligned_bf16.h"
#include "aclrtlaunch_silu_aligned_fp32.h"
#include "aclrtlaunch_silu_stride.h"
#include "aclrtlaunch_silu_rows.h"
#include "aclrtlaunch_silu_general.h"

namespace {
constexpr int64_t cores = 56;
constexpr int64_t tile = 4096;
enum Layout { Dense, StrideTwo, Rows, General };

at::Tensor run(const at::Tensor& input) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf ||
                dtype == at::kFloat,
                "Ascend950 SiLU supports BF16, FP16 and FP32");
    const int64_t count = input.numel();
    const bool dense = input.is_contiguous() || input.is_non_overlapping_and_dense();
    auto output = dense ? at::empty_like(input) : at::empty(input.sizes(), input.options());
    if (count == 0) return output;

    const int32_t type = dtype == at::kBFloat16 ? 0 : dtype == at::kHalf ? 1 : 2;
    Layout layout = dense ? Dense : General;
    int64_t width = 0;
    int64_t pitch = 0;
    if (!dense && type == 0 && count <= cores * tile) {
        int effective = 0;
        int64_t innerStride = 0;
        for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
            if (input.size(axis) == 1) continue;
            ++effective;
            if (effective == 1) {
                width = input.size(axis);
                innerStride = input.stride(axis);
            } else if (effective == 2) {
                pitch = input.stride(axis);
            } else {
                break;
            }
        }
        if (effective == 1 && innerStride == 2) layout = StrideTwo;
        if (effective == 2 && innerStride == 1 && pitch > width) layout = Rows;
    }

    at::Tensor metadata;
    int32_t rank = 0;
    if (layout == General && !dense) {
        std::vector<int64_t> meta;
        for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
            if (input.size(axis) == 1) continue;
            meta.push_back(input.size(axis));
            meta.push_back(input.stride(axis));
            ++rank;
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    const int64_t grain = layout == StrideTwo ? 2048 :
        (layout == Dense && count <= cores * tile && type != 1 ?
            (type == 0 ? 8192 : tile) : 512);
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(cores, (count - 1) / grain + 1));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2("SiluFused", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        }
        auto src = input.data_ptr();
        auto dst = output.data_ptr();
        switch (layout) {
            case StrideTwo:
                return ACLRT_LAUNCH_KERNEL(silu_stride)(blocks, stream, src, dst, count, width, pitch);
            case Rows:
                return ACLRT_LAUNCH_KERNEL(silu_rows)(blocks, stream, src, dst, count, width, pitch);
            case Dense:
                if (count <= cores * tile && type != 1) {
                    const uint32_t length = static_cast<uint32_t>(count);
                    const uint32_t groups = (length + 63) / 64;
                    const uint32_t base = groups / blocks;
                    const uint32_t extra = groups % blocks;
                    if ((length & 63u) == 0 &&
                        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0) {
                        if (type == 0) {
                            return ACLRT_LAUNCH_KERNEL(silu_aligned_bf16)(
                                blocks, stream, src, dst, base, extra);
                        }
                        return ACLRT_LAUNCH_KERNEL(silu_aligned_fp32)(
                            blocks, stream, src, dst, base, extra);
                    }
                    if (type == 0) {
                        return ACLRT_LAUNCH_KERNEL(silu_single_bf16)(
                            blocks, stream, src, dst, length, base, extra);
                    }
                    return ACLRT_LAUNCH_KERNEL(silu_single_fp32)(
                        blocks, stream, src, dst, length, base, extra);
                }
                return ACLRT_LAUNCH_KERNEL(silu_dense)(blocks, stream, src, dst, count, type);
            default:
                return ACLRT_LAUNCH_KERNEL(silu_general)(blocks, stream, src, dst,
                    metadata.defined() ? metadata.data_ptr() : nullptr, count, rank, type);
        }
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
