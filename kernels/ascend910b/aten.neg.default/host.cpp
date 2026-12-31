#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "neg_meta.h"
#include "aclrtlaunch_neg_rows.h"
#include "aclrtlaunch_neg_rows_small.h"
#include "aclrtlaunch_neg_rows_uniform.h"
#include "aclrtlaunch_neg_flat.h"
#include "aclrtlaunch_neg_general.h"

#define KANON_TUNE_ROWS_PER_CORE 8

namespace {
uint32_t blocksFor(uint64_t count, uint64_t grain) {
    return static_cast<uint32_t>(std::min<uint64_t>(48, 1 + (count - 1) / grain));
}

NegMeta describe(const at::Tensor& input, bool dense) {
    NegMeta meta{};
    meta.count = input.numel();
    meta.elementBytes = input.element_size();
    meta.flipReal = !input.is_neg();
    meta.flipImag = meta.flipReal != input.is_conj();
    switch (input.scalar_type()) {
        case at::kHalf:
        case at::kBFloat16:
        case at::kFloat:
        case at::kDouble:
            meta.componentBytes = meta.elementBytes;
            break;
        case at::kComplexHalf:
        case at::kComplexFloat:
        case at::kComplexDouble:
            meta.componentBytes = meta.elementBytes / 2;
            break;
        case at::kByte:
        case at::kChar:
        case at::kShort:
        case at::kInt:
        case at::kLong:
            break;
        case at::kBool:
            TORCH_CHECK(false, "Negation of bool tensors is not supported");
        default:
            TORCH_CHECK(false, "neg is not implemented for ", input.scalar_type());
    }
    meta.run = 1;
    if (dense || !meta.count) {
        meta.run = meta.count;
        return meta;
    }
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        const uint64_t size = input.size(axis);
        if (size == 1) continue;
        const uint64_t stride = input.stride(axis);
        if (!meta.rank && stride == meta.run) {
            meta.run *= size;
        } else if (meta.rank && static_cast<unsigned __int128>(meta.strides[meta.rank - 1]) *
                   meta.sizes[meta.rank - 1] == stride) {
            meta.sizes[meta.rank - 1] *= size;
        } else {
            TORCH_CHECK(meta.rank < 64, "Too many non-singleton dimensions");
            meta.sizes[meta.rank] = size;
            meta.strides[meta.rank++] = stride;
        }
    }
    return meta;
}

at::Tensor run(const at::Tensor& input) {
    c10::DeviceGuard guard(input.device());
    TORCH_CHECK(input.layout() == at::kStrided, "Expected a strided tensor");
    const bool dense = input.is_non_overlapping_and_dense();
    const NegMeta meta = describe(input, dense);
    auto output = dense ? at::empty_strided(input.sizes(), input.strides(), input.options())
                        : at::empty(input.sizes(), input.options());
    if (!meta.count) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    const uint64_t width = meta.run;
    const uint64_t pitch = meta.strides[0];
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(input.data_ptr()) |
                                reinterpret_cast<uintptr_t>(output.data_ptr());
    if (input.scalar_type() == at::kBFloat16 && meta.flipReal && meta.rank == 1 &&
        width <= 8192 && pitch > width && !(addresses & 31) &&
        !(width % 16) && !(pitch % 16) && (pitch - width) / 16 <= 65535) {
        const uint64_t rows = meta.sizes[0];
        const uint32_t blocks = blocksFor(rows, KANON_TUNE_ROWS_PER_CORE);
        const uint64_t quotient = rows / blocks;
        const uint32_t remainder = static_cast<uint32_t>(rows % blocks);
        if (quotient + (remainder != 0) <= std::min<uint64_t>(4095, 8192 / width)) {
            if (remainder == 0) {
                const uint32_t count = static_cast<uint32_t>(quotient);
                const uint32_t rowBlocks = static_cast<uint32_t>(width / 16);
                const uint32_t gapBlocks = static_cast<uint32_t>((pitch - width) / 16);
                const uint32_t lanes = static_cast<uint32_t>(quotient * width);
                const uint64_t sourceStride = quotient * pitch;
                at_npu::native::OpCommand::RunOpApiV2("neg_rows_uniform",
                    [input, output, stream, blocks, count, rowBlocks, gapBlocks, lanes, sourceStride]() -> int {
                        if (c10_npu::check_dequeue_need_use(stream)) {
                            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
                        }
                        return ACLRT_LAUNCH_KERNEL(neg_rows_uniform)(
                            blocks, stream, input.data_ptr(), output.data_ptr(),
                            count, rowBlocks, gapBlocks, lanes, sourceStride);
                    });
                return output;
            }
            at_npu::native::OpCommand::RunOpApiV2("neg_rows_small",
                [input, output, stream, quotient, remainder, width, pitch, blocks]() -> int {
                    if (c10_npu::check_dequeue_need_use(stream)) {
                        if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
                    }
                    return ACLRT_LAUNCH_KERNEL(neg_rows_small)(
                        blocks, stream, input.data_ptr(), output.data_ptr(),
                        static_cast<uint32_t>(quotient), remainder,
                        static_cast<uint32_t>(width), static_cast<uint32_t>(pitch));
                });
            return output;
        }
        at_npu::native::OpCommand::RunOpApiV2("neg_rows", [input, output, stream, rows, width, pitch, blocks]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            return ACLRT_LAUNCH_KERNEL(neg_rows)(blocks, stream, input.data_ptr(), output.data_ptr(),
                                                  rows, static_cast<uint32_t>(width), static_cast<uint32_t>(pitch));
        });
    } else if (dense && input.scalar_type() == at::kFloat && meta.flipReal) {
        const uint64_t count = meta.count;
        const uint32_t blocks = blocksFor(count, 4096);
        at_npu::native::OpCommand::RunOpApiV2("neg_flat", [input, output, stream, count, blocks]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            return ACLRT_LAUNCH_KERNEL(neg_flat)(blocks, stream, input.data_ptr(), output.data_ptr(), count);
        });
    } else {
        const uint32_t blocks = blocksFor(meta.count, 256);
        at_npu::native::OpCommand::RunOpApiV2("neg_general", [input, output, stream, meta, blocks]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            NegMeta launchMeta = meta;
            return ACLRT_LAUNCH_KERNEL(neg_general)(blocks, stream, input.data_ptr(), output.data_ptr(), &launchMeta);
        });
    }
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
