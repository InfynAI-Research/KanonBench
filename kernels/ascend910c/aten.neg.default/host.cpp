#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_neg_bf16_micro.h"
#include "aclrtlaunch_neg_fp32_micro.h"
#include "aclrtlaunch_neg_bf16_stream.h"
#include "aclrtlaunch_neg_generic.h"

template <typename Launch>
static void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [launch, stream]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

static at::Tensor run(const at::Tensor& input) {
    c10::DeviceGuard guard(input.device());
    auto dtype = input.scalar_type();
    TORCH_CHECK(dtype != at::kBool, "Negation is unsupported for boolean tensors");
    int64_t count = input.numel();
    bool dense = input.is_non_overlapping_and_dense();
    auto output = dense ? at::empty_strided(input.sizes(), input.strides(), input.options())
                        : at::empty(input.sizes(), input.options());
    if (count == 0) return output;
    bool plain = !input.is_neg() && !input.is_conj();
    if (plain && dtype == at::kFloat && count <= 2048 && input.is_contiguous()) {
        enqueue("neg_fp32_micro", [input, output, count](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(neg_fp32_micro)(1, stream, input.data_ptr(), output.data_ptr(),
                                                       static_cast<uint32_t>(count));
        });
        return output;
    }
    if (plain && dtype == at::kBFloat16 && input.dim() >= 2 && input.stride(-1) == 1 &&
        output.is_contiguous() && input.size(-1) % 16 == 0 &&
        ((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
        int64_t width = input.size(-1);
        int64_t rows = count / width;
        int64_t run = 1, pitch = width, outerStride = 0;
        int effective = 0;
        for (int64_t axis = input.dim() - 2; axis >= 0; --axis) {
            if (input.size(axis) == 1) continue;
            ++effective;
            if (effective == 1) {
                run = input.size(axis);
                pitch = input.stride(axis);
            } else if (effective == 2) {
                outerStride = input.stride(axis);
            } else {
                break;
            }
        }
        if (pitch >= width && pitch % 16 == 0 && effective <= 2 && outerStride % 16 == 0) {
            if (effective == 1 && count <= 4096 && rows <= 4095 && (pitch - width) / 16 <= 65535) {
                enqueue("neg_bf16_micro", [input, output, rows, width, pitch](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(neg_bf16_micro)(1, stream, input.data_ptr(), output.data_ptr(),
                        static_cast<uint32_t>(rows), static_cast<uint32_t>(width), static_cast<uint32_t>(pitch));
                });
                return output;
            }
            uint32_t blocks = std::min<int64_t>(48, rows);
            enqueue("neg_bf16_stream", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(neg_bf16_stream)(blocks, stream, input.data_ptr(), output.data_ptr(),
                                                           rows, width, pitch, run, outerStride);
            });
            return output;
        }
    }
    bool complex = input.is_complex();
    uint32_t flags = (input.is_floating_point() || complex ? 1u : 0u) | (complex ? 2u : 0u) |
                     (input.is_neg() ? 4u : 0u) | (input.is_conj() ? 8u : 0u);
    uint32_t bytes = input.element_size() / (complex ? 2 : 1);
    TORCH_CHECK(bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8, "Unsupported component size");
    std::vector<int64_t> meta;
    if (!dense) {
        for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
            if (input.size(axis) == 1) continue;
            auto size = meta.size();
            if (size && input.stride(axis) == meta[size - 2] * meta[size - 3] &&
                output.stride(axis) == meta[size - 1] * meta[size - 3]) {
                meta[size - 3] *= input.size(axis);
            } else {
                meta.insert(meta.end(), {input.size(axis), input.stride(axis), output.stride(axis)});
            }
        }
    }
    uint32_t rank = meta.size() / 3;
    auto metadata = rank ? at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong)) : at::Tensor();
    uint32_t blocks = std::min<int64_t>(48, (count - 1) / 1024 + 1);
    enqueue("neg_generic", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(neg_generic)(blocks, stream, input.data_ptr(), output.data_ptr(),
            rank ? metadata.data_ptr() : nullptr, count, rank, bytes, flags);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"));
}
