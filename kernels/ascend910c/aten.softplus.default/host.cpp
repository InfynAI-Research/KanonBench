#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_softplus_tiny.h"
#include "aclrtlaunch_softplus_tiny_aligned.h"
#include "aclrtlaunch_softplus_float.h"
#include "aclrtlaunch_softplus_bfloat.h"
#include "aclrtlaunch_softplus_half.h"
#include "aclrtlaunch_softplus_generic.h"

namespace {
at::Tensor run(at::Tensor input, double beta, double threshold) {
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    const uint64_t count = input.numel();
    const bool contiguous = input.is_contiguous();
    const bool defaults = beta == 1.0 && threshold == 20.0;
    const bool fast = contiguous && defaults && (dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf);
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
                "Ascend 910C AIV softplus supports float32, float16 and bfloat16");
    auto output = at::empty(input.sizes(), input.options());
    if (count == 0) return output;
    const uint32_t blocks = std::min<uint64_t>(48, (count + 1023) / 1024);
    at::Tensor metadata;
    uint32_t rank = 0;
    uint64_t inner = count;
    if (!contiguous) {
        std::vector<int64_t> meta;
        for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
            const auto extent = input.size(axis);
            const auto stride = input.stride(axis);
            if (extent == 1) continue;
            if (rank && stride == meta[2 * rank - 2] * meta[2 * rank - 1]) {
                meta[2 * rank - 2] *= extent;
            } else {
                meta.push_back(extent);
                meta.push_back(stride);
                ++rank;
            }
        }
        inner = rank && meta[1] == 1 ? meta[0] : 0;
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    const uint32_t type = dtype == at::kFloat ? 0 : dtype == at::kBFloat16 ? 1 : 2;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2("softplus", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        auto source = input.data_ptr();
        auto destination = output.data_ptr();
        if (fast) {
            if (type == 0 && count <= 64) {
                if (count % 8 == 0 && reinterpret_cast<uintptr_t>(source) % 32 == 0 &&
                    reinterpret_cast<uintptr_t>(destination) % 32 == 0)
                    return ACLRT_LAUNCH_KERNEL(softplus_tiny_aligned)(1, stream, source, destination,
                                                                      static_cast<uint32_t>(count));
                return ACLRT_LAUNCH_KERNEL(softplus_tiny)(1, stream, source, destination, static_cast<uint32_t>(count));
            }
            if (type == 0)
                return ACLRT_LAUNCH_KERNEL(softplus_float)(blocks, stream, source, destination, count);
            if (type == 1)
                return ACLRT_LAUNCH_KERNEL(softplus_bfloat)(blocks, stream, source, destination, count);
            return ACLRT_LAUNCH_KERNEL(softplus_half)(blocks, stream, source, destination, count);
        }
        return ACLRT_LAUNCH_KERNEL(softplus_generic)(blocks, stream, source, destination,
            rank ? metadata.data_ptr() : nullptr, count, inner, rank, type,
            static_cast<float>(beta), static_cast<float>(threshold));
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("beta") = 1.0,
               pybind11::arg("threshold") = 20.0);
}
