#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_rms_decode.h"
#include "aclrtlaunch_rms_prefill.h"
#include "aclrtlaunch_rms_generic.h"

static int32_t typeCode(at::ScalarType dtype) {
    if (dtype == at::kFloat) return 0;
    if (dtype == at::kHalf) return 1;
    TORCH_CHECK(dtype == at::kBFloat16, "RMSNorm requires float32, float16 or bfloat16");
    return 2;
}

static std::tuple<at::Tensor, at::Tensor> run(at::Tensor x, at::Tensor gamma, double epsilon) {
    TORCH_CHECK(x.device() == gamma.device(), "Inputs must share a device");
    c10::DeviceGuard guard(x.device());
    const int32_t rank = x.dim();
    const int32_t prefix = rank - gamma.dim();
    TORCH_CHECK(prefix >= 0, "Gamma rank exceeds input rank");
    auto statShape = x.sizes().vec();
    for (int32_t axis = prefix; axis < rank; ++axis) {
        TORCH_CHECK(x.size(axis) == gamma.size(axis - prefix), "Gamma must match the normalized suffix");
        statShape[axis] = 1;
    }
    const int32_t inputType = typeCode(x.scalar_type());
    const int32_t weightType = typeCode(gamma.scalar_type());
    auto y = at::empty(x.sizes(), x.options());
    auto rstd = at::empty(statShape, x.options().dtype(at::kFloat));
    const int64_t rows = rstd.numel();
    const int64_t width = gamma.numel();
    if (!rows) return {y, rstd};
    const float eps = static_cast<float>(epsilon);
    const bool denseX = x.is_contiguous();
    const bool denseGamma = gamma.is_contiguous();
    const bool fast = !inputType && !weightType && denseX && denseGamma &&
                      width > 0 && width <= 6144 && width % 8 == 0 &&
                      ((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                        reinterpret_cast<uintptr_t>(gamma.data_ptr())) & 31) == 0;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 40));
    if (fast) {
        at_npu::native::OpCommand::RunOpApiV2("rms_fast", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            if (rows <= 40) {
                const bool paired = width <= 4 * 64 && rows >= 16;
                const bool fourRows = paired && rows % 4 == 0 && width % 64 == 0;
                const uint32_t decodeBlocks = fourRows ? blocks / 4
                    : paired ? (blocks + 1) / 2 : blocks;
                return ACLRT_LAUNCH_KERNEL(rms_decode)(decodeBlocks, stream, x.data_ptr(), gamma.data_ptr(),
                    y.data_ptr(), rstd.data_ptr(), rows, static_cast<uint32_t>(width), eps);
            }
            return ACLRT_LAUNCH_KERNEL(rms_prefill)(blocks, stream, x.data_ptr(), gamma.data_ptr(),
                y.data_ptr(), rstd.data_ptr(), rows, static_cast<uint32_t>(width), eps);
        });
        return {y, rstd};
    }
    at::Tensor metadata;
    if (!denseX || !denseGamma) {
        std::vector<int64_t> meta = x.sizes().vec();
        meta.insert(meta.end(), x.strides().begin(), x.strides().end());
        meta.insert(meta.end(), gamma.strides().begin(), gamma.strides().end());
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), x.options().dtype(at::kLong));
    }
    const int32_t flags = (denseX ? 1 : 0) | (denseGamma ? 2 : 0);
    at_npu::native::OpCommand::RunOpApiV2("rms_generic", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return ACLRT_LAUNCH_KERNEL(rms_generic)(blocks, stream, x.data_ptr(), gamma.data_ptr(),
            y.data_ptr(), rstd.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr,
            rows, width, eps, rank, prefix, flags, inputType, weightType);
    });
    return {y, rstd};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("gamma"),
               pybind11::arg("epsilon") = 1e-6);
}
