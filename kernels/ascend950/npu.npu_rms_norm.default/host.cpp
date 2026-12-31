#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_rms_resident.h"
#include "aclrtlaunch_rms_packed.h"
#include "aclrtlaunch_rms_streaming.h"
#include "aclrtlaunch_rms_general.h"

namespace {
int32_t TypeCode(at::ScalarType type) {
    if (type == at::kFloat) return 0;
    if (type == at::kHalf) return 1;
    TORCH_CHECK(type == at::kBFloat16, "Unsupported RMSNorm dtype");
    return 2;
}

std::tuple<at::Tensor, at::Tensor> Run(at::Tensor x, at::Tensor gamma, double epsilon) {
    TORCH_CHECK(x.device() == gamma.device(), "RMSNorm inputs must share a device");
    c10::DeviceGuard guard(x.device());
    int64_t prefix = x.dim() - gamma.dim();
    TORCH_CHECK(prefix >= 0 && x.sizes().slice(prefix) == gamma.sizes(),
                "gamma must match the normalized suffix");
    int64_t width = gamma.numel();
    auto shape = x.sizes().vec();
    std::fill(shape.begin() + prefix, shape.end(), 1);
    auto y = at::empty(x.sizes(), x.options());
    auto rstd = at::empty(shape, x.options().dtype(at::kFloat));
    int64_t rows = rstd.numel();
    if (rows == 0) return {y, rstd};
    int32_t xType = TypeCode(x.scalar_type());
    int32_t gammaType = TypeCode(gamma.scalar_type());
    bool dense = xType == 0 && gammaType == 0 && width > 0 && width <= 8192 &&
                 width % 8 == 0 && x.is_contiguous() && gamma.is_contiguous() &&
                 ((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                   reinterpret_cast<uintptr_t>(gamma.data_ptr()) |
                   reinterpret_cast<uintptr_t>(y.data_ptr())) & 31) == 0;
    at::Tensor metadata;
    if (!dense && (!x.is_contiguous() || !gamma.is_contiguous())) {
        std::vector<int64_t> meta{x.dim(), prefix, x.is_contiguous(), gamma.is_contiguous()};
        for (int64_t axis = 0; axis < x.dim(); ++axis) {
            meta.push_back(x.size(axis));
            meta.push_back(x.stride(axis));
            meta.push_back(axis < prefix ? 0 : gamma.stride(axis - prefix));
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), x.options().dtype(at::kLong));
    }
    uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(56, rows));
    float eps = static_cast<float>(epsilon);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("rms_norm_native", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        if (dense) {
            constexpr uint32_t lanes = 64;
            if (rows > 1 && rows <= 56 && width % lanes == 0 && width <= 4 * lanes)
                return ACLRT_LAUNCH_KERNEL(rms_packed)(static_cast<uint32_t>((rows + 7) / 8),
                    stream, x.data_ptr(), gamma.data_ptr(), y.data_ptr(), rstd.data_ptr(),
                    rows, static_cast<uint32_t>(width), eps);
            if (rows <= 56)
                return ACLRT_LAUNCH_KERNEL(rms_resident)(blocks, stream, x.data_ptr(),
                    gamma.data_ptr(), y.data_ptr(), rstd.data_ptr(), rows,
                    static_cast<uint32_t>(width), eps);
            return ACLRT_LAUNCH_KERNEL(rms_streaming)(blocks, stream, x.data_ptr(),
                gamma.data_ptr(), y.data_ptr(), rstd.data_ptr(), rows,
                static_cast<uint32_t>(width), eps);
        }
        return ACLRT_LAUNCH_KERNEL(rms_general)(blocks, stream, x.data_ptr(),
            gamma.data_ptr(), y.data_ptr(), rstd.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, rows, width,
            xType, gammaType, eps);
    });
    return {y, rstd};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &Run, pybind11::arg("self"), pybind11::arg("gamma"),
               pybind11::arg("epsilon") = 1e-6);
}
