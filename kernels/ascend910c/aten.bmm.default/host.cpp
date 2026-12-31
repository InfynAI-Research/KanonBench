#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include "aclrtlaunch_bf16_gemv.h"
#include "aclrtlaunch_cube_gemv.h"
#include "aclrtlaunch_strided_bmm.h"
#include "tuning.h"

namespace {
int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return 0;
        case at::kHalf: return 1;
        case at::kFloat: return 2;
        case at::kDouble: return 3;
        case at::kComplexFloat: return 4;
        case at::kComplexDouble: return 5;
        case at::kByte: return 6;
        case at::kChar: return 7;
        case at::kShort: return 8;
        case at::kInt: return 9;
        case at::kLong: return 10;
        default: TORCH_CHECK(false, "Unsupported BMM dtype: ", type);
    }
}

void checkOffsets(const at::Tensor& tensor) {
    int64_t available = std::numeric_limits<int64_t>::max() / tensor.element_size();
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t stride = tensor.stride(axis);
        const int64_t extent = tensor.size(axis) - 1;
        TORCH_CHECK(stride >= 0 && (extent <= 0 || stride <= available / extent),
                    "BMM input offset exceeds the supported address range");
        if (extent > 0) available -= stride * extent;
    }
}
}

at::Tensor run(const at::Tensor& self, const at::Tensor& mat2) {
    TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3, "BMM requires two rank-3 tensors");
    TORCH_CHECK(self.layout() == at::kStrided && mat2.layout() == at::kStrided,
                "BMM requires strided tensors");
    TORCH_CHECK(self.device() == mat2.device() && self.device().type() == c10::DeviceType::PrivateUse1,
                "BMM operands must be on the same NPU");
    TORCH_CHECK(self.scalar_type() == mat2.scalar_type(), "BMM operand dtypes must match");
    TORCH_CHECK(self.size(0) == mat2.size(0) && self.size(2) == mat2.size(1),
                "BMM batch and contraction dimensions must match");
    const int64_t batches = self.size(0);
    const int64_t rows = self.size(1);
    const int64_t width = self.size(2);
    const int64_t columns = mat2.size(2);
    const int32_t type = typeCode(self.scalar_type());
    c10::DeviceGuard guard(self.device());
    auto output = at::empty({batches, rows, columns}, self.options());
    if (output.numel() == 0) return output;
    if (width != 0) {
        checkOffsets(self);
        checkOffsets(mat2);
    }
    const int32_t flags = (self.is_conj() ? 1 : 0) | (mat2.is_conj() ? 2 : 0) |
                          (self.is_neg() ? 4 : 0) | (mat2.is_neg() ? 8 : 0);
    const bool fast = type == 0 && flags == 0 && columns == 1 && width > 0 &&
                      width <= 4096 && width % 16 == 0 && self.is_contiguous() &&
                      mat2.is_contiguous() &&
                      ((reinterpret_cast<uintptr_t>(self.data_ptr()) |
                        reinterpret_cast<uintptr_t>(mat2.data_ptr())) & 31) == 0;
    const bool cube = fast && rows % 32 == 0 && width % 64 == 0;
    const int64_t tasks = cube ? output.numel() / 32
                        : fast ? batches * (1 + (rows - 1) / KANON_TUNE_ROWS)
                               : 1 + (output.numel() - 1) / 32;
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(cube ? 24 : 48, tasks));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS,
                    "Could not acquire NPU stream resources");
    }
    at_npu::native::OpCommand::RunOpApiV2(cube ? "cube_gemv" : fast ? "bf16_gemv" : "strided_bmm",
        [self, mat2, output, stream, cube, fast, blocks, batches, rows, width, columns, type, flags]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            if (cube) {
                return ACLRT_LAUNCH_KERNEL(cube_gemv)(blocks, stream, self.data_ptr(),
                    mat2.data_ptr(), output.data_ptr(), batches, rows, static_cast<int32_t>(width));
            }
            if (fast) {
                return ACLRT_LAUNCH_KERNEL(bf16_gemv)(blocks, stream, self.data_ptr(),
                    mat2.data_ptr(), output.data_ptr(), batches, rows, static_cast<int32_t>(width));
            }
            return ACLRT_LAUNCH_KERNEL(strided_bmm)(blocks, stream,
                width ? self.data_ptr() : output.data_ptr(),
                width ? mat2.data_ptr() : output.data_ptr(), output.data_ptr(),
                output.numel(), rows, width, columns, self.stride(0), self.stride(1),
                self.stride(2), mat2.stride(0), mat2.stride(1), mat2.stride(2), type, flags);
        });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("mat2"));
}
