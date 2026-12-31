#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/WrapDimMinimal.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "softmax_meta.h"
#include "aclrtlaunch_softmax_single.h"
#include "aclrtlaunch_softmax_batched.h"
#include "aclrtlaunch_softmax_general.h"

static int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return SM_F32;
        case at::kHalf: return SM_F16;
        case at::kBFloat16: return SM_BF16;
        case at::kDouble: return SM_F64;
        case at::kChar: return SM_I8;
        case at::kByte: return SM_U8;
        case at::kShort: return SM_I16;
        case at::kInt: return SM_I32;
        case at::kLong: return SM_I64;
        case at::kBool: return SM_BOOL;
        case at::ScalarType::UInt16: return SM_U16;
        case at::ScalarType::UInt32: return SM_U32;
        case at::ScalarType::UInt64: return SM_U64;
        case at::kComplexFloat: return SM_C64;
        case at::kComplexDouble: return SM_C128;
        case at::ScalarType::ComplexHalf: return SM_C32;
        default: TORCH_CHECK(false, "Unsupported softmax input dtype: ", type);
    }
}

template <typename Launch>
static void enqueue(const char *name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS,
                    "Unable to acquire NPU stream resources");
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [launch, stream]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

static at::Tensor run(const at::Tensor &input, int64_t dim,
                      std::optional<at::ScalarType> dtype) {
    c10::DeviceGuard guard(input.device());
    const auto resultType = dtype.value_or(input.scalar_type());
    const int64_t rank = input.dim();
    const int64_t axis = c10::maybe_wrap_dim(dim, rank);
    TORCH_CHECK(resultType == at::kFloat || resultType == at::kHalf ||
                resultType == at::kBFloat16 || resultType == at::kDouble,
                "Unsupported softmax result dtype: ", resultType);
    auto output = at::empty(input.sizes(), input.options().dtype(resultType));
    if (input.numel() == 0) return output;
    const int64_t width = rank == 0 ? 1 : input.size(axis);
    const int64_t rows = input.numel() / width;
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(rows, 40));
    const bool fast = input.scalar_type() == at::kBFloat16 && resultType == at::kFloat &&
                      axis == rank - 1 && input.is_contiguous() && input.stride(axis) == 1 &&
                      width > 0 && width <= 1024 && width % 64 == 0 &&
                      (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
                      (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0;
    if (fast && rows == 1) {
        enqueue("softmax_single", [input, output, width](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(softmax_single)(1, stream, input.data_ptr(),
                                                       output.data_ptr(), static_cast<int32_t>(width));
        });
        return output;
    }
    if (fast) {
        enqueue("softmax_batched", [input, output, width, rows, blocks](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(softmax_batched)(blocks, stream, input.data_ptr(),
                                                        output.data_ptr(), static_cast<int32_t>(width), rows);
        });
        return output;
    }
    TORCH_CHECK(rank <= 64, "Softmax supports up to 64 dimensions");
    SoftmaxMeta meta{};
    meta.rank = rank == 0 ? 1 : rank;
    meta.axis = axis;
    meta.rows = rows;
    meta.width = width;
    meta.inner = 1;
    meta.sourceType = typeCode(input.scalar_type());
    meta.resultType = typeCode(resultType);
    for (int32_t index = 0; index < meta.rank; ++index) {
        meta.sizes[index] = rank == 0 ? 1 : input.size(index);
        meta.strides[index] = rank == 0 ? 0 : input.stride(index);
        if (index > axis) meta.inner *= meta.sizes[index];
    }
    enqueue("softmax_general", [input, output, meta, blocks](aclrtStream stream) {
        SoftmaxMeta launchMeta = meta;
        return ACLRT_LAUNCH_KERNEL(softmax_general)(blocks, stream, input.data_ptr(),
                                                     output.data_ptr(), &launchMeta);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("dtype") = pybind11::none());
}
