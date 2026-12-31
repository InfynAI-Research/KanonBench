#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_softmax_decode.h"
#include "aclrtlaunch_softmax_prefill.h"
#include "aclrtlaunch_softmax_generic.h"
#include "types.h"

static int32_t typeCode(at::ScalarType type)
{
    switch (type) {
        case at::kFloat: return SoftFloat;
        case at::kHalf: return SoftHalf;
        case at::kBFloat16: return SoftBfloat;
        case at::kDouble: return SoftDouble;
        case at::kByte: return SoftByte;
        case at::kChar: return SoftChar;
        case at::kShort: return SoftShort;
        case at::kInt: return SoftInt;
        case at::kLong: return SoftLong;
        case at::kBool: return SoftBool;
        case at::kUInt16: return SoftU16;
        case at::kUInt32: return SoftU32;
        case at::kUInt64: return SoftU64;
        case at::kComplexHalf: return SoftComplexHalf;
        case at::kComplexFloat: return SoftComplexFloat;
        case at::kComplexDouble: return SoftComplexDouble;
        default: TORCH_CHECK(false, "Unsupported softmax input dtype: ", type);
    }
}

template <typename Launch>
static void enqueue(const char* name, Launch launch)
{
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

static at::Tensor softmax(at::Tensor input, int64_t dim, std::optional<at::ScalarType> dtype)
{
    c10::DeviceGuard guard(input.device());
    const int64_t rank = std::max<int64_t>(input.dim(), 1);
    TORCH_CHECK_INDEX(dim >= -rank && dim < rank, "Dimension out of range: ", dim);
    if (dim < 0) dim += rank;
    const auto resultType = dtype.value_or(input.scalar_type());
    TORCH_CHECK(resultType == at::kFloat || resultType == at::kHalf ||
                resultType == at::kBFloat16,
                "Unsupported softmax output dtype: ", resultType);
    auto output = at::empty(input.sizes(), input.options().dtype(resultType));
    if (input.numel() == 0) return output;
    const int64_t width = input.dim() ? input.size(dim) : 1;
    const int64_t rows = input.numel() / width;
    const uint32_t blocks = std::min<int64_t>(rows, 56);
    if (input.scalar_type() == at::kBFloat16 && resultType == at::kFloat &&
        dim == rank - 1 && input.is_contiguous() && width <= 8192 && width % 16 == 0 &&
        ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
          reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
        const uint32_t columns = width;
        if (rows == 1) {
            enqueue("softmax_decode", [input, output, columns](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(softmax_decode)(
                    1, stream, input.data_ptr(), output.data_ptr(), columns);
            });
        } else {
            enqueue("softmax_prefill", [input, output, rows, columns, blocks](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(softmax_prefill)(
                    blocks, stream, input.data_ptr(), output.data_ptr(), rows, columns);
            });
        }
        return output;
    }

    const int32_t sourceType = typeCode(input.scalar_type());
    const int32_t targetType = typeCode(resultType);
    const int64_t axisStride = input.dim() ? input.stride(dim) : 0;
    int64_t inner = 1;
    std::vector<int64_t> layout;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        if (axis == dim || input.size(axis) == 1) continue;
        if (axis > dim) inner *= input.size(axis);
        if (!layout.empty() && input.stride(axis) == layout.back() * layout[layout.size() - 2]) {
            layout[layout.size() - 2] *= input.size(axis);
        } else {
            layout.push_back(input.size(axis));
            layout.push_back(input.stride(axis));
        }
    }
    const int32_t axes = layout.size() / 2;
    at::Tensor metadata;
    if (axes > 3) {
        metadata = at::tensor(at::ArrayRef<int64_t>(layout), input.options().dtype(at::kLong));
    }
    layout.resize(6, 0);
    const int64_t size0 = layout[0], stride0 = layout[1];
    const int64_t size1 = layout[2], stride1 = layout[3];
    const int64_t size2 = layout[4], stride2 = layout[5];
    enqueue("softmax_generic", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(softmax_generic)(
            blocks, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr,
            rows, width, inner, axisStride, sourceType, targetType, axes,
            size0, stride0, size1, stride1, size2, stride2);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("softmax", &softmax, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("dtype") = pybind11::none());
}
