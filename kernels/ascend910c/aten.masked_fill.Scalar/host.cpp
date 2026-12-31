#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include "aclrtlaunch_masked_tiny.h"
#include "aclrtlaunch_masked_dense.h"
#include "aclrtlaunch_masked_rows.h"
#include "aclrtlaunch_masked_indexed.h"

namespace {

template <typename Launch>
void enqueue(const char *name, Launch launch) {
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

template <typename Value>
uint64_t scalarBits(const at::Scalar &scalar) {
    Value converted = scalar.to<Value>();
    uint64_t bits = 0;
    static_assert(sizeof(Value) <= sizeof(bits));
    std::memcpy(&bits, &converted, sizeof(converted));
    return bits;
}

uint64_t convertFill(at::ScalarType dtype, const at::Scalar &scalar) {
    switch (dtype) {
        case at::kBool: return scalarBits<bool>(scalar);
        case at::kByte: return scalarBits<uint8_t>(scalar);
        case at::kChar: return scalarBits<int8_t>(scalar);
        case at::kShort: return scalarBits<int16_t>(scalar);
        case at::kInt: return scalarBits<int32_t>(scalar);
        case at::kLong: return scalarBits<int64_t>(scalar);
        case at::kHalf: return scalarBits<at::Half>(scalar);
        case at::kBFloat16: return scalarBits<at::BFloat16>(scalar);
        case at::kFloat: return scalarBits<float>(scalar);
        case at::kDouble: return scalarBits<double>(scalar);
        case at::kComplexFloat: return scalarBits<c10::complex<float>>(scalar);
        default: TORCH_CHECK(false, "Unsupported masked_fill dtype: ", dtype);
    }
}

at::Tensor upload(const at::Tensor &input, const std::vector<int64_t> &meta) {
    return at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
}

at::Scalar parseScalar(const pybind11::object &value) {
    if (PyBool_Check(value.ptr())) return at::Scalar(value.ptr() == Py_True);
    if (PyLong_Check(value.ptr())) return at::Scalar(value.cast<int64_t>());
    if (PyFloat_Check(value.ptr())) return at::Scalar(PyFloat_AsDouble(value.ptr()));
    if (PyComplex_Check(value.ptr())) {
        auto number = PyComplex_AsCComplex(value.ptr());
        return at::Scalar(c10::complex<double>(number.real, number.imag));
    }
    throw pybind11::type_error("masked_fill value must be a scalar");
}

at::Tensor run(at::Tensor input, at::Tensor mask, const pybind11::object &scalar) {
    const at::Scalar value = parseScalar(scalar);
    TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_fill requires a boolean mask");
    TORCH_CHECK(input.device() == mask.device(), "masked_fill operands must share a device");
    c10::DeviceGuard guard(input.device());
    const bool fp32 = input.scalar_type() == at::kFloat;
    const bool dense = input.is_contiguous();
    const bool denseMask = mask.is_contiguous();
    const int64_t inputRank = input.dim();
    const int64_t maskRank = mask.dim();
    const int64_t count = input.numel();
    if (fp32 && dense && denseMask && inputRank == maskRank && count > 0 &&
        count <= 1024 && count == mask.numel() && input.sizes().equals(mask.sizes())) {
        float fill = value.toFloat();
        auto output = at::empty(input.sizes(), input.options());
        enqueue("masked_tiny", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(masked_tiny)(1, stream, input.data_ptr(), mask.data_ptr(),
                                                    output.data_ptr(), static_cast<uint32_t>(count), fill);
        });
        return output;
    }

    if (fp32 && denseMask && count > 0 && maskRank <= inputRank &&
        input.sizes().slice(inputRank - maskRank).equals(mask.sizes())) {
        const int64_t period = mask.numel();
        const int64_t planes = count / period;
        float fill = value.toFloat();
        if (dense) {
            auto output = at::empty(input.sizes(), input.options());
            int64_t segments = (period - 1) / 4096 + 1;
            uint32_t blocks = std::min<int64_t>(48, planes * segments);
            enqueue("masked_dense", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(masked_dense)(blocks, stream, input.data_ptr(), mask.data_ptr(),
                                                         output.data_ptr(), planes, period, fill);
            });
            return output;
        }
        if (maskRank == 2 && input.stride(-1) == 0) {
            auto output = at::empty(input.sizes(), input.options());
            int64_t rows = mask.size(0);
            int64_t width = mask.size(1);
            int64_t rowStride = input.stride(-2);
            std::vector<int64_t> prefix;
            for (int64_t axis = 0; axis < inputRank - 2; ++axis) {
                if (input.size(axis) == 1) continue;
                if (!prefix.empty() && prefix.back() == input.size(axis) * input.stride(axis)) {
                    prefix[prefix.size() - 2] *= input.size(axis);
                    prefix.back() = input.stride(axis);
                } else {
                    prefix.insert(prefix.end(), {input.size(axis), input.stride(axis)});
                }
            }
            int64_t prefixRank = prefix.size() / 2;
            int64_t innerSize = prefixRank ? prefix[prefix.size() - 2] : 1;
            int64_t innerStride = prefixRank ? prefix.back() : 0;
            int64_t outerStride = prefixRank == 2 ? prefix[1] : 0;
            at::Tensor metadata = prefixRank > 2 ? upload(input, prefix) : at::Tensor();
            int64_t rowsPerTile = width <= 4096 && width % 8 == 0 ? 4096 / width : 1;
            int64_t segments = ((rows - 1) / rowsPerTile + 1) * ((width - 1) / 4096 + 1);
            uint32_t blocks = std::min<int64_t>(48, planes * segments);
            enqueue("masked_rows", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(masked_rows)(blocks, stream, input.data_ptr(), mask.data_ptr(),
                    output.data_ptr(), planes, rows, width, rowStride, innerSize, innerStride, outerStride,
                    metadata.defined() ? metadata.data_ptr() : nullptr, prefixRank, fill);
            });
            return output;
        }
    }

    int64_t rank = std::max(inputRank, maskRank);
    std::vector<int64_t> shape(rank);
    std::vector<int64_t> meta;
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t inputAxis = axis + inputRank - rank;
        int64_t maskAxis = axis + maskRank - rank;
        int64_t inputSize = inputAxis < 0 ? 1 : input.size(inputAxis);
        int64_t maskSize = maskAxis < 0 ? 1 : mask.size(maskAxis);
        TORCH_CHECK(inputSize == maskSize || inputSize == 1 || maskSize == 1,
                    "masked_fill operands cannot broadcast at dimension ", axis);
        int64_t extent = inputSize == 1 ? maskSize : inputSize;
        shape[axis] = extent;
        if (extent <= 1) continue;
        int64_t inputStride = inputSize == 1 ? 0 : input.stride(inputAxis);
        int64_t maskStride = maskSize == 1 ? 0 : mask.stride(maskAxis);
        size_t end = meta.size();
        if (end && meta[end - 2] == extent * inputStride && meta[end - 1] == extent * maskStride) {
            meta[end - 3] *= extent;
            meta[end - 2] = inputStride;
            meta[end - 1] = maskStride;
        } else {
            meta.insert(meta.end(), {extent, inputStride, maskStride});
        }
    }
    auto output = at::empty(shape, input.options());
    if (output.numel() == 0) return output;
    uint64_t fill = convertFill(input.scalar_type(), value);
    int64_t bytes = input.element_size();
    int64_t dimensions = meta.size() / 3;
    std::array<int64_t, 12> args{};
    at::Tensor metadata;
    if (dimensions <= 4) {
        std::copy(meta.begin(), meta.end(), args.begin());
    } else {
        metadata = upload(input, meta);
    }
    int64_t elements = output.numel();
    uint32_t blocks = std::min<int64_t>(48, (elements - 1) / 256 + 1);
    enqueue("masked_indexed", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(masked_indexed)(blocks, stream, input.data_ptr(), mask.data_ptr(),
            output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr, elements, fill, bytes,
            dimensions, args[0], args[1], args[2], args[3], args[4], args[5],
            args[6], args[7], args[8], args[9], args[10], args[11]);
    });
    return output;
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("mask"), pybind11::arg("value"));
}
