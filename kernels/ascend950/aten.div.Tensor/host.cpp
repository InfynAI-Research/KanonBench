#include <torch/extension.h>
#include <c10/core/ScalarType.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include "div_types.h"
#include "aclrtlaunch_div_scale_fp32.h"
#include "aclrtlaunch_div_scale_fp32_single.h"
#include "aclrtlaunch_div_scale_fp32_wide.h"
#include "aclrtlaunch_div_scale_bf16.h"
#include "aclrtlaunch_div_identity.h"
#include "aclrtlaunch_div_original.h"
#include "aclrtlaunch_div_mixed.h"
#include "aclrtlaunch_div_strided.h"

namespace py = pybind11;
namespace {
using Tensor = at::Tensor;
using Dtype = at::ScalarType;
using Dims = std::vector<int64_t>;

int32_t typeCode(Dtype type) {
    switch (type) {
        case Dtype::Bool: return DivBool;
        case Dtype::Byte: return DivU8;
        case Dtype::Char: return DivI8;
        case Dtype::Short: return DivI16;
        case Dtype::Int: return DivI32;
        case Dtype::Long: return DivI64;
        case Dtype::UInt16: return DivU16;
        case Dtype::UInt32: return DivU32;
        case Dtype::UInt64: return DivU64;
        case Dtype::Half: return DivF16;
        case Dtype::BFloat16: return DivBF16;
        case Dtype::Float: return DivF32;
        case Dtype::Double:
        case Dtype::ComplexDouble:
            TORCH_CHECK(false, "Ascend 950 does not support native FP64 division");
        case Dtype::ComplexHalf: return DivC16;
        case Dtype::ComplexFloat: return DivC32;
        default: TORCH_CHECK(false, "Unsupported division dtype ", type);
    }
}

int32_t flags(const Tensor& input) {
    return int32_t(input.is_conj()) | (int32_t(input.is_neg()) << 1);
}

template <typename Launch>
Tensor enqueue(const Tensor& output, Launch launch) {
    if (!output.numel()) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    uint32_t blocks = std::min<int64_t>(56, (output.numel() - 1) / 1024 + 1);
    at_npu::native::OpCommand::RunOpApiV2("kanon_div", [launch, stream, blocks]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(blocks, stream);
    });
    return output;
}

Tensor scalarDense(const Tensor& input, double value) {
    auto output = at::empty(input.sizes(), input.options());
    int64_t count = input.numel();
    int32_t bf16 = input.scalar_type() == at::kBFloat16;
    float original = static_cast<float>(value);
    float reciprocal = std::isnormal(original) ? static_cast<float>(1.0 / value) : 0.0f;
    bool scale = std::isnormal(original) && std::isnormal(reciprocal);
    return enqueue(output, [=](uint32_t blocks, aclrtStream stream) -> int {
        auto source = input.data_ptr();
        auto destination = output.data_ptr();
        if (value == 1.0) {
            return ACLRT_LAUNCH_KERNEL(div_identity)(blocks, stream, source, destination, count, bf16);
        }
        if (!scale) {
            return ACLRT_LAUNCH_KERNEL(div_original)(blocks, stream, source, destination, count, original, bf16);
        }
        if (bf16) {
            return ACLRT_LAUNCH_KERNEL(div_scale_bf16)(blocks, stream, source, destination, count, reciprocal);
        }
        if (count <= 56 * 4096 && count % 64 == 0 &&
            ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination)) & 31) == 0) {
            if (count > 4096 && count <= 8192) {
                return ACLRT_LAUNCH_KERNEL(div_scale_fp32_wide)(
                    1, stream, source, destination, static_cast<uint32_t>(count), reciprocal);
            }
            uint32_t groups = static_cast<uint32_t>(count / 64);
            uint32_t scaleBlocks = std::min<uint32_t>(56, (groups + 63) / 64);
            return ACLRT_LAUNCH_KERNEL(div_scale_fp32_single)(
                scaleBlocks, stream, source, destination, groups / scaleBlocks, groups % scaleBlocks, reciprocal);
        }
        return ACLRT_LAUNCH_KERNEL(div_scale_fp32)(blocks, stream, source, destination, count, reciprocal);
    });
}

Dims alignedStrides(const Tensor& input, const Dims& shape) {
    Dims strides(shape.size(), 0);
    if (!input.defined()) return strides;
    int64_t shift = int64_t(shape.size()) - input.dim();
    for (int64_t axis = 0; axis < input.dim(); ++axis) {
        if (input.size(axis) != 1 || shape[axis + shift] == 1) {
            strides[axis + shift] = input.stride(axis);
        }
    }
    return strides;
}

Dims outputStrides(const Dims& shape, const Dims& left, const Dims& right) {
    Dims order(shape.size()), strides(shape.size());
    std::iota(order.rbegin(), order.rend(), 0);
    auto compare = [&](int64_t first, int64_t second) {
        for (const auto* operand : {&left, &right}) {
            auto outer = (*operand)[first], inner = (*operand)[second];
            if (!outer || !inner) continue;
            if (outer != inner) return outer > inner ? 1 : -1;
            if (shape[first] > shape[second]) return 1;
        }
        return 0;
    };
    for (int64_t index = 1; index < int64_t(order.size()); ++index) {
        int64_t current = index;
        for (int64_t prev = index - 1; prev >= 0; --prev) {
            auto relation = compare(order[prev], order[current]);
            if (relation < 0) break;
            if (relation > 0) {
                std::swap(order[prev], order[current]);
                current = prev;
            }
        }
    }
    int64_t stride = 1;
    for (auto axis : order) {
        strides[axis] = stride;
        stride *= std::max<int64_t>(shape[axis], 1);
    }
    return strides;
}

Tensor strided(const Tensor& left, const Tensor& right, const at::Scalar& scalar, Dtype dtype) {
    Dims shape = left.sizes().vec();
    if (right.defined()) {
        shape = at::infer_size(left.sizes(), right.sizes());
    }
    auto leftStrides = alignedStrides(left, shape);
    auto rightStrides = alignedStrides(right, shape);
    auto strides = outputStrides(shape, leftStrides, rightStrides);
    auto output = at::empty_strided(shape, strides, left.options().dtype(dtype));
    if (!output.numel()) return output;
    DivLayout layout{};
    layout.count = output.numel();
    layout.leftType = typeCode(left.scalar_type());
    layout.leftFlags = flags(left);
    layout.outputType = typeCode(dtype);
    layout.rightType = right.defined() ? typeCode(right.scalar_type()) : -1;
    if (right.defined()) {
        layout.rightFlags = flags(right);
    } else {
        auto value = scalar.toComplexDouble();
        layout.scalarReal = value.real();
        layout.scalarImag = value.imag();
    }
    std::vector<DivAxis> axes;
    for (size_t index = 0; index < shape.size(); ++index) {
        if (shape[index] == 1) continue;
        DivAxis axis{shape[index], leftStrides[index], rightStrides[index], strides[index]};
        if (!axes.empty()) {
            auto& previous = axes.back();
            if (previous.left == axis.left * axis.size &&
                previous.right == axis.right * axis.size &&
                previous.output == axis.output * axis.size) {
                axis.size *= previous.size;
                previous = axis;
                continue;
            }
        }
        axes.push_back(axis);
    }
    layout.rank = axes.size();
    Tensor metadata;
    if (axes.size() <= 4) {
        std::copy(axes.begin(), axes.end(), layout.axes);
    } else {
        Dims meta;
        meta.reserve(axes.size() * 4);
        for (const auto& axis : axes) {
            meta.insert(meta.end(), {axis.size, axis.left, axis.right, axis.output});
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    }
    return enqueue(output, [=](uint32_t blocks, aclrtStream stream) -> int {
        DivLayout launchLayout = layout;
        return ACLRT_LAUNCH_KERNEL(div_strided)(blocks, stream, left.data_ptr(),
            right.defined() ? right.data_ptr() : nullptr, output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, &launchLayout);
    });
}

at::Scalar readHostScalar(const Tensor& input) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 0 && input.layout() == at::kStrided);
    auto value = AT_DISPATCH_SWITCH(input.scalar_type(), "readHostScalar",
        AT_DISPATCH_CASE_ALL_TYPES_AND_COMPLEX_AND3(at::kBool, at::kHalf, at::kBFloat16, [&]() {
            return at::Scalar(*input.const_data_ptr<scalar_t>());
        })
        AT_DISPATCH_CASE(at::kComplexHalf, [&]() {
            auto number = *input.const_data_ptr<scalar_t>();
            return at::Scalar(c10::complex<double>(number.real(), number.imag()));
        })
        AT_DISPATCH_CASE(at::kUInt16, [&]() { return at::Scalar(*input.const_data_ptr<scalar_t>()); })
        AT_DISPATCH_CASE(at::kUInt32, [&]() { return at::Scalar(*input.const_data_ptr<scalar_t>()); })
        AT_DISPATCH_CASE(at::kUInt64, [&]() { return at::Scalar(*input.const_data_ptr<scalar_t>()); }));
    if (input.is_conj()) value = value.conj();
    if (input.is_neg()) value = -value;
    return value;
}

Dtype combineTypes(Dtype higher, Dtype lower) {
    if (at::isComplexType(higher)) return higher;
    if (at::isComplexType(lower)) {
        if (at::isFloatingType(higher)) return c10::toComplexType(higher);
        return lower;
    }
    if (at::isFloatingType(higher)) return higher;
    if (higher == at::kBool || at::isFloatingType(lower)) {
        return c10::promoteTypes(higher, lower);
    }
    return higher;
}

Dtype divisionType(const Tensor& left, const Tensor& right, const at::Scalar& scalar) {
    auto defaultFloat = c10::get_default_dtype_as_scalartype();
    auto leftType = left.scalar_type();
    Dtype result;
    if (right.defined()) {
        auto rightType = right.scalar_type();
        if ((left.dim() == 0) == (right.dim() == 0)) {
            result = c10::promoteTypes(leftType, rightType);
        } else if (left.dim() == 0) {
            result = combineTypes(rightType, leftType);
        } else {
            result = combineTypes(leftType, rightType);
        }
    } else {
        auto scalarType = scalar.isComplex() ? c10::toComplexType(defaultFloat)
                        : scalar.isFloatingPoint() ? defaultFloat
                        : scalar.isBoolean() ? at::kBool : at::kLong;
        result = combineTypes(leftType, scalarType);
    }
    return at::isIntegralType(result, true) ? defaultFloat : result;
}

Tensor run(Tensor left, py::object other) {
    c10::DeviceGuard guard(left.device());
    Tensor right;
    Tensor hostOperand;
    at::Scalar scalar(0);
    if (THPVariable_Check(other.ptr())) {
        right = py::cast<Tensor>(other);
        if (right.device().is_cpu() && right.dim() == 0) {
            hostOperand = right;
            scalar = readHostScalar(right);
            right = Tensor();
        } else {
            TORCH_CHECK(right.device() == left.device(), "Division operands must share a device");
        }
    } else if (PyBool_Check(other.ptr())) {
        scalar = other.cast<bool>();
    } else if (PyLong_Check(other.ptr())) {
        scalar = other.cast<int64_t>();
    } else if (PyComplex_Check(other.ptr())) {
        scalar = c10::complex<double>(PyComplex_RealAsDouble(other.ptr()),
                                      PyComplex_ImagAsDouble(other.ptr()));
    } else {
        scalar = other.cast<double>();
    }
    auto inputType = left.scalar_type();
    if (!right.defined() && !scalar.isComplex() && (!hostOperand.defined() || left.dim() > 0) &&
        (inputType == at::kFloat || inputType == at::kBFloat16) &&
        left.is_contiguous() && !flags(left)) {
        return scalarDense(left, scalar.toDouble());
    }
    if (right.defined() && inputType == at::kFloat && right.scalar_type() == at::kLong &&
        left.is_contiguous() && right.is_contiguous() && !flags(left) && !flags(right) &&
        left.sizes().equals(right.sizes())) {
        auto output = at::empty(left.sizes(), left.options());
        return enqueue(output, [=](uint32_t blocks, aclrtStream stream) -> int {
            return ACLRT_LAUNCH_KERNEL(div_mixed)(blocks, stream, left.data_ptr(),
                right.data_ptr(), output.data_ptr(), left.numel());
        });
    }
    auto dtype = divisionType(left, right.defined() ? right : hostOperand, scalar);
    return strided(left, right, scalar, dtype);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"));
}
