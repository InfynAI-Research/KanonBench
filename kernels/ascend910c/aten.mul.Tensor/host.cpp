#include <torch/extension.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_group_scale.h"
#include "aclrtlaunch_bf16_rows.h"
#include "aclrtlaunch_bf16_pairs.h"
#include "aclrtlaunch_mul_iterator.h"
#include <algorithm>
#include <numeric>

namespace py = pybind11;
using at::Tensor;
using Shape = std::vector<int64_t>;

namespace {
Shape broadcastShape(const Tensor& left, const Tensor& right) {
    if (!right.defined()) return left.sizes().vec();
    const int64_t rank = std::max(left.dim(), right.dim());
    Shape shape(rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t leftAxis = axis + left.dim() - rank;
        const int64_t rightAxis = axis + right.dim() - rank;
        const int64_t first = leftAxis < 0 ? 1 : left.size(leftAxis);
        const int64_t second = rightAxis < 0 ? 1 : right.size(rightAxis);
        TORCH_CHECK(first == second || first == 1 || second == 1,
                    "Incompatible broadcast dimensions at axis ", axis);
        shape[axis] = first == 1 ? second : first;
    }
    return shape;
}

template<class Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return launch(stream);
    });
}

int64_t strideAt(const Tensor& tensor, int64_t axis, int64_t rank) {
    if (!tensor.defined()) return 0;
    const int64_t dim = axis + tensor.dim() - rank;
    return dim < 0 || tensor.size(dim) == 1 ? 0 : tensor.stride(dim);
}

bool scaleLayout(const Tensor& factors, at::IntArrayRef shape, int64_t& width, int64_t& stride) {
    width = 1;
    stride = 0;
    int64_t groups = 1;
    const int64_t rank = shape.size();
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        if (shape[axis] == 1) continue;
        const auto step = strideAt(factors, axis, rank);
        if (groups == 1 && step == 0) {
            width *= shape[axis];
            continue;
        }
        if (groups == 1) stride = step;
        if (step != groups * stride) return false;
        groups *= shape[axis];
    }
    return width > 1 || groups == 1;
}

bool rowLayout(const Tensor& rows, const Tensor& shared, const Shape& shape,
               int64_t& rowStride, uint32_t& laneStride) {
    if (shape.empty() || !shared.defined() || !shared.is_contiguous() ||
        shared.numel() != shape.back() || shape.back() <= 1) return false;
    const int64_t rank = shape.size();
    if (strideAt(shared, rank - 1, rank) != 1) return false;
    const auto lane = strideAt(rows, rank - 1, rank);
    if (lane != 1 && lane != 2) return false;
    laneStride = lane;
    rowStride = 0;
    int64_t count = 1;
    for (int64_t axis = rank - 2; axis >= 0; --axis) {
        if (shape[axis] == 1) continue;
        const auto step = strideAt(rows, axis, rank);
        if (count == 1) rowStride = step;
        if (step != count * rowStride) return false;
        count *= shape[axis];
    }
    return true;
}

int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kBool: return 0;
        case at::kByte: return 1;
        case at::kChar: return 2;
        case at::kShort: return 3;
        case at::kInt: return 4;
        case at::kLong: return 5;
        case at::kHalf: return 6;
        case at::kBFloat16: return 7;
        case at::kFloat: return 8;
        case at::kDouble: return 9;
        case at::kComplexFloat: return 10;
        case at::kComplexDouble: return 11;
        case at::kComplexHalf: return 12;
        case at::kUInt16: return 13;
        case at::kUInt32: return 14;
        case at::kUInt64: return 15;
        default: TORCH_CHECK(false, "Unsupported multiplication dtype ", type);
    }
}

Tensor general(const Tensor& left, const Tensor& right, const at::Scalar& scalar,
               const Shape& shape, at::ScalarType dtype) {
    const int64_t rank = shape.size();
    Shape order(rank), strides(rank);
    std::iota(order.rbegin(), order.rend(), 0);
    auto compare = [&](int64_t first, int64_t second) {
        for (const Tensor* operand : {&left, &right}) {
            const auto firstStep = strideAt(*operand, first, rank);
            const auto secondStep = strideAt(*operand, second, rank);
            if (!firstStep || !secondStep) continue;
            if (firstStep != secondStep) return firstStep > secondStep ? 1 : -1;
            if (shape[first] > shape[second]) return 1;
        }
        return 0;
    };
    for (int64_t index = 1; index < rank; ++index) {
        int64_t current = index;
        for (int64_t prior = index - 1; prior >= 0; --prior) {
            const int decision = compare(order[prior], order[current]);
            if (decision < 0) break;
            if (decision > 0) {
                std::swap(order[prior], order[current]);
                current = prior;
            }
        }
    }
    Shape meta;
    int64_t total = 1;
    for (auto axis : order) {
        strides[axis] = total;
        total *= shape[axis];
        if (shape[axis] == 1) continue;
        const auto leftStep = strideAt(left, axis, rank);
        const auto rightStep = strideAt(right, axis, rank);
        const auto size = meta.size();
        if (size && meta[size - 3] * meta[size - 2] == leftStep &&
            meta[size - 3] * meta[size - 1] == rightStep) {
            meta[size - 3] *= shape[axis];
        } else {
            meta.insert(meta.end(), {shape[axis], leftStep, rightStep});
        }
    }
    auto output = at::empty(shape, left.options().dtype(dtype));
    if (!output.strides().equals(strides)) {
        output.unsafeGetTensorImpl()->set_sizes_and_strides(
            c10::IntArrayRef(shape), c10::IntArrayRef(strides));
    }
    const int32_t dims = meta.size() / 3;
    Tensor descriptor;
    if (dims > 1) descriptor = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    const int64_t leftStep = dims ? meta[1] : 0;
    const int64_t rightStep = dims ? meta[2] : 0;
    const int32_t leftType = typeCode(left.scalar_type());
    const int32_t rightType = right.defined() ? typeCode(right.scalar_type()) : -1;
    const int32_t outType = typeCode(dtype);
    int64_t integer = 0;
    float real = 0, imag = 0;
    if (!right.defined()) {
        if (scalar.isIntegral(true)) integer = scalar.toLong();
        auto value = scalar.toComplexDouble();
        real = value.real();
        imag = value.imag();
    }
    const uint32_t blocks = std::min<int64_t>(48, (total + 1023) / 1024);
    enqueue("mul_iterator", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(mul_iterator)(blocks, stream, left.data_ptr(),
            right.defined() ? right.data_ptr() : left.data_ptr(), output.data_ptr(),
            descriptor.defined() ? descriptor.data_ptr() : left.data_ptr(), total, dims,
            leftStep, rightStep, leftType, rightType, outType, integer, real, imag);
    });
    return output;
}

at::Scalar cpuScalar(const Tensor& value) {
    TORCH_CHECK(value.is_cpu() && value.dim() == 0, "Expected a CPU scalar");
    switch (value.scalar_type()) {
        case at::kBool: return at::Scalar(*value.const_data_ptr<bool>());
        case at::kByte: return at::Scalar(*value.const_data_ptr<uint8_t>());
        case at::kChar: return at::Scalar(*value.const_data_ptr<int8_t>());
        case at::kShort: return at::Scalar(*value.const_data_ptr<int16_t>());
        case at::kInt: return at::Scalar(*value.const_data_ptr<int32_t>());
        case at::kLong: return at::Scalar(*value.const_data_ptr<int64_t>());
        case at::kHalf: return at::Scalar(*value.const_data_ptr<at::Half>());
        case at::kBFloat16: return at::Scalar(*value.const_data_ptr<at::BFloat16>());
        case at::kFloat: return at::Scalar(*value.const_data_ptr<float>());
        case at::kDouble: return at::Scalar(*value.const_data_ptr<double>());
        case at::kComplexFloat: return at::Scalar(*value.const_data_ptr<c10::complex<float>>());
        case at::kComplexDouble: return at::Scalar(*value.const_data_ptr<c10::complex<double>>());
        case at::kComplexHalf: return at::Scalar(*value.const_data_ptr<c10::complex<at::Half>>());
        case at::kUInt16: return at::Scalar(static_cast<int64_t>(*value.const_data_ptr<uint16_t>()));
        case at::kUInt32: return at::Scalar(static_cast<int64_t>(*value.const_data_ptr<uint32_t>()));
        case at::kUInt64: return at::Scalar(*value.const_data_ptr<uint64_t>());
        default: TORCH_CHECK(false, "Unsupported CPU scalar dtype");
    }
}

at::Scalar readScalar(py::handle value) {
    if (py::isinstance<py::bool_>(value)) return at::Scalar(value.cast<bool>());
    if (py::isinstance<py::int_>(value)) return at::Scalar(value.cast<int64_t>());
    if (PyComplex_Check(value.ptr()))
        return at::Scalar(c10::complex<double>(PyComplex_RealAsDouble(value.ptr()),
                                               PyComplex_ImagAsDouble(value.ptr())));
    return at::Scalar(value.cast<double>());
}

at::ScalarType combineTypes(at::ScalarType higher, at::ScalarType lower) {
    if (higher == at::ScalarType::Undefined) return lower;
    if (lower == at::ScalarType::Undefined || c10::isComplexType(higher)) return higher;
    if (c10::isComplexType(lower)) {
        return c10::isFloatingType(higher) ? c10::toComplexType(higher) : lower;
    }
    if (c10::isFloatingType(higher)) return higher;
    if (higher == at::kBool || c10::isFloatingType(lower)) return c10::promoteTypes(higher, lower);
    return higher;
}

at::ScalarType productType(const Tensor& left, const Tensor& right, const at::Scalar& scalar) {
    const auto first = left.scalar_type();
    if (!right.defined()) {
        auto wrapped = scalar.type();
        if (scalar.isFloatingPoint()) wrapped = c10::get_default_dtype_as_scalartype();
        if (scalar.isComplex()) wrapped = c10::typeMetaToScalarType(c10::get_default_complex_dtype());
        return combineTypes(first, wrapped);
    }
    const auto second = right.scalar_type();
    if (first == second) return first;
    if ((left.dim() == 0) == (right.dim() == 0)) return c10::promoteTypes(first, second);
    return left.dim() ? combineTypes(first, second) : combineTypes(second, first);
}

Tensor run(py::object self, py::object other) {
    if (!THPVariable_Check(self.ptr()) || (THPVariable_Check(other.ptr()) &&
        THPVariable_Unpack(self.ptr()).is_cpu() && !THPVariable_Unpack(other.ptr()).is_cpu()))
        std::swap(self, other);
    Tensor left = self.cast<Tensor>();
    Tensor right;
    at::Scalar scalar(0);
    if (THPVariable_Check(other.ptr())) {
        right = other.cast<Tensor>();
    } else {
        scalar = readScalar(other);
    }
    c10::DeviceGuard guard(left.device());
    const auto dtype = productType(left, right, scalar);
    if (right.defined() && right.is_cpu() && right.dim() == 0) {
        scalar = cpuScalar(right);
        right = Tensor();
    }
    TORCH_CHECK(!right.defined() || right.device() == left.device(), "Operands must share a device");
    Shape shape = broadcastShape(left, right);
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
        return at::empty(shape, left.options().dtype(dtype));
    auto needsDouble = [](at::ScalarType type) {
        return type == at::kDouble || type == at::kComplexDouble;
    };
    TORCH_CHECK(!needsDouble(dtype) && !needsDouble(left.scalar_type()) &&
                (!right.defined() || !needsDouble(right.scalar_type())),
                "FP64 arithmetic is unavailable on this AscendC AIV target");
    const int64_t total = c10::multiply_integers(shape);
    if (left.scalar_type() == dtype && (!right.defined() || right.scalar_type() == dtype)) {
        for (int pass = 0; pass < (right.defined() ? 2 : 1); ++pass) {
            Tensor dense = pass ? right : left;
            Tensor factors = pass ? left : right;
            if (dense.numel() != total) continue;
            int64_t width, stride;
            if (dtype == at::kFloat && dense.is_contiguous() && scaleLayout(factors, shape, width, stride)) {
                auto output = at::empty(shape, dense.options());
                const int64_t groups = total / width;
                const uint32_t blocks = std::min<int64_t>(48, (total + 4095) / 4096);
                const uint32_t hostScalar = !factors.defined();
                const float value = hostScalar ? static_cast<float>(scalar.toDouble()) : 0.0f;
                enqueue("group_scale", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(group_scale)(blocks, stream, dense.data_ptr(),
                        hostScalar ? dense.data_ptr() : factors.data_ptr(), output.data_ptr(),
                        groups, width, stride, value, hostScalar);
                });
                return output;
            }
            uint32_t laneStride;
            if (dtype == at::kBFloat16 && rowLayout(dense, factors, shape, stride, laneStride)) {
                auto output = at::empty(shape, dense.options());
                width = shape.back();
                const int64_t rows = total / width;
                constexpr int64_t maxWidth = std::min<int64_t>(4 * 64, 157280 / 22);
                const uintptr_t addresses = reinterpret_cast<uintptr_t>(dense.data_ptr()) |
                    reinterpret_cast<uintptr_t>(factors.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr());
                if (laneStride == 1 && stride == width && !(addresses & 31) &&
                    width <= maxWidth && !(width % 64) && rows >= 24 && rows <= 2 * 48) {
                    const uint32_t pairs = (rows + 1) / 2;
                    enqueue("bf16_pairs", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(bf16_pairs)(pairs, stream, dense.data_ptr(),
                            factors.data_ptr(), output.data_ptr(), uint32_t(rows), uint32_t(width));
                    });
                    return output;
                }
                const uint32_t blocks = std::min<int64_t>(48, rows);
                enqueue("bf16_rows", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(bf16_rows)(blocks, stream, dense.data_ptr(),
                        factors.data_ptr(), output.data_ptr(), rows, width, stride, laneStride);
                });
                return output;
            }
        }
    }
    return general(left, right, scalar, shape, dtype);
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"));
}
