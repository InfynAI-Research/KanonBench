#define KANON_TUNE_CORE_COUNT 24

#include <torch/extension.h>
#include <pybind11/complex.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_add_subvector.h"
#include "aclrtlaunch_add_single_word.h"
#include "aclrtlaunch_add_scalar.h"
#include "aclrtlaunch_add_float.h"
#include "aclrtlaunch_add_stream.h"
#include "aclrtlaunch_add_slabs.h"
#include "aclrtlaunch_add_bfloat.h"
#include "aclrtlaunch_add_bfloat_whole.h"
#include "aclrtlaunch_add_rows.h"
#include "aclrtlaunch_add_pair_rows.h"
#include "aclrtlaunch_add_scalar_vectors.h"
#include "aclrtlaunch_add_strided.h"
#include <algorithm>
#include <complex>
#include <vector>

namespace py = pybind11;
using at::Tensor;
using at::Scalar;

static Scalar readScalar(const py::handle &value) {
    if (PyBool_Check(value.ptr())) return Scalar(value.cast<bool>());
    if (PyLong_Check(value.ptr())) return Scalar(value.cast<int64_t>());
    if (PyComplex_Check(value.ptr())) {
        auto number = value.cast<std::complex<double>>();
        return Scalar(c10::complex<double>(number.real(), number.imag()));
    }
    return Scalar(value.cast<double>());
}

template <typename Launch>
static void enqueue(const char *name, Launch launch) {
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

static uint32_t blockCount(int64_t count) {
    return static_cast<uint32_t>(std::min<int64_t>(56, 1 + (count - 1) / 4096));
}

struct Axis {
    int64_t size, left, right, output;
};

static int64_t extent(const Tensor &tensor, int64_t axis) {
    return !tensor.defined() || axis < 0 ? 1 : tensor.size(axis);
}

static int64_t broadcastStride(const Tensor &tensor, int64_t axis) {
    return extent(tensor, axis) == 1 ? 0 : tensor.stride(axis);
}

static at::ScalarType combineTypes(at::ScalarType higher, at::ScalarType lower) {
    if (c10::isComplexType(higher)) return higher;
    if (c10::isComplexType(lower)) {
        return c10::isFloatingType(higher) ? c10::toComplexType(higher) : lower;
    }
    if (c10::isFloatingType(higher)) return higher;
    if (higher == at::kBool || c10::isFloatingType(lower)) return c10::promoteTypes(higher, lower);
    return higher;
}

static at::ScalarType additionType(const Tensor &left, const Tensor &right, const Scalar &scalar) {
    const auto lhs = left.scalar_type();
    if (right.defined()) {
        const auto rhs = right.scalar_type();
        if ((left.dim() == 0) == (right.dim() == 0)) return c10::promoteTypes(lhs, rhs);
        return left.dim() ? combineTypes(lhs, rhs) : combineTypes(rhs, lhs);
    }
    auto rhs = scalar.type();
    if (scalar.isFloatingPoint()) rhs = c10::get_default_dtype_as_scalartype();
    if (scalar.isComplex()) rhs = c10::toComplexType(c10::get_default_dtype_as_scalartype());
    return combineTypes(lhs, rhs);
}

static Tensor run(Tensor left, py::object other, py::object alphaObject) {
    c10::DeviceGuard guard(left.device());
    const bool tensorRhs = THPVariable_Check(other.ptr());
    Tensor right = tensorRhs ? other.cast<Tensor>() : Tensor();
    Scalar scalar = tensorRhs ? Scalar(0) : readScalar(other);
    Scalar alpha = readScalar(alphaObject);
    if (tensorRhs) {
        TORCH_CHECK(right.device() == left.device(), "add operands must share a device");
    }
    const auto leftType = left.scalar_type();
    const int32_t flags = static_cast<int32_t>(left.is_conj()) |
        (static_cast<int32_t>(tensorRhs && right.is_conj()) << 1) |
        (static_cast<int32_t>(left.is_neg()) << 2) |
        (static_cast<int32_t>(tensorRhs && right.is_neg()) << 3);
    const bool realAlpha = !alpha.isComplex() && !alpha.isBoolean();
    if (!flags && realAlpha && left.is_contiguous()) {
        const int64_t length = left.numel();
        if (!tensorRhs && leftType == at::kFloat && !scalar.isComplex()) {
            auto output = at::empty(left.sizes(), left.options());
            if (!length) return output;
            const float value = scalar.toFloat();
            const float scale = alpha.toFloat();
            if (length == 1 &&
                (reinterpret_cast<uintptr_t>(output.data_ptr()) & (alignof(uint64_t) - 1)) == 0) {
                enqueue("add_single_word", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_single_word)(1, stream, left.data_ptr(),
                        output.data_ptr(), value, scale);
                });
            } else if (length <= 256 / sizeof(float)) {
                enqueue("add_subvector", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_subvector)(1, stream, left.data_ptr(),
                        output.data_ptr(), static_cast<uint32_t>(length), value, scale);
                });
            } else if (length <= (32 * 1024) / static_cast<int64_t>(sizeof(float)) &&
                       length % (256 / sizeof(float)) == 0 &&
                       ((reinterpret_cast<uintptr_t>(left.data_ptr()) |
                         reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
                // One private 32 KiB tile. A whole vector is always valid.
                const uint32_t count = static_cast<uint32_t>(length);
                enqueue("add_scalar_vectors", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_scalar_vectors)(1, stream,
                        left.data_ptr(), output.data_ptr(), count, value, scale);
                });
            } else {
                enqueue("add_scalar", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_scalar)(blockCount(length), stream, left.data_ptr(), output.data_ptr(), length, value, scale);
                });
            }
            return output;
        }
        if (tensorRhs && (leftType == at::kFloat || leftType == at::kBFloat16) &&
            right.scalar_type() == leftType && right.is_contiguous() && left.sizes().equals(right.sizes())) {
            auto output = at::empty(left.sizes(), left.options());
            if (!length) return output;
            const float scale = alpha.toFloat();
            const uint32_t blocks = blockCount(length);
            if (leftType == at::kFloat) {
                if (length >= 56 * 6144 && length % 64 == 0 && alpha.toDouble() == 1.0 &&
                    ((reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr()) |
                      reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
                    constexpr int64_t capacity = 3 * (32768 / sizeof(float));
                    if (length <= 56 * capacity) {
                        const uint32_t active = static_cast<uint32_t>(1 + (length - 1) / capacity);
                        enqueue("add_slabs", [=](aclrtStream stream) {
                            return ACLRT_LAUNCH_KERNEL(add_slabs)(active, stream, left.data_ptr(),
                                right.data_ptr(), output.data_ptr(), static_cast<uint32_t>(length));
                        });
                        return output;
                    }
                    const uint32_t streamBlocks = std::min<uint32_t>(blocks, KANON_TUNE_CORE_COUNT);
                    enqueue("add_stream", [=](aclrtStream stream) {
                        return ACLRT_LAUNCH_KERNEL(add_stream)(streamBlocks, stream, left.data_ptr(), right.data_ptr(), output.data_ptr(), length);
                    });
                    return output;
                }
                enqueue("add_float", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_float)(blocks, stream, left.data_ptr(), right.data_ptr(), output.data_ptr(), length, scale);
                });
            } else if (length % 128 == 0 && length <= 32768 &&
                       alpha.toDouble() == 1.0 &&
                       ((reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr()) |
                         reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
                enqueue("add_bfloat_whole", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_bfloat_whole)(1, stream, left.data_ptr(), right.data_ptr(),
                                                                output.data_ptr(), static_cast<uint32_t>(length));
                });
            } else {
                enqueue("add_bfloat", [=](aclrtStream stream) {
                    return ACLRT_LAUNCH_KERNEL(add_bfloat)(blocks, stream, left.data_ptr(), right.data_ptr(), output.data_ptr(), length, scale);
                });
            }
            return output;
        }
    }
    const auto resultType = additionType(left, right, scalar);
    const bool integral = c10::isIntegralType(resultType, true);
    TORCH_CHECK(!alpha.isBoolean() || resultType == at::kBool, "Boolean alpha requires a Boolean result");
    TORCH_CHECK(!integral || alpha.isIntegral(true), "Integer results require integral alpha");
    TORCH_CHECK(!alpha.isComplex() || c10::isComplexType(resultType), "Complex alpha requires complex output");
    const int64_t rightRank = tensorRhs ? right.dim() : 0;
    const int64_t rank = std::max(left.dim(), rightRank);
    std::vector<int64_t> shape(rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
        auto leftSize = extent(left, axis + left.dim() - rank);
        auto rightSize = extent(right, axis + rightRank - rank);
        TORCH_CHECK(leftSize == rightSize || leftSize == 1 || rightSize == 1, "Incompatible add dimensions");
        shape[axis] = leftSize == 1 ? rightSize : leftSize;
    }
    auto options = left.options().dtype(resultType);
    auto output = left.sizes().equals(shape) && left.is_non_overlapping_and_dense()
        ? at::empty_like(left, options, at::MemoryFormat::Preserve)
        : at::empty(shape, options);
    const int64_t length = output.numel();
    if (!length) return output;
    std::vector<Axis> axes;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (shape[axis] == 1) continue;
        Axis current{shape[axis], broadcastStride(left, axis + left.dim() - rank),
                     broadcastStride(right, axis + rightRank - rank), output.stride(axis)};
        if (!axes.empty() && axes.back().left == current.size * current.left &&
            axes.back().right == current.size * current.right &&
            axes.back().output == current.size * current.output) {
            current.size *= axes.back().size;
            axes.back() = current;
        } else {
            axes.push_back(current);
        }
    }
    if (axes.empty()) axes.push_back({1, 0, 0, 0});
    const auto inner = axes.back();
    const auto outer = axes.size() > 1 ? axes[axes.size() - 2] : Axis{1, 0, 0, 0};
    if (!flags && tensorRhs && axes.size() == 2 && inner.left == 0 && inner.right == 0 &&
        inner.output == 1 && outer.output == inner.size && outer.left == 1 && outer.right == 1 &&
        leftType == right.scalar_type() && (leftType == at::kFloat || leftType == at::kBFloat16)) {
        const int32_t bf16 = leftType == at::kBFloat16;
        const float scale = alpha.toFloat();
        // Both inner strides are zero. Compute one sum per row and expand
        // in registers. Rows need only DMA alignment, not a power-of-two width.
        constexpr int64_t outputBytes = 32 * 1024;
        const int64_t bytes = left.element_size();
        if (realAlpha && alpha.toDouble() == 1.0 && inner.size <= outputBytes / bytes &&
            inner.size % (32 / bytes) == 0) {
            const uint32_t width = static_cast<uint32_t>(inner.size);
            const uint32_t batch = static_cast<uint32_t>(std::min<int64_t>(256 / bytes,
                                                       outputBytes / (bytes * inner.size)));
            const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>(56, 1 + (outer.size - 1) / batch));
            enqueue("add_pair_rows", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(add_pair_rows)(grid, stream, left.data_ptr(), right.data_ptr(),
                    output.data_ptr(), outer.size, width, batch, bf16);
            });
            return output;
        }
        const uint32_t blocks = std::min<int64_t>(56, outer.size);
        enqueue("add_rows", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(add_rows)(blocks, stream, left.data_ptr(), right.data_ptr(), output.data_ptr(),
                                                outer.size, inner.size, scale, bf16);
        });
        return output;
    }
    Tensor metadata;
    const int32_t dimensions = static_cast<int32_t>(axes.size());
    if (dimensions > 2) {
        std::vector<int64_t> meta;
        for (int32_t axis = 0; axis < dimensions - 1; ++axis) {
            auto item = axes[axis];
            meta.insert(meta.end(), {item.size, item.left, item.right, item.output});
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    }
    const int32_t leftCode = static_cast<int32_t>(leftType);
    const int32_t rightCode = tensorRhs ? static_cast<int32_t>(right.scalar_type()) : -1;
    const int32_t resultCode = static_cast<int32_t>(resultType);
    auto supported = [](at::ScalarType type) {
        switch (type) {
            case at::kByte: case at::kChar: case at::kShort: case at::kInt: case at::kLong:
            case at::kUInt16: case at::kUInt32: case at::kUInt64: case at::kBool:
            case at::kHalf: case at::kBFloat16: case at::kFloat:
            case at::kComplexHalf: case at::kComplexFloat: return true;
            default: return false;
        }
    };
    TORCH_CHECK(supported(leftType) && (!tensorRhs || supported(right.scalar_type())) && supported(resultType),
                "Unsupported AscendC add dtype. This target rejects native FP64 arithmetic.");
    const auto value = scalar.toComplexFloat();
    const auto scale = alpha.toComplexFloat();
    const int64_t integerValue = integral ? scalar.toLong() : 0;
    const int64_t integerScale = integral ? alpha.toLong() : 0;
    const uint32_t blocks = std::min<int64_t>(56, 1 + (length - 1) / 256);
    enqueue("add_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(add_strided)(blocks, stream, left.data_ptr(),
            tensorRhs ? right.data_ptr() : left.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : left.data_ptr(), length,
            leftCode, rightCode, resultCode, flags, dimensions, inner.size, inner.left, inner.right, inner.output,
            outer.left, outer.right, outer.output, value.real(), value.imag(), scale.real(), scale.imag(),
            integerValue, integerScale);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"), py::kw_only(), py::arg("alpha") = 1);
}
