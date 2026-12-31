#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <ATen/ExpandUtils.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <algorithm>
#include <complex>
#include <vector>
#include "mul_types.h"

constexpr int64_t BroadcastCores = 18;

#include "aclrtlaunch_mul_device_f32.h"
#include "aclrtlaunch_mul_host_f32.h"
#include "aclrtlaunch_mul_dense_f32.h"
#include "aclrtlaunch_mul_device_bf16.h"
#include "aclrtlaunch_mul_host_bf16.h"
#include "aclrtlaunch_mul_dense_bf16.h"
#include "aclrtlaunch_mul_bf_rows.h"
#include "aclrtlaunch_mul_factor.h"
#include "aclrtlaunch_mul_bf_gather.h"
#include "aclrtlaunch_mul_repeat_bf16.h"
#include "aclrtlaunch_mul_repeat_f32.h"
#include "aclrtlaunch_mul_stride_bf16.h"
#include "aclrtlaunch_mul_stride_f32.h"
#include "aclrtlaunch_mul_scalar_i64.h"
#include "aclrtlaunch_mul_rows.h"
#include "aclrtlaunch_mul_stream_rows.h"
#include "aclrtlaunch_mul_resident_rows.h"
#include "aclrtlaunch_mul_window.h"
#include "aclrtlaunch_mul_tiled.h"
#include "aclrtlaunch_mul_general.h"

namespace {
namespace py = pybind11;
using Tensor = at::Tensor;

int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kByte: return MulByte;
        case at::kChar: return MulChar;
        case at::kShort: return MulShort;
        case at::kInt: return MulInt;
        case at::kLong: return MulLong;
        case at::kHalf: return MulHalf;
        case at::kFloat: return MulFloat;
        case at::kDouble: return MulDouble;
        case at::kComplexHalf: return MulComplexHalf;
        case at::kComplexFloat: return MulComplexFloat;
        case at::kComplexDouble: return MulComplexDouble;
        case at::kBool: return MulBool;
        case at::kBFloat16: return MulBFloat;
        case at::ScalarType::UInt16: return MulU16;
        case at::ScalarType::UInt32: return MulU32;
        case at::ScalarType::UInt64: return MulU64;
        default: TORCH_CHECK(false, "Unsupported multiplication dtype ", type);
    }
}

at::Scalar pythonScalar(py::handle value) {
    if (PyBool_Check(value.ptr())) return at::Scalar(value.ptr() == Py_True);
    if (PyLong_Check(value.ptr())) return at::Scalar(py::cast<int64_t>(value));
    if (PyFloat_Check(value.ptr())) return at::Scalar(py::cast<double>(value));
    TORCH_CHECK(PyComplex_Check(value.ptr()), "Expected a tensor or numeric scalar");
    return at::Scalar(c10::complex<double>(PyComplex_RealAsDouble(value.ptr()),
                                           PyComplex_ImagAsDouble(value.ptr())));
}

at::ScalarType promotedType(at::ScalarType higher, at::ScalarType lower) {
    if (c10::isComplexType(higher)) return higher;
    if (c10::isComplexType(lower)) {
        return c10::isFloatingType(higher) ? c10::toComplexType(higher) : lower;
    }
    if (c10::isFloatingType(higher)) return higher;
    if (higher == at::kBool || c10::isFloatingType(lower)) return c10::promoteTypes(higher, lower);
    return higher;
}

at::ScalarType multiplicationType(const Tensor& left, const Tensor& right, const at::Scalar& scalar) {
    auto first = left.scalar_type();
    if (!right.defined()) {
        auto second = scalar.type();
        if (scalar.isFloatingPoint()) second = c10::get_default_dtype_as_scalartype();
        if (scalar.isComplex()) second = c10::typeMetaToScalarType(c10::get_default_complex_dtype());
        return promotedType(first, second);
    }
    auto second = right.scalar_type();
    if ((left.dim() == 0) == (right.dim() == 0)) return c10::promoteTypes(first, second);
    return left.dim() == 0 ? promotedType(second, first) : promotedType(first, second);
}

at::Scalar cpuScalar(const Tensor& tensor) {
    at::Scalar value;
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::kHalf, at::kBFloat16, at::kBool,
        tensor.scalar_type(), "mul_cpu_scalar", [&] {
            value = at::Scalar(*tensor.const_data_ptr<scalar_t>());
        });
    if (tensor.is_conj()) value = value.conj();
    if (tensor.is_neg()) value = -value;
    return value;
}

int32_t viewFlags(const Tensor& tensor) {
    return static_cast<int32_t>(tensor.is_neg()) | (static_cast<int32_t>(tensor.is_conj()) << 1);
}

struct Axis {
    int64_t size = 1;
    int64_t left = 0;
    int64_t right = 0;
};

int64_t broadcastStride(const Tensor& tensor, int64_t fromEnd) {
    if (!tensor.defined() || fromEnd > tensor.dim() || tensor.size(-fromEnd) == 1) return 0;
    return tensor.stride(-fromEnd);
}

bool regularRows(const Tensor& tensor, int64_t& pitch) {
    pitch = 0;
    bool found = false;
    int64_t rows = 1;
    for (int64_t dim = tensor.dim() - 2; dim >= 0; --dim) {
        if (tensor.size(dim) == 1) continue;
        if (!found) {
            pitch = tensor.stride(dim);
            found = true;
        } else if (static_cast<__int128>(pitch) * rows != tensor.stride(dim)) {
            return false;
        }
        rows *= tensor.size(dim);
    }
    return true;
}

template <typename Launch>
Tensor enqueue(const char* name, Tensor left, Tensor right, Tensor output, Tensor metadata, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Cannot bind NPU stream");
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [left, right, output, metadata, stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream, left.data_ptr(), right.defined() ? right.data_ptr() : left.data_ptr(),
                      output.data_ptr(), metadata.defined() ? metadata.data_ptr() : left.data_ptr());
    });
    return output;
}

#define LAUNCH_KERNEL(kernel, blocks, ...) \
    return enqueue(#kernel, left, right, output, metadata, \
        [=](aclrtStream stream, void* lhs, void* rhs, void* dst, void* metaPtr) -> int { \
            return ACLRT_LAUNCH_KERNEL(kernel)(blocks, stream, __VA_ARGS__); \
        })

Tensor run(py::object self, py::object other) {
    if (!THPVariable_Check(self.ptr())) std::swap(self, other);
    TORCH_CHECK(THPVariable_Check(self.ptr()), "Multiplication requires a tensor");
    Tensor left = self.cast<Tensor>();
    Tensor right;
    at::Scalar scalar(int64_t(0));
    bool host = !THPVariable_Check(other.ptr());
    if (host) scalar = pythonScalar(other);
    else right = other.cast<Tensor>();
    if (!host && left.device().is_cpu() && !right.device().is_cpu()) std::swap(left, right);
    TORCH_CHECK(!left.device().is_cpu(), "Expected an NPU tensor");
    c10::DeviceGuard guard(left.device());
    auto dtype = multiplicationType(left, right, scalar);
    if (!host && right.device().is_cpu()) {
        TORCH_CHECK(right.dim() == 0, "Only a CPU scalar may accompany an NPU tensor");
        scalar = cpuScalar(right);
        right = Tensor();
        host = true;
    }
    if (!host) {
        TORCH_CHECK(left.device() == right.device(), "Multiplication operands must share a device");
        if (left.numel() < right.numel() ||
            (left.numel() == right.numel() && left.dim() < right.dim())) std::swap(left, right);
    }
    auto shape = host ? left.sizes().vec() : at::infer_size(left.sizes(), right.sizes());
    Tensor output = at::empty(shape, left.options().dtype(dtype));
    Tensor metadata;
    const int64_t total = output.numel();
    if (total == 0) return output;
    auto needsDouble = [](at::ScalarType type) {
        return type == at::kDouble || type == at::kComplexDouble;
    };
    TORCH_CHECK(!needsDouble(dtype) && !needsDouble(left.scalar_type()) &&
                (host || !needsDouble(right.scalar_type())),
                "This AscendC target lacks native FP64 arithmetic and conversions");
    const int32_t leftFlags = viewFlags(left);
    const int32_t rightFlags = host ? 0 : viewFlags(right);
    const bool simple = !leftFlags && !rightFlags && left.scalar_type() == dtype &&
                        (host || right.scalar_type() == dtype) && left.numel() == total;
    const bool floating = dtype == at::kFloat || dtype == at::kBFloat16;
    const bool bf16 = dtype == at::kBFloat16;
    const bool dense = left.is_contiguous();
    const int64_t width = shape.empty() ? 1 : shape.back();
    const int64_t rows = total / width;
    uint64_t hostInteger = 0;
    double hostReal = 0;
    double hostImag = 0;
    if (host) {
        if (scalar.isIntegral(true)) {
            hostInteger = static_cast<uint64_t>(scalar.toLong());
            hostReal = static_cast<double>(scalar.toLong());
        } else if (scalar.isComplex()) {
            auto value = scalar.toComplexDouble();
            hostReal = value.real();
            hostImag = value.imag();
        } else {
            hostReal = scalar.toDouble();
        }
    }
    if (simple && total <= 4096) {
        const uint32_t count = static_cast<uint32_t>(total);
        if (host && dense && dtype == at::kLong && total == 1 && scalar.isIntegral(true)) {
            const int64_t factor = scalar.toLong();
            LAUNCH_KERNEL(mul_scalar_i64, 1, lhs, dst, factor);
        }
        if (host && dense && floating) {
            const float factor = static_cast<float>(hostReal);
            if (bf16) { LAUNCH_KERNEL(mul_host_bf16, 1, lhs, dst, count, factor); }
            LAUNCH_KERNEL(mul_host_f32, 1, lhs, dst, count, factor);
        }
        if (!host && floating && right.is_contiguous()) {
            if (dense && right.numel() == 1) {
                if (bf16) { LAUNCH_KERNEL(mul_device_bf16, 1, lhs, rhs, dst, count); }
                LAUNCH_KERNEL(mul_device_f32, 1, lhs, rhs, dst, count);
            }
            if (dense && right.numel() == total) {
                if (bf16 && count % 16 == 0) {
                    LAUNCH_KERNEL(mul_bf_rows, 1, lhs, rhs, dst, count, count);
                }
                if (bf16) { LAUNCH_KERNEL(mul_dense_bf16, 1, lhs, rhs, dst, count); }
                LAUNCH_KERNEL(mul_dense_f32, 1, lhs, rhs, dst, count);
            }
            if (width > 1 && right.numel() == width && right.dim() > 0 && right.size(-1) == width &&
                left.dim() > 0 && left.size(-1) == width && width % 8 == 0) {
                const uint32_t columns = static_cast<uint32_t>(width);
                if (dense) {
                    if (bf16 && columns % 128 == 0 && count % columns == 0 &&
                        !((reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr())) & 31)) {
                        LAUNCH_KERNEL(mul_factor, 1, lhs, rhs, dst, count, columns, count/columns);
                    }
                    if (bf16 && columns % 16 == 0) {
                        LAUNCH_KERNEL(mul_bf_rows, 1, lhs, rhs, dst, count, columns);
                    }
                    if (bf16) { LAUNCH_KERNEL(mul_repeat_bf16, 1, lhs, rhs, dst, count, columns); }
                    LAUNCH_KERNEL(mul_repeat_f32, 1, lhs, rhs, dst, count, columns);
                }
                int64_t pitch = 0;
                const int64_t step = left.stride(-1);
                const int64_t alignment = 32 / left.element_size();
                if (step > 0 && step <= 4095 / (alignment - 1) && width % alignment == 0 &&
                    regularRows(left, pitch) && pitch >= 0 && pitch <= INT32_MAX / 4) {
                    const uint32_t stride = static_cast<uint32_t>(step);
                    // Each gathered row ends at its DMA padding. No access beyond the last element.
                    if (bf16 && step <= alignment && total * step <= 16384 && pitch >= width * step) {
                        LAUNCH_KERNEL(mul_bf_gather, 1, lhs, rhs, dst, count, columns, pitch, stride);
                    }
                    if (bf16) { LAUNCH_KERNEL(mul_stride_bf16, 1, lhs, rhs, dst, count, columns, pitch, stride); }
                    LAUNCH_KERNEL(mul_stride_f32, 1, lhs, rhs, dst, count, columns, pitch, stride);
                }
            }
        }
    }
    if (simple && !host && dtype == at::kFloat && dense && right.is_contiguous() &&
        right.dim() > 0 && right.size(-1) == 1 && right.numel() == rows) {
        const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(56, rows));
        const uintptr_t addresses = reinterpret_cast<uintptr_t>(left.data_ptr()) |
                                    reinterpret_cast<uintptr_t>(right.data_ptr()) |
                                    reinterpret_cast<uintptr_t>(output.data_ptr());
        if (!(addresses & 31) && width > 0 && width % 64 == 0 && rows > 0 && rows % 8 == 0) {
            const int64_t groups64 = rows / 8;
            const int64_t wave = std::min<int64_t>(groups64, blocks);
            // Integral 32-byte factor groups, two FP32 registers per pair.
            if (width % 128 == 0 && width <= 24576 / 8 &&
                (groups64 - 1) / wave + 1 <= 24576 / (width * 8)) {
                const uint32_t base = static_cast<uint32_t>(groups64 / wave);
                const uint32_t extra = static_cast<uint32_t>(groups64 % wave);
                const uint32_t columns = static_cast<uint32_t>(width);
                const uint32_t cores = static_cast<uint32_t>(wave);
                LAUNCH_KERNEL(mul_window, cores, lhs, rhs, dst, base, extra, columns);
            }
            const int64_t residentBlocks64 = std::min<int64_t>({groups64, blocks, BroadcastCores});
            const int64_t baseGroups64 = groups64 / residentBlocks64;
            const uint32_t extraBlocks = static_cast<uint32_t>(groups64 % residentBlocks64);
            const int64_t maxGroups = baseGroups64 + (extraBlocks != 0);
            const bool fitsElements = width <= 2048 && width % 128 == 0;
            if (maxGroups <= 128 && fitsElements) {
                const uint32_t baseGroups = static_cast<uint32_t>(baseGroups64);
                const uint32_t columns = static_cast<uint32_t>(width);
                const uint32_t residentBlocks = static_cast<uint32_t>(residentBlocks64);
                LAUNCH_KERNEL(mul_resident_rows, residentBlocks, lhs, rhs, dst,
                              baseGroups, extraBlocks, columns);
            }
            if (width <= 4096 && rows >= static_cast<int64_t>(blocks) * 8 &&
                rows <= static_cast<int64_t>(blocks) * 4096) {
                const uint32_t groups = static_cast<uint32_t>(groups64);
                const uint32_t columns = static_cast<uint32_t>(width);
                LAUNCH_KERNEL(mul_stream_rows, blocks, lhs, rhs, dst, groups, columns);
            }
        }
        LAUNCH_KERNEL(mul_rows, blocks, lhs, rhs, dst, rows, width);
    }
    std::vector<Axis> axes;
    for (int64_t fromEnd = 1; fromEnd <= static_cast<int64_t>(shape.size()); ++fromEnd) {
        const int64_t size = shape[shape.size() - fromEnd];
        if (size == 1) continue;
        Axis current{size, broadcastStride(left, fromEnd), broadcastStride(right, fromEnd)};
        if (!axes.empty()) {
            auto& previous = axes.back();
            if (static_cast<__int128>(previous.left) * previous.size == current.left &&
                static_cast<__int128>(previous.right) * previous.size == current.right) {
                previous.size *= size;
                continue;
            }
        }
        axes.push_back(current);
    }
    if (axes.empty()) axes.emplace_back();
    if (simple && !host && dtype == at::kFloat && right.numel() == total && total > 4096 &&
        axes.size() >= 2 && axes.size() <= 4 && axes[1].left == 1 && axes[1].right == 1 &&
        axes[0].left >= axes[1].size && axes[0].right >= axes[1].size &&
        axes[0].left <= INT32_MAX / 4 && axes[0].right <= INT32_MAX / 4 &&
        axes[0].size <= INT32_MAX / 4) {
        std::array<Axis, 4> dims{};
        std::copy(axes.begin(), axes.end(), dims.begin());
        const int64_t tiles = dims[3].size * dims[2].size * ((dims[1].size + 63) / 64) *
                              ((dims[0].size + 63) / 64);
        const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(56, tiles));
        LAUNCH_KERNEL(mul_tiled, blocks, lhs, rhs, dst, dims[3].size, dims[2].size, dims[1].size,
                      dims[0].size, dims[3].left, dims[2].left, dims[0].left, dims[3].right,
                      dims[2].right, dims[0].right);
    }
    const int32_t rank = static_cast<int32_t>(axes.size());
    std::array<Axis, 3> inlineAxes{};
    std::copy_n(axes.begin(), std::min<int32_t>(rank, 3), inlineAxes.begin());
    if (rank > 3) {
        std::vector<int64_t> meta;
        meta.reserve((rank - 3) * 3);
        for (int32_t dim = 3; dim < rank; ++dim) {
            meta.insert(meta.end(), {axes[dim].size, axes[dim].left, axes[dim].right});
        }
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    }
    const int32_t leftType = typeCode(left.scalar_type());
    const int32_t rightType = host ? leftType : typeCode(right.scalar_type());
    const int32_t outputType = typeCode(dtype);
    const int32_t hostFlag = host ? 1 : 0;
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(56, 1 + (total - 1) / 4096));
    LAUNCH_KERNEL(mul_general, blocks, lhs, rhs, dst, metaPtr, total, leftType, rightType, outputType,
                  leftFlags, rightFlags, rank, inlineAxes[0].size, inlineAxes[0].left, inlineAxes[0].right,
                  inlineAxes[1].size, inlineAxes[1].left, inlineAxes[1].right, inlineAxes[2].size,
                  inlineAxes[2].left, inlineAxes[2].right, hostFlag, hostInteger,
                  static_cast<float>(hostReal), static_cast<float>(hostImag));
}

#undef LAUNCH_KERNEL
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("other"));
}
