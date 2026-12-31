#include "aclrtlaunch_add_columns.h"
#include "aclrtlaunch_add_stripes.h"
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_dense_add.h"
#include "aclrtlaunch_scalar_add.h"
#include "aclrtlaunch_compact_add.h"
#include "aclrtlaunch_dense_bf16_add.h"
#include "aclrtlaunch_strided_add.h"
#include "config.h"
#include "types.h"

namespace py = pybind11;
using Tensor = at::Tensor;
using Shape = std::vector<int64_t>;

static int32_t typeCode(at::ScalarType dtype) {
    switch (dtype) {
        case at::kByte: return U8;
        case at::kChar: return I8;
        case at::kShort: return I16;
        case at::kInt: return I32;
        case at::kLong: return I64;
        case at::kHalf: return F16;
        case at::kFloat: return F32;
        case at::kDouble: return F64;
        case at::kBool: return BOOL;
        case at::kBFloat16: return BF16;
        default: TORCH_CHECK(false, "Unsupported add dtype ", dtype);
    }
}

static at::Scalar number(const py::handle &value) {
    if (PyBool_Check(value.ptr())) return at::Scalar(value.cast<bool>());
    if (PyLong_Check(value.ptr())) return at::Scalar(value.cast<int64_t>());
    return at::Scalar(value.cast<double>());
}

static at::ScalarType combineTypes(at::ScalarType higher, at::ScalarType lower) {
    if (at::isFloatingType(higher)) return higher;
    if (higher == at::kBool || at::isFloatingType(lower))
        return c10::promoteTypes(higher, lower);
    return higher;
}

static at::ScalarType promotedType(const Tensor &self, const Tensor &rhs, const at::Scalar &value) {
    auto left = self.scalar_type();
    if (!rhs.defined()) {
        auto wrapped = value.isFloatingPoint() ? c10::get_default_dtype_as_scalartype()
                      : value.isBoolean() ? at::kBool : at::kLong;
        return combineTypes(left, wrapped);
    }
    auto right = rhs.scalar_type();
    if ((self.dim() == 0) == (rhs.dim() == 0)) return c10::promoteTypes(left, right);
    return self.dim() ? combineTypes(left, right) : combineTypes(right, left);
}

static uint32_t blocks(int64_t count, int64_t grain, int64_t cap = 48) {
    return static_cast<uint32_t>(std::min(cap, 1 + (count - 1) / grain));
}

template<class Launch>
static void enqueue(const char *name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        return launch(stream);
    });
}

static Tensor compact(const Tensor &left, const Tensor &right, Tensor output, int64_t columns) {
    int64_t rows = output.numel() / columns;
    if (!rows) return output;
    constexpr uint32_t lanes = 256 / sizeof(float);
    constexpr uint32_t line = 32 / sizeof(uint16_t);
    constexpr uint32_t widthLimit = 256 / sizeof(uint16_t);
    constexpr uint32_t maxCores = 48;
    if (columns <= widthLimit && columns % line == 0 && rows % line == 0 &&
        rows <= maxCores * lanes && !((uintptr_t(left.data_ptr()) | uintptr_t(right.data_ptr()) |
                                        uintptr_t(output.data_ptr())) & 31u)) {
        uint32_t portion = lanes;
        while (rows % portion) portion >>= 1;
        const uint32_t tasks = rows / portion;
        if (tasks <= maxCores) {
            enqueue("add_columns", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(add_columns)(tasks, stream, left.data_ptr(), right.data_ptr(),
                                                       output.data_ptr(), portion, static_cast<uint32_t>(columns));
            });
            return output;
        }
    }
    uint32_t cores = blocks(rows, columns == 1 ? 512 : std::max<int64_t>(1, 512 / columns));
    enqueue("compact_add", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(compact_add)(cores, stream, left.data_ptr(), right.data_ptr(),
                                               output.data_ptr(), rows, columns);
    });
    return output;
}

static Tensor run(Tensor self, py::object other, py::object alphaArg) {
    c10::DeviceGuard guard(self.device());
    bool scalar = !THPVariable_Check(other.ptr());
    Tensor rhs;
    at::Scalar value(0);
    if (scalar) value = number(other);
    else {
        rhs = other.cast<Tensor>();
        TORCH_CHECK(rhs.device() == self.device(), "Expected both inputs on the same device");
    }
    auto alpha = number(alphaArg);
    bool unit = alpha.toDouble() == 1.0;
    auto dtype = self.scalar_type();
    bool contiguous = self.is_contiguous();
    int64_t count = self.numel();
    if (unit && !alpha.isBoolean() && contiguous && dtype == at::kFloat && scalar) {
        auto output = at::empty(self.sizes(), self.options());
        if (!count) return output;
        float addend = value.toFloat();
        uint32_t cores = blocks(count, 512);
        enqueue("scalar_add", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(scalar_add)(cores, stream, self.data_ptr(), output.data_ptr(), count, addend);
        });
        return output;
    }
    if (unit && !alpha.isBoolean() && !scalar && contiguous && rhs.is_contiguous() &&
        dtype == rhs.scalar_type() && self.sizes().equals(rhs.sizes()) &&
        (dtype == at::kFloat || dtype == at::kBFloat16)) {
        auto output = at::empty(self.sizes(), self.options());
        if (!count) return output;
        if (dtype == at::kBFloat16) {
            constexpr int64_t tile = KANON_TUNE_TILE_ELEMENTS;
            int64_t tiles = 1 + (count - 1) / tile;
            if (tiles > 48) return compact(self, rhs, output, 1);
            uint32_t cores = static_cast<uint32_t>(tiles);
            enqueue("dense_bf16_add", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(dense_bf16_add)(cores, stream, self.data_ptr(), rhs.data_ptr(),
                                                           output.data_ptr(), static_cast<uint32_t>(count));
            });
            return output;
        }
        constexpr uint32_t stripe = 4096;
        constexpr int64_t shortTile = 512;
        const bool shortRun = count <= shortTile * KANON_TUNE_MAX_CORES;
        if (!shortRun && count % stripe == 0 && count <= UINT32_MAX &&
            !((uintptr_t(self.data_ptr()) | uintptr_t(rhs.data_ptr()) | uintptr_t(output.data_ptr())) & 31u)) {
            const uint32_t tiles = count / stripe;
            const uint32_t cores = std::min<uint32_t>(tiles * (stripe / shortTile), 48);
            enqueue("add_stripes", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(add_stripes)(cores, stream, self.data_ptr(), rhs.data_ptr(),
                                                        output.data_ptr(), tiles);
            });
            return output;
        }
        uint32_t cores = blocks(count, shortRun ? shortTile : 64, KANON_TUNE_MAX_CORES);
        enqueue("dense_add", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(dense_add)(cores, stream, self.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
        });
        return output;
    }
    auto resultType = promotedType(self, rhs, value);
    bool integral = at::isIntegralType(resultType, true);
    TORCH_CHECK(!integral || alpha.isIntegral(true), "Integral add requires integral alpha");
    TORCH_CHECK(!alpha.isBoolean() || resultType == at::kBool, "Boolean alpha requires boolean output");
    int64_t rank = std::max<int64_t>(self.dim(), scalar ? 0 : rhs.dim());
    Shape sizes(rank), leftStride(rank), rightStride(rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t leftAxis = axis + self.dim() - rank;
        int64_t rightAxis = scalar ? -1 : axis + rhs.dim() - rank;
        int64_t first = leftAxis < 0 ? 1 : self.size(leftAxis);
        int64_t second = rightAxis < 0 ? 1 : rhs.size(rightAxis);
        TORCH_CHECK(first == second || first == 1 || second == 1, "Incompatible add shapes");
        sizes[axis] = first == 1 ? second : first;
        leftStride[axis] = first == 1 ? 0 : self.stride(leftAxis);
        rightStride[axis] = second == 1 ? 0 : rhs.stride(rightAxis);
    }
    bool expanded = !scalar && unit && dtype == at::kBFloat16 && rhs.scalar_type() == dtype &&
                    rank && sizes.back() > 1 && !leftStride.back() && !rightStride.back();
    int64_t expected = 1;
    for (int64_t axis = rank - 2; expanded && axis >= 0; --axis) {
        if (sizes[axis] == 1) continue;
        expanded = leftStride[axis] == expected && rightStride[axis] == expected;
        expected *= sizes[axis];
    }
    if (expanded) return compact(self, rhs, at::empty(sizes, self.options()), sizes.back());
    Shape order;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        auto position = order.end();
        while (position != order.begin()) {
            int64_t prior = *(position - 1);
            int comparison = 0;
            for (const auto *strides : {&leftStride, &rightStride}) {
                int64_t current = (*strides)[axis], previous = (*strides)[prior];
                if (!current || !previous) continue;
                if (current != previous) { comparison = current < previous ? -1 : 1; break; }
                if (sizes[prior] > sizes[axis]) { comparison = -1; break; }
            }
            if (comparison >= 0) break;
            --position;
        }
        order.insert(position, axis);
    }
    Shape outStride(rank);
    int64_t stride = 1;
    for (auto axis : order) {
        outStride[axis] = stride;
        stride *= std::max<int64_t>(1, sizes[axis]);
    }
    auto output = at::empty_strided(sizes, outStride, self.options().dtype(resultType));
    count = output.numel();
    if (!count) return output;
    Shape meta;
    for (auto axis : order) {
        if (sizes[axis] == 1) continue;
        if (!meta.empty()) {
            auto base = meta.size() - 3;
            if (leftStride[axis] == meta[base] * meta[base + 1] &&
                rightStride[axis] == meta[base] * meta[base + 2]) {
                meta[base] *= sizes[axis];
                continue;
            }
        }
        meta.insert(meta.end(), {sizes[axis], leftStride[axis], rightStride[axis]});
    }
    if (meta.empty()) meta = {1, 0, 0};
    int32_t dims = meta.size() / 3;
    int64_t inner = meta[0], leftStep = meta[1], rightStep = meta[2];
    Tensor metadata;
    if (dims > 1) metadata = at::tensor(at::ArrayRef<int64_t>(meta), self.options().dtype(at::kLong));
    int32_t leftType = typeCode(dtype), rightType = scalar ? SCALAR : typeCode(rhs.scalar_type());
    int32_t outType = typeCode(resultType);
    TORCH_CHECK(leftType != F64 && rightType != F64 && outType != F64,
                "Native FP64 arithmetic is unavailable on this Ascend AIV target");
    float factor = integral ? 0.0f : alpha.toFloat();
    float constant = integral ? 0.0f : value.toFloat();
    int64_t intFactor = integral ? alpha.toLong() : 0;
    int64_t intConstant = integral ? value.toLong() : 0;
    uint32_t cores = blocks(count, 64);
    enqueue("strided_add", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(strided_add)(cores, stream, self.data_ptr(),
            scalar ? self.data_ptr() : rhs.data_ptr(), output.data_ptr(),
            dims > 1 ? metadata.data_ptr() : self.data_ptr(), count, dims, inner, leftStep, rightStep,
            leftType, rightType, outType, factor, constant, intFactor, intConstant);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"), py::arg("alpha") = 1);
}
