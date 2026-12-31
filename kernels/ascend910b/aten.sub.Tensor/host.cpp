#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DefaultDtype.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_fp_rows.h"
#include "aclrtlaunch_fp_expand.h"
#include "aclrtlaunch_bf_rows.h"
#include "aclrtlaunch_strided_sub.h"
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
        default: TORCH_CHECK(false, "Unsupported sub dtype ", dtype);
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

static uint32_t blocks(int64_t count, int64_t grain, int64_t cap = 40) {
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
    TORCH_CHECK(dtype != at::kBool && !value.isBoolean() && !alpha.isBoolean() &&
                (scalar || rhs.scalar_type() != at::kBool), "sub does not support boolean inputs");
    TORCH_CHECK(!self.is_neg() && (scalar || !rhs.is_neg()), "negative views require materialization");
    int64_t count = self.numel();
    // Contiguous inner dimensions, optionally separated by one affine stride.
    if (!scalar && unit && dtype == rhs.scalar_type() &&
        (dtype == at::kFloat || dtype == at::kBFloat16) && rhs.is_contiguous() &&
        self.sizes().equals(rhs.sizes()) && count > 0) {
        int64_t inner = 1, pitch = 0, rows = 1;
        bool split = false, affine = true;
        for (int axis = self.dim() - 1; axis >= 0; --axis) {
            const auto extent = self.size(axis);
            if (extent == 1) continue;
            if (!split && self.stride(axis) == inner) {
                inner *= extent;
                continue;
            }
            if (!split) { pitch = self.stride(axis); split = true; }
            if (self.stride(axis) != pitch * rows) { affine = false; break; }
            rows *= extent;
        }
        if (affine && inner > 1) {
            auto out = at::empty(rhs.sizes(), rhs.options());
            const bool bf = dtype == at::kBFloat16;
            const uint32_t limit = bf ? 2048 : 8192;
            const uint32_t tile = split ? limit : 2048;
            const int64_t groups = 1 + (inner - 1) / tile;
            const uint32_t grid = blocks(groups * rows, 1);
            enqueue("sub_rows", [=](aclrtStream stream) {
                const auto fn = bf ? ACLRT_LAUNCH_KERNEL(bf_rows) : ACLRT_LAUNCH_KERNEL(fp_rows);
                return fn(grid, stream, self.data_ptr(), rhs.data_ptr(), out.data_ptr(),
                          inner, pitch, rows * groups, groups, tile);
            });
            return out;
        }
    }
    auto resultType = promotedType(self, rhs, value);
    bool integral = at::isIntegralType(resultType, true);
    TORCH_CHECK(!integral || alpha.isIntegral(true), "Integral sub requires integral alpha");
    TORCH_CHECK(!alpha.isBoolean() || resultType == at::kBool, "Boolean alpha requires boolean output");
    int64_t rank = std::max<int64_t>(self.dim(), scalar ? 0 : rhs.dim());
    Shape sizes(rank), leftStride(rank), rightStride(rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t leftAxis = axis + self.dim() - rank;
        int64_t rightAxis = scalar ? -1 : axis + rhs.dim() - rank;
        int64_t first = leftAxis < 0 ? 1 : self.size(leftAxis);
        int64_t second = rightAxis < 0 ? 1 : rhs.size(rightAxis);
        TORCH_CHECK(first == second || first == 1 || second == 1, "Incompatible sub shapes");
        sizes[axis] = first == 1 ? second : first;
        leftStride[axis] = first == 1 ? 0 : self.stride(leftAxis);
        rightStride[axis] = second == 1 ? 0 : rhs.stride(rightAxis);
    }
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
    if (!scalar && unit && resultType == at::kFloat && dtype == at::kFloat &&
        rhs.scalar_type()==at::kFloat && leftStep==0 && rightStep==1 &&
        dims<=2 && (dims==1 || meta[5]==inner)) {
        const int64_t pitch = dims==1 ? 0 : meta[4];
        const int64_t groups = (inner-1)/4096 + 1;
        const int64_t tasks = groups * (count/inner);
        const uint32_t grid = blocks(tasks,1);
        enqueue("sub_broadcast", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(fp_expand)(grid, stream, self.data_ptr(), rhs.data_ptr(),
                                                output.data_ptr(), inner, pitch, tasks, groups);
        });
        return output;
    }
    int32_t leftType = typeCode(dtype), rightType = scalar ? SCALAR : typeCode(rhs.scalar_type());
    int32_t outType = typeCode(resultType);
    TORCH_CHECK(leftType != F64 && rightType != F64 && outType != F64,
                "Native FP64 arithmetic is unavailable on this Ascend AIV target");
    float factor = integral ? 0.0f : alpha.toFloat();
    float constant = integral ? 0.0f : value.toFloat();
    int64_t intFactor = integral ? alpha.toLong() : 0;
    int64_t intConstant = integral ? value.toLong() : 0;
    // Pass the two innermost folded axes by value. The CPU iterates only
    // outer slabs, using sizes/strides and no tensor data or metadata copies.
    const int64_t slab = inner * (dims > 1 ? meta[3] : 1);
    const int64_t leftRow = dims > 1 ? meta[4] : 0, rightRow = dims > 1 ? meta[5] : 0;
    const uint32_t cores = blocks(slab, 64);
    for (int64_t start=0; start<count; start+=slab) {
        int64_t index=start/slab, left=0, right=0;
        for (int32_t axis=2; axis<dims; ++axis) {
            const int64_t pos=index % meta[3*axis];
            index/=meta[3*axis];
            left+=pos*meta[3*axis+1];
            right+=pos*meta[3*axis+2];
        }
        enqueue("strided_sub", [=](aclrtStream stream) {
            auto x=static_cast<uint8_t*>(self.data_ptr())+left*self.element_size();
            auto y=scalar ? x : static_cast<uint8_t*>(rhs.data_ptr())+right*rhs.element_size();
            auto z=static_cast<uint8_t*>(output.data_ptr())+start*output.element_size();
            return ACLRT_LAUNCH_KERNEL(strided_sub)(cores,stream,x,y,z,leftRow,rightRow,slab,
                inner,leftStep,rightStep,leftType,rightType,outType,factor,constant,intFactor,intConstant);
        });
    }
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"), py::arg("alpha") = 1);
}
