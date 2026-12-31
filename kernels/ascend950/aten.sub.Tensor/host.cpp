#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_sub_fp32.h"
#include "aclrtlaunch_sub_bf16.h"
#include "aclrtlaunch_sub_aligned_fp32.h"
#include "aclrtlaunch_sub_whole_fp32.h"
#include "aclrtlaunch_sub_aligned_bf16.h"
#include "aclrtlaunch_sub_bfloat_window.h"
#include "aclrtlaunch_sub_spans.h"
#include "aclrtlaunch_sub_broadcast.h"
#include "aclrtlaunch_sub_pitched_pair.h"
#include "aclrtlaunch_sub_generic.h"
#include "sub_types.h"

namespace py = pybind11;

static int32_t subType(at::ScalarType type) {
    switch (type) {
        case at::kByte: return U8;
        case at::kChar: return I8;
        case at::kShort: return I16;
        case at::kInt: return I32;
        case at::kLong: return I64;
        case at::kHalf: return F16;
        case at::kBFloat16: return BF16;
        case at::kFloat: return F32;
        case at::kDouble: return F64;
        default: TORCH_CHECK(false, "Unsupported subtraction dtype: ", type);
    }
}

static at::ScalarType promotedType(const at::Tensor& lhs, const at::Tensor& rhs) {
    auto left = lhs.scalar_type();
    auto right = rhs.scalar_type();
    if ((lhs.dim() == 0) != (rhs.dim() == 0)) {
        auto tensorType = lhs.dim() ? left : right;
        auto scalarType = lhs.dim() ? right : left;
        if (c10::isFloatingType(tensorType) || !c10::isFloatingType(scalarType)) {
            return tensorType;
        }
        return scalarType;
    }
    return c10::promoteTypes(left, right);
}

static uint32_t blocksFor(int64_t jobs) {
    return static_cast<uint32_t>(std::min<int64_t>(56, jobs));
}

template <typename Launch>
static void enqueue(const char* name, Launch launch) {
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

static bool rowStride(const at::Tensor& input, int64_t axes, int64_t& stride) {
    int64_t rows = 1;
    stride = 0;
    for (int64_t axis = axes - 1; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        if (rows == 1) stride = input.stride(axis);
        if (input.stride(axis) != stride * rows) return false;
        rows *= input.size(axis);
    }
    return true;
}

static at::Tensor run(at::Tensor lhs, at::Tensor rhs, py::object alpha) {
    TORCH_CHECK(lhs.device() == rhs.device(), "Expected inputs on the same device");
    c10::DeviceGuard guard(lhs.device());
    TORCH_CHECK(!py::isinstance<py::bool_>(alpha), "Boolean alpha is invalid for subtraction");
    double scale = alpha.cast<double>();
    bool equalShape = lhs.sizes().equals(rhs.sizes());
    bool fp32 = lhs.scalar_type() == at::kFloat;
    bool bf16 = lhs.scalar_type() == at::kBFloat16;
    if (scale == 1.0 && (fp32 || bf16) && lhs.scalar_type() == rhs.scalar_type() && rhs.is_contiguous()) {
        int64_t numel = rhs.numel();
        if (equalShape && lhs.is_contiguous()) {
            auto output = at::empty(rhs.sizes(), rhs.options());
            if (!numel) return output;
            if (bf16 && numel <= 65536 / sizeof(uint16_t)) {
                const auto count = static_cast<uint32_t>(numel);
                enqueue("sub_bfloat_window", [=](aclrtStream stream) -> int {
                    return ACLRT_LAUNCH_KERNEL(sub_bfloat_window)(1, stream,
                        lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
                });
                return output;
            }
            if (fp32) {
                const bool aligned = ((reinterpret_cast<uintptr_t>(lhs.data_ptr()) |
                                       reinterpret_cast<uintptr_t>(rhs.data_ptr()) |
                                       reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
                if (aligned && ((numel <= 4096 && numel % 8 == 0) ||
                                (numel <= 8192 && numel % 64 == 0))) {
                    uint32_t count = static_cast<uint32_t>(numel);
                    enqueue("sub_whole_fp32", [=](aclrtStream stream) -> int {
                        constexpr uint32_t elements = 8192 / sizeof(float);
                        const uint32_t blocks = (count % 64) ? 1 : 1 + (count - 1) / elements;
                        return ACLRT_LAUNCH_KERNEL(sub_whole_fp32)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
                    });
                    return output;
                }
                uint32_t candidateBlocks = blocksFor((numel + 2047) / 2048);
                int64_t candidatePerBlock = numel / candidateBlocks;
                if (numel % candidateBlocks == 0 && candidatePerBlock <= 4096 &&
                    candidatePerBlock % 8 == 0 && aligned) {
                    uint32_t count = static_cast<uint32_t>(candidatePerBlock);
                    enqueue("sub_aligned_fp32", [=](aclrtStream stream) -> int {
                        return ACLRT_LAUNCH_KERNEL(sub_aligned_fp32)(candidateBlocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
                    });
                    return output;
                }
            }
            uint32_t blocks = blocksFor((numel + 1023) / 1024);
            int64_t perBlock = numel / blocks;
            if (numel % blocks == 0 && perBlock <= 4096 &&
                perBlock % (32 / rhs.element_size()) == 0 &&
                ((reinterpret_cast<uintptr_t>(lhs.data_ptr()) |
                  reinterpret_cast<uintptr_t>(rhs.data_ptr()) |
                  reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
                uint32_t count = static_cast<uint32_t>(perBlock);
                enqueue(fp32 ? "sub_aligned_fp32" : "sub_aligned_bf16", [=](aclrtStream stream) -> int {
                    if (fp32) return ACLRT_LAUNCH_KERNEL(sub_aligned_fp32)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
                    return ACLRT_LAUNCH_KERNEL(sub_aligned_bf16)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), count);
                });
                return output;
            }
            int64_t lanes = fp32 ? 64 : 128;
            int64_t vectors = (numel + lanes - 1) / lanes;
            int64_t base = (vectors / blocks) * lanes;
            uint32_t extra = vectors % blocks;
            enqueue(fp32 ? "sub_fp32" : "sub_bf16", [=](aclrtStream stream) -> int {
                if (fp32) return ACLRT_LAUNCH_KERNEL(sub_fp32)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), numel, base, extra);
                return ACLRT_LAUNCH_KERNEL(sub_bf16)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), numel, base, extra);
            });
            return output;
        }
        if (fp32 && numel && lhs.dim() == rhs.dim() && lhs.dim() > 0) {
            int64_t axes = lhs.dim();
            uint32_t broadcast = !equalShape && lhs.size(-1) == 1 &&
                lhs.sizes().slice(0, axes - 1).equals(rhs.sizes().slice(0, axes - 1));
            int64_t width = 1;
            if (broadcast) {
                width = rhs.size(-1);
                --axes;
            } else if (equalShape) {
                while (axes && (lhs.size(axes - 1) == 1 || lhs.stride(axes - 1) == width)) {
                    width *= lhs.size(--axes);
                }
            }
            int64_t stride = 0;
            if ((broadcast || (equalShape && width > 1)) && rowStride(lhs, axes, stride)) {
                auto output = at::empty(rhs.sizes(), rhs.options());
                int64_t rows = numel / width;
                const bool aligned = ((reinterpret_cast<uintptr_t>(lhs.data_ptr()) |
                                       reinterpret_cast<uintptr_t>(rhs.data_ptr()) |
                                       reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
                if (broadcast && aligned && width > 0 && width % 64 == 0 && width <= 8192 &&
                    stride > 0 && stride <= UINT32_MAX / sizeof(float)) {
                    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(28, rows));
                    enqueue("sub_broadcast", [=](aclrtStream stream) -> int {
                        return ACLRT_LAUNCH_KERNEL(sub_broadcast)(blocks, stream, lhs.data_ptr(),
                            rhs.data_ptr(), output.data_ptr(), rows, static_cast<uint32_t>(width), stride);
                    });
                    return output;
                }
                if (!broadcast && aligned && rows > 0 && rows <= 56 && !(rows & 1) &&
                    width <= 8192 && width % 8 == 0 && stride > 0 && stride % 8 == 0) {
                    enqueue("sub_pitched_pair", [=](aclrtStream stream) -> int {
                        return ACLRT_LAUNCH_KERNEL(sub_pitched_pair)(static_cast<uint32_t>(rows/2), stream,
                            lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), static_cast<uint32_t>(width), stride);
                    });
                    return output;
                }
                uint32_t blocks = blocksFor(broadcast ? rows : rows * ((width + 4095) / 4096));
                enqueue("sub_spans", [=](aclrtStream stream) -> int {
                    return ACLRT_LAUNCH_KERNEL(sub_spans)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(), rows, width, stride, broadcast);
                });
                return output;
            }
        }
    }
    int32_t leftType = subType(lhs.scalar_type());
    int32_t rightType = subType(rhs.scalar_type());
    auto dtype = promotedType(lhs, rhs);
    int32_t outType = subType(dtype);
    int64_t integerAlpha = 0;
    if (outType <= I64) {
        TORCH_CHECK(py::isinstance<py::int_>(alpha), "Integral subtraction requires integral alpha");
        integerAlpha = alpha.cast<int64_t>();
    }
    int64_t dimensions = std::max(lhs.dim(), rhs.dim());
    std::vector<int64_t> shape(dimensions), meta;
    for (int64_t axis = dimensions - 1; axis >= 0; --axis) {
        int64_t leftAxis = axis + lhs.dim() - dimensions;
        int64_t rightAxis = axis + rhs.dim() - dimensions;
        int64_t leftSize = leftAxis < 0 ? 1 : lhs.size(leftAxis);
        int64_t rightSize = rightAxis < 0 ? 1 : rhs.size(rightAxis);
        TORCH_CHECK(leftSize == rightSize || leftSize == 1 || rightSize == 1, "Incompatible subtraction shapes");
        int64_t extent = leftSize == 1 ? rightSize : leftSize;
        shape[axis] = extent;
        if (extent <= 1) continue;
        int64_t leftStride = leftSize == 1 ? 0 : lhs.stride(leftAxis);
        int64_t rightStride = rightSize == 1 ? 0 : rhs.stride(rightAxis);
        if (!meta.empty()) {
            auto previous = meta.data() + meta.size() - 3;
            if (previous[0] * previous[1] == leftStride && previous[0] * previous[2] == rightStride) {
                previous[0] *= extent;
                continue;
            }
        }
        meta.insert(meta.end(), {extent, leftStride, rightStride});
    }
    auto output = at::empty(shape, lhs.options().dtype(dtype));
    int64_t numel = output.numel();
    if (!numel) return output;
    TORCH_CHECK(leftType != F64 && rightType != F64 && outType != F64,
                "Native FP64 arithmetic is unavailable on this AscendC target");
    int32_t rank = meta.size() / 3;
    auto metadata = rank ? at::tensor(at::ArrayRef<int64_t>(meta), lhs.options().dtype(at::kLong)) : at::Tensor();
    uint32_t blocks = blocksFor((numel + 255) / 256);
    enqueue("sub_generic", [=](aclrtStream stream) -> int {
        return ACLRT_LAUNCH_KERNEL(sub_generic)(blocks, stream, lhs.data_ptr(), rhs.data_ptr(), output.data_ptr(),
            rank ? metadata.data_ptr() : nullptr, numel, rank, leftType, rightType, outType, static_cast<float>(-scale), integerAlpha);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::arg("other"), py::arg("alpha") = 1);
}
