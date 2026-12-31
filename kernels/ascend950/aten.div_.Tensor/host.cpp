#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "div_types.h"
#include "aclrtlaunch_div_tiny.h"
#include "aclrtlaunch_div_scalar_core.h"
#include "aclrtlaunch_div_tiny_blocks.h"
#include "aclrtlaunch_div_rows.h"
#include "aclrtlaunch_div_strided.h"
#include "aclrtlaunch_div_snapshot.h"

namespace {
int32_t divisionType(at::ScalarType type) {
    switch (type) {
        case at::kBool: return DivBool;
        case at::kByte: return DivU8;
        case at::kChar: return DivI8;
        case at::kShort: return DivI16;
        case at::kInt: return DivI32;
        case at::kLong: return DivI64;
        case at::kHalf: return DivF16;
        case at::kBFloat16: return DivBF16;
        case at::kFloat: return DivF32;
        case at::kDouble:
        case at::kComplexDouble:
            TORCH_CHECK(false, "This AscendC target lacks native FP64 arithmetic and conversion support");
        case at::kComplexHalf: return DivC16;
        case at::kComplexFloat: return DivC32;
        case at::kUInt16: return DivU16;
        case at::kUInt32: return DivU32;
        case at::kUInt64: return DivU64;
        default: TORCH_CHECK(false, "Unsupported division dtype ", type);
    }
}

template<class Launch>
void enqueue(const char* name, aclrtStream stream, Launch launch) {
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch();
    });
}

bool disjointDense(const at::Tensor& self, const at::Tensor& other) {
    auto left = reinterpret_cast<uintptr_t>(self.data_ptr());
    auto right = reinterpret_cast<uintptr_t>(other.data_ptr());
    return left <= right ? right - left >= self.nbytes() : left - right >= other.nbytes();
}

void fallback(at::Tensor self, at::Tensor other, aclrtStream stream) {
    TORCH_CHECK(other.dim() <= self.dim(), "Broadcast would change self rank");
    TORCH_CHECK(self.is_floating_point() || self.is_complex(), "True division requires floating or complex self");
    TORCH_CHECK(self.is_complex() || !other.is_complex(), "Cannot store complex division in real self");
    at::assert_no_internal_overlap(self);
    at::assert_no_partial_overlap(self, other);
    DivLayout layout{};
    layout.count = self.numel();
    layout.lhsType = divisionType(self.scalar_type());
    layout.rhsType = divisionType(other.scalar_type());
    layout.rhsBytes = other.element_size();
    layout.flags = self.is_conj() | (other.is_conj() << 1) | (self.is_neg() << 2) | (other.is_neg() << 3);
    layout.computeType = layout.lhsType;
    if (!self.is_complex() && other.is_floating_point()) {
        if (self.dim() == 0 && other.dim() != 0) {
            layout.computeType = layout.rhsType;
        } else if ((self.dim() == 0) == (other.dim() == 0) && layout.lhsType != layout.rhsType) {
            layout.computeType = DivF32;
        }
    }
    std::vector<int64_t> meta;
    bool exact = self.data_ptr() == other.data_ptr() && self.scalar_type() == other.scalar_type();
    for (int64_t axis = self.dim() - 1; axis >= 0; --axis) {
        int64_t rhsAxis = axis + other.dim() - self.dim();
        int64_t size = self.size(axis);
        int64_t rhsSize = rhsAxis < 0 ? 1 : other.size(rhsAxis);
        TORCH_CHECK(rhsSize == 1 || rhsSize == size, "Incompatible broadcast at dimension ", axis);
        if (size == 1) continue;
        int64_t lhsStride = self.stride(axis);
        int64_t rhsStride = rhsSize == 1 ? 0 : other.stride(rhsAxis);
        exact = exact && lhsStride == rhsStride;
        if (!meta.empty()) {
            size_t prev = meta.size() - 3;
            if (lhsStride == meta[prev] * meta[prev + 1] && rhsStride == meta[prev] * meta[prev + 2]) {
                meta[prev] *= size;
                continue;
            }
        }
        meta.insert(meta.end(), {size, lhsStride, rhsStride});
    }
    layout.rank = meta.size() / 3;
    at::Tensor metadata;
    if (layout.rank <= 4) {
        std::copy(meta.begin(), meta.end(), layout.dims);
    } else {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), self.options().dtype(at::kLong));
    }
    uint32_t blocks = std::min<int64_t>(56, 1 + (layout.count - 1) / 256);
    if (!exact && self.is_alias_of(other)) {
        auto snapshot = at::empty({layout.count}, other.options());
        enqueue("div_snapshot", stream, [=]() -> int {
            auto args = layout;
            return ACLRT_LAUNCH_KERNEL(div_snapshot)(blocks, stream, other.data_ptr(), snapshot.data_ptr(),
                metadata.defined() ? metadata.data_ptr() : nullptr, &args);
        });
        other = snapshot;
        layout.flags |= 16;
    }
    enqueue("div_strided", stream, [=]() -> int {
        auto args = layout;
        return ACLRT_LAUNCH_KERNEL(div_strided)(blocks, stream, self.data_ptr(), other.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, &args);
    });
}

at::Tensor run(at::Tensor self, at::Tensor other) {
    int64_t count = self.numel();
    if (!count) return self;
    TORCH_CHECK(self.device() == other.device(), "Expected operands on the same device");
    c10::DeviceGuard guard(self.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (self.scalar_type() == at::kFloat && other.scalar_type() == at::kFloat &&
        self.is_contiguous() && other.is_contiguous() && !self.is_neg() && !other.is_neg()) {
        if (count <= 64 && other.numel() == 1 && other.dim() <= self.dim() &&
            (count == 1 || disjointDense(self, other))) {
            constexpr uintptr_t blockBytes = 32;
            const uintptr_t address = reinterpret_cast<uintptr_t>(self.data_ptr());
            const uintptr_t divisor = reinterpret_cast<uintptr_t>(other.data_ptr());
            const uintptr_t available = blockBytes - (address & (blockBytes - 1));
            if (((address | divisor) & (alignof(float) - 1)) == 0 &&
                static_cast<uintptr_t>(count) <= available / sizeof(float)) {
                enqueue("div_scalar_core", stream, [=]() -> int {
                    return ACLRT_LAUNCH_KERNEL(div_scalar_core)(1, stream, self.data_ptr(),
                        other.data_ptr(), static_cast<uint32_t>(count));
                });
                return self;
            }
            enqueue("div_tiny", stream, [=]() -> int {
                if ((count % 8) == 0 && (reinterpret_cast<uintptr_t>(self.data_ptr()) & 31) == 0)
                    return ACLRT_LAUNCH_KERNEL(div_tiny_blocks)(1, stream, self.data_ptr(), other.data_ptr(), static_cast<uint32_t>(count / 8));
                return ACLRT_LAUNCH_KERNEL(div_tiny)(1, stream, self.data_ptr(), other.data_ptr(),
                    static_cast<uint32_t>(count));
            });
            return self;
        }
        if (self.dim() > 0 && self.dim() == other.dim() && other.size(-1) == 1 &&
            self.sizes().slice(0, self.dim() - 1) == other.sizes().slice(0, other.dim() - 1) &&
            disjointDense(self, other)) {
            int64_t rows = other.numel();
            int64_t width = self.size(-1);
            uint32_t blocks = std::min<int64_t>(56, rows);
            enqueue("div_rows", stream, [=]() -> int {
                return ACLRT_LAUNCH_KERNEL(div_rows)(blocks, stream, self.data_ptr(), other.data_ptr(), rows, width);
            });
            return self;
        }
    }
    fallback(self, other, stream);
    return self;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("other"));
}
