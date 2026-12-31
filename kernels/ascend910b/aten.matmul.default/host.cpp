#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "matmul_config.h"
#include "aclrtlaunch_matmul_empty_sum.h"
#include "aclrtlaunch_matmul_a.h"
#include "aclrtlaunch_matmul_at.h"
#include "aclrtlaunch_matmul_a_single_k1.h"
#include "aclrtlaunch_matmul_at_single_k1.h"
#include "aclrtlaunch_matmul_bt.h"
#include "aclrtlaunch_matmul_general.h"

namespace {
uint32_t typeCode(at::ScalarType dtype) {
    switch (dtype) {
        case at::kFloat: return MM_FLOAT;
        case at::kHalf: return MM_HALF;
        case at::kBFloat16: return MM_BFLOAT;
        case at::kDouble: return MM_DOUBLE;
        case at::kComplexFloat: return MM_COMPLEX;
        case at::kComplexDouble: return MM_COMPLEX_DOUBLE;
        case at::kComplexHalf: return MM_COMPLEX_HALF;
        case at::kByte: return MM_BYTE;
        case at::kChar: return MM_CHAR;
        case at::kShort: return MM_SHORT;
        case at::kInt: return MM_INT;
        case at::kLong: return MM_LONG;
        default: TORCH_CHECK(false, "Unsupported matmul dtype ", dtype);
    }
}

bool affinePitch(const MatmulLayout& layout, const int64_t* steps, int64_t span, int64_t& pitch) {
    int64_t count = 1;
    for (int axis = static_cast<int>(layout.rank) - 1; axis >= 0; --axis) {
        if (layout.sizes[axis] == 1) continue;
        if (count == 1) pitch = steps[axis];
        if (pitch < span || pitch % 8 || static_cast<__int128>(pitch) * count != steps[axis]) return false;
        count *= layout.sizes[axis];
    }
    return count > 1;
}

at::Tensor run(at::Tensor left, at::Tensor right) {
    TORCH_CHECK(left.dim() > 0 && right.dim() > 0, "Both matmul operands must have rank at least one");
    TORCH_CHECK(left.device() == right.device() && left.device().type() == c10::DeviceType::PrivateUse1, "Expected inputs on the same NPU");
    TORCH_CHECK(left.scalar_type() == right.scalar_type(), "Expected matching dtypes");
    c10::DeviceGuard guard(left.device());
    MatmulLayout layout{};
    layout.dtype = typeCode(left.scalar_type());
    layout.flags = left.is_conj() | (right.is_conj() << 1) | (left.is_neg() << 2) | (right.is_neg() << 3);
    const bool leftVector = left.dim() == 1;
    const bool rightVector = right.dim() == 1;
    layout.rows = leftVector ? 1 : left.size(-2);
    layout.cols = rightVector ? 1 : right.size(-1);
    layout.depth = left.size(-1);
    TORCH_CHECK(layout.depth == right.size(rightVector ? -1 : -2), "Incompatible contraction dimensions");
    layout.leftRow = leftVector ? 0 : left.stride(-2);
    layout.leftDepth = left.stride(-1);
    layout.rightDepth = right.stride(rightVector ? -1 : -2);
    layout.rightCol = rightVector ? 0 : right.stride(-1);
    const int64_t leftRank = std::max<int64_t>(0, left.dim() - 2);
    const int64_t rightRank = std::max<int64_t>(0, right.dim() - 2);
    const int64_t rank = std::max(leftRank, rightRank);
    TORCH_CHECK(rank <= 64, "Too many batch dimensions");
    layout.rank = rank;
    bool matching = leftRank == rightRank;
    std::vector<int64_t> shape;
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t leftAxis = axis + leftRank - rank;
        const int64_t rightAxis = axis + rightRank - rank;
        const int64_t lhs = leftAxis < 0 ? 1 : left.size(leftAxis);
        const int64_t rhs = rightAxis < 0 ? 1 : right.size(rightAxis);
        TORCH_CHECK(lhs == rhs || lhs == 1 || rhs == 1, "Incompatible batch dimensions");
        matching &= lhs == rhs;
        layout.sizes[axis] = lhs == 1 ? rhs : lhs;
        layout.leftSteps[axis] = lhs == 1 ? 0 : left.stride(leftAxis);
        layout.rightSteps[axis] = rhs == 1 ? 0 : right.stride(rightAxis);
        shape.push_back(layout.sizes[axis]);
    }
    if (!leftVector) shape.push_back(layout.rows);
    if (!rightVector) shape.push_back(layout.cols);
    auto output = at::empty(shape, left.options());
    if (!output.numel()) return output;
    if (!layout.depth) {
        TORCH_CHECK(left.layout() == at::kStrided && right.layout() == at::kStrided &&
                    output.layout() == at::kStrided && output.is_contiguous(),
                    "Empty contraction requires ordinary strided tensors");
        const uint64_t elements = static_cast<uint64_t>(output.numel());
        const uint64_t itemBytes = static_cast<uint64_t>(output.element_size());
        TORCH_CHECK(itemBytes && elements <= UINT64_MAX / itemBytes, "Product output size overflow");
        const uint64_t bytes = elements * itemBytes;
        const uint32_t blocks = std::min<uint64_t>(48, (bytes - 1) / (16 * 1024) + 1);
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream)) {
            TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "NPU stream setup failed");
        }
        at_npu::native::OpCommand::RunOpApiV2("matmul_empty_sum", [output, stream, blocks, bytes]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(matmul_empty_sum)(blocks, stream, output.data_ptr(), bytes);
        });
        return output;
    }
    layout.batches = output.numel() / layout.rows / layout.cols;
    const int64_t rows = layout.rows, cols = layout.cols, depth = layout.depth;
    const bool normalA = layout.leftDepth == 1 && layout.leftRow == depth;
    const bool transA = layout.leftRow == 1 && layout.leftDepth == rows;
    const bool normalB = layout.rightCol == 1 && layout.rightDepth == cols;
    const bool transB = layout.rightDepth == 1 && layout.rightCol == depth;
    int64_t leftPitch = 0, rightPitch = 0;
    const uintptr_t bases = reinterpret_cast<uintptr_t>(left.data_ptr()) |
        reinterpret_cast<uintptr_t>(right.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr());
    const bool cube = layout.dtype == MM_FLOAT && !layout.flags && matching && layout.batches > 1 &&
        !(bases % 32) && !((rows | cols | depth) % 16) && std::max({rows, cols, depth}) <= 65535 &&
        ((normalB && (normalA || transA)) || (normalA && transB)) &&
        affinePitch(layout, layout.leftSteps, rows * depth, leftPitch) &&
        affinePitch(layout, layout.rightSteps, depth * cols, rightPitch);
    const int64_t tileRows = transB ? 64 : TILE_M;
    const int64_t tileCols = transB ? 64 : TILE_N;
    const int64_t tiles = cube ? layout.batches * ((rows + tileRows - 1) / tileRows) *
        ((cols + tileCols - 1) / tileCols) : output.numel();
    const uint32_t blocks = std::min<int64_t>(cube ? 24 : 48, tiles);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "Failed to activate NPU stream");
    }
    at_npu::native::OpCommand::RunOpApiV2("NativeStridedMatmul", [=]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        auto lhs = left.data_ptr();
        auto rhs = right.data_ptr();
        auto dst = output.data_ptr();
        if (!cube) return ACLRT_LAUNCH_KERNEL(matmul_general)(blocks, stream, lhs, rhs, dst, &layout);
        if (transB) return ACLRT_LAUNCH_KERNEL(matmul_bt)(blocks, stream, lhs, rhs, dst, rows, cols, depth, leftPitch, rightPitch, tiles);
        if (normalB && rows <= TILE_M && cols <= TILE_N && depth <= TILE_K) {
            if (transA) return ACLRT_LAUNCH_KERNEL(matmul_at_single_k1)(
                blocks, stream, lhs, rhs, dst, rows, cols, depth, leftPitch, rightPitch, layout.batches);
            return ACLRT_LAUNCH_KERNEL(matmul_a_single_k1)(
                blocks, stream, lhs, rhs, dst, rows, cols, depth, leftPitch, rightPitch, layout.batches);
        }
        if (transA) return ACLRT_LAUNCH_KERNEL(matmul_at)(blocks, stream, lhs, rhs, dst, rows, cols, depth, leftPitch, rightPitch, tiles);
        return ACLRT_LAUNCH_KERNEL(matmul_a)(blocks, stream, lhs, rhs, dst, rows, cols, depth, leftPitch, rightPitch, tiles);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("other"));
}
