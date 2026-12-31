#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_matmul_cube.h"
#include "aclrtlaunch_matmul_fallback.h"
#include "tiles.h"

namespace {
using Tensor = at::Tensor;

bool affine_batches(const Tensor& input, int64_t& pitch) {
    int64_t count = 1;
    pitch = 0;
    for (int64_t axis = input.dim() - 3; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        if (count == 1) pitch = input.stride(axis);
        if (pitch <= 0 || input.stride(axis) != pitch * count) return false;
        count *= input.size(axis);
    }
    return true;
}

template <typename Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

Tensor try_cube(const Tensor& left, const Tensor& right, int64_t rows, int64_t cols, int64_t depth) {
    if (left.scalar_type() != at::kFloat || left.dim() < 2 || left.dim() != right.dim() ||
        left.is_neg() || right.is_neg() || !rows || !cols || !depth ||
        ((rows | cols | depth) & 7) || cols > UINT32_MAX ||
        ((reinterpret_cast<uintptr_t>(left.data_ptr()) | reinterpret_cast<uintptr_t>(right.data_ptr())) & 31))
        return {};
    const bool transA = left.stride(-1) != 1;
    const bool transB = right.stride(-1) != 1;
    if ((transA && left.stride(-2) != 1) || (transB && right.stride(-2) != 1) ||
        (transA && transB)) return {};
    const int64_t lda = left.stride(transA ? -1 : -2);
    const int64_t ldb = right.stride(transB ? -1 : -2);
    if (lda < (transA ? rows : depth) || ldb < (transB ? depth : cols) || ((lda | ldb) & 7))
        return {};
    int64_t batches = 1;
    for (int64_t axis = 0; axis < left.dim() - 2; ++axis) {
        if (left.size(axis) != right.size(axis) || !left.size(axis)) return {};
        batches *= left.size(axis);
    }
    int64_t batchA, batchB;
    if (!affine_batches(left, batchA) || !affine_batches(right, batchB) || ((batchA | batchB) & 7))
        return {};
    const bool small = !transB && batches > 1 && rows <= 128 && cols <= 128 && depth <= 128 &&
                       !((rows | cols | depth) & 15);
    const uint32_t mode = small ? static_cast<uint32_t>(transA) : (transB ? 2 : (transA ? 3 : 4));
    const int64_t tileM = small ? KANON_TUNE_TILE_M : 64;
    const int64_t tileN = small ? KANON_TUNE_TILE_N : (transB ? 64 : 128);
    const int64_t tiles = batches * ((rows + tileM - 1) / tileM) * ((cols + tileN - 1) / tileN);
    const uint32_t blocks = std::min<int64_t>(28, tiles);
    auto shape = left.sizes().vec();
    shape.back() = cols;
    auto output = at::empty(shape, left.options());
    enqueue("matmul_cube", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(matmul_cube)(blocks, stream, left.data_ptr(), right.data_ptr(),
            output.data_ptr(), rows, cols, depth, batches, batchA, batchB, lda, ldb, mode);
    });
    return output;
}

Tensor run(Tensor left, Tensor right) {
    TORCH_CHECK(left.dim() && right.dim(), "matmul requires operands of rank at least one");
    TORCH_CHECK(left.device() == right.device() && left.scalar_type() == right.scalar_type(),
                "matmul operands must have the same device and dtype");
    c10::DeviceGuard guard(left.device());
    const bool vectorA = left.dim() == 1;
    const bool vectorB = right.dim() == 1;
    const int64_t rows = vectorA ? 1 : left.size(-2);
    const int64_t cols = vectorB ? 1 : right.size(-1);
    const int64_t depth = left.size(-1);
    TORCH_CHECK(depth == right.size(vectorB ? 0 : -2), "matmul contraction dimensions differ");
    auto output = try_cube(left, right, rows, cols, depth);
    if (output.defined()) return output;

    const int64_t rank = std::max<int64_t>(0, std::max(left.dim(), right.dim()) - 2);
    std::vector<int64_t> shape;
    std::vector<int64_t> meta;
    shape.reserve(rank + 2);
    meta.reserve(3 * rank);
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t axisA = axis + left.dim() - 2 - rank;
        const int64_t axisB = axis + right.dim() - 2 - rank;
        const int64_t sizeA = axisA < 0 ? 1 : left.size(axisA);
        const int64_t sizeB = axisB < 0 ? 1 : right.size(axisB);
        TORCH_CHECK(sizeA == sizeB || sizeA == 1 || sizeB == 1, "incompatible matmul batch dimensions");
        shape.push_back(sizeA == 1 ? sizeB : sizeA);
        meta.push_back(shape.back());
        meta.push_back(sizeA == 1 ? 0 : left.stride(axisA));
        meta.push_back(sizeB == 1 ? 0 : right.stride(axisB));
    }
    if (!vectorA) shape.push_back(rows);
    if (!vectorB) shape.push_back(cols);
    output = at::empty(shape, left.options());
    if (!output.numel()) return output;
    const uint32_t dtype = static_cast<uint32_t>(left.scalar_type());
    TORCH_CHECK(!depth || dtype <= 6 || dtype == 8 || dtype == 9 || dtype == 15,
                "Ascend 950 native matmul does not support arithmetic for ", left.scalar_type());
    Tensor metadata;
    if (rank && depth) metadata = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    const int64_t strideAM = vectorA ? 0 : left.stride(-2);
    const int64_t strideAK = left.stride(-1);
    const int64_t strideBK = right.stride(vectorB ? 0 : -2);
    const int64_t strideBN = vectorB ? 0 : right.stride(-1);
    const int64_t batches = output.numel() / rows / cols;
    const uint32_t flags = left.is_neg() | (right.is_neg() << 1) | (left.is_conj() << 2) | (right.is_conj() << 3);
    const uint32_t elementBytes = output.element_size();
    const bool tiled = depth && left.scalar_type() == at::kFloat && !flags;
    const int64_t work = tiled ? batches * ((rows + 31) / 32) * ((cols + 127) / 128) : output.numel();
    const uint32_t blocks = std::min<int64_t>(56, work);
    enqueue("matmul_fallback", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(matmul_fallback)(blocks, stream, left.data_ptr(), right.data_ptr(),
            output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr, rows, cols, depth,
            batches, rank, strideAM, strideAK, strideBK, strideBN, dtype, flags, elementBytes);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("run", &run); }
