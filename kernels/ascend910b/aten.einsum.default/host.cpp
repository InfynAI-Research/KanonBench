#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_einsum_nt.h"
#include "aclrtlaunch_einsum_nn_pack.h"
#include "aclrtlaunch_einsum_nn.h"
#include "aclrtlaunch_einsum_tn.h"
#include "tiles.h"
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

using Tensor = at::Tensor;
using Path = std::optional<std::vector<int64_t>>;

Tensor generic_einsum(const std::string &equation, const std::vector<Tensor> &inputs,
                      const Path &path, aclrtStream stream);

static bool aligned_matrix(const Tensor &input, int rowAxis) {
    if (input.dim() != 5 || input.scalar_type() != at::kFloat || input.numel() == 0 ||
        input.stride(4) != 1 || input.stride(rowAxis) < input.size(4) ||
        input.stride(rowAxis) > UINT16_MAX || (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31))
        return false;
    for (int axis = 0; axis < 4; ++axis) {
        if (input.size(axis) > 1 && (input.stride(axis) & 7)) return false;
    }
    return true;
}

static Tensor try_nt(const Tensor &left, const Tensor &right, bool projection, aclrtStream stream) {
    const int rightHeadAxis = projection ? 2 : 3;
    const int rightRowAxis = projection ? 3 : 2;
    if (!aligned_matrix(left, 2) || !aligned_matrix(right, rightRowAxis) ||
        left.size(0) != right.size(0) || left.size(1) != right.size(1) ||
        left.size(3) != right.size(rightHeadAxis) || left.size(4) != right.size(4)) return {};
    const int64_t batches = left.size(0), channels = left.size(1), heads = left.size(3);
    const int64_t rows = left.size(2), cols = right.size(rightRowAxis), depth = left.size(4);
    if (cols > UINT32_MAX || (cols & 7)) return {};
    auto output = at::empty({batches, channels, heads, rows, cols}, left.options());
    const int64_t rowTiles = (rows + KANON_TUNE_TILE_M - 1) / KANON_TUNE_TILE_M;
    const int64_t tileN = cols % 128 == 0 ? 128 : KANON_TUNE_TILE_N;
    const int64_t colTiles = (cols + tileN - 1) / tileN;
    const uint32_t blocks = std::min<int64_t>(20, batches * channels * heads * rowTiles * colTiles);
    const int64_t leftBatch = left.stride(0), leftChannel = left.stride(1);
    const int64_t leftHead = left.stride(3), leftPitch = left.stride(2);
    const int64_t rightBatch = right.stride(0), rightChannel = right.stride(1);
    const int64_t rightHead = right.stride(rightHeadAxis), rightPitch = right.stride(rightRowAxis);
    at_npu::native::OpCommand::RunOpApiV2("einsum_nt", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(einsum_nt)(blocks, stream, left.data_ptr(), right.data_ptr(),
            output.data_ptr(), batches, channels, heads, rows, cols, depth, leftBatch, leftChannel,
            leftHead, leftPitch, rightBatch, rightChannel, rightHead, rightPitch);
    });
    return projection ? output.permute({0, 1, 3, 2, 4}) : output.permute({0, 1, 3, 4, 2});
}

static Tensor try_nn(const Tensor &left, const Tensor &right, aclrtStream stream) {
    if (!aligned_matrix(left, 3) || !aligned_matrix(right, 2) ||
        left.size(0) != right.size(0) || left.size(1) != right.size(1) ||
        left.size(3) != right.size(2) || left.size(4) != right.size(3)) return {};
    const int64_t batches = left.size(0), channels = left.size(1), heads = left.size(4);
    const int64_t rows = left.size(2), depth = left.size(3), cols = right.size(4);
    if ((heads & 7) || (depth & 7) || (cols & 7) || depth > UINT16_MAX ||
        left.stride(2) <= 0 || right.stride(3) <= 0 || rows > (int64_t(UINT16_MAX) * 8) / depth)
        return {};
    const int64_t leftBatch = left.stride(0), leftChannel = left.stride(1);
    const int64_t leftRow = left.stride(2), leftPitch = left.stride(3);
    const int64_t rightBatch = right.stride(0), rightChannel = right.stride(1);
    const int64_t rightHead = right.stride(3), rightPitch = right.stride(2);
    auto packed = at::empty({batches, channels, heads, rows, depth}, left.options());
    auto output = at::empty({batches, channels, heads, rows, cols}, left.options());
    const int64_t packTiles = batches * channels * rows * ((heads + 63) / 64) * ((depth + 127) / 128);
    const uint32_t packBlocks = std::min<int64_t>(40, packTiles);
    const int64_t rowTiles = (rows + KANON_TUNE_TILE_M - 1) / KANON_TUNE_TILE_M;
    const int64_t colTiles = (cols + KANON_TUNE_TILE_N - 1) / KANON_TUNE_TILE_N;
    const uint32_t cubeBlocks = std::min<int64_t>(20, batches * channels * heads * rowTiles * colTiles);
    at_npu::native::OpCommand::RunOpApiV2("einsum_nn", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        if (auto error = ACLRT_LAUNCH_KERNEL(einsum_nn_pack)(packBlocks, stream, left.data_ptr(),
                packed.data_ptr(), batches, channels, heads, rows, depth, leftBatch, leftChannel,
                leftRow, leftPitch)) return error;
        return ACLRT_LAUNCH_KERNEL(einsum_nn)(cubeBlocks, stream, packed.data_ptr(), right.data_ptr(),
            output.data_ptr(), batches, channels, heads, rows, cols, depth, rightBatch, rightChannel,
            rightHead, rightPitch);
    });
    return output.permute({0, 1, 3, 2, 4});
}

static Tensor try_tn(const Tensor &left, const Tensor &right, aclrtStream stream) {
    if (!aligned_matrix(left, 2) || !aligned_matrix(right, 2) ||
        left.size(0) != right.size(0) || left.size(1) != right.size(1) ||
        left.size(2) != right.size(2) || left.size(3) != right.size(3) ||
        left.stride(3) <= 0 || right.stride(3) <= 0 ||
        (left.size(4) & 7) || (right.size(4) & 7)) return {};
    const int64_t batches = left.size(0), channels = left.size(1), heads = left.size(3);
    const int64_t rows = right.size(4), cols = left.size(4), depth = left.size(2);
    const int64_t leftBatch = left.stride(0), leftChannel = left.stride(1);
    const int64_t leftHead = left.stride(3), leftPitch = left.stride(2);
    const int64_t rightBatch = right.stride(0), rightChannel = right.stride(1);
    const int64_t rightHead = right.stride(3), rightPitch = right.stride(2);
    auto output = at::empty({batches, channels, heads, rows, cols}, left.options());
    const int64_t rowTiles = (rows + 63) / 64;
    const int64_t colTiles = (cols + 127) / 128;
    const uint32_t blocks = std::min<int64_t>(20, batches * channels * heads * rowTiles * colTiles);
    at_npu::native::OpCommand::RunOpApiV2("einsum_tn", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(einsum_tn)(blocks, stream, left.data_ptr(), right.data_ptr(),
            output.data_ptr(), batches, channels, heads, rows, cols, depth, leftBatch, leftChannel,
            leftHead, leftPitch, rightBatch, rightChannel, rightHead, rightPitch);
    });
    return output;
}

static Tensor run(const std::string &equation, const std::vector<Tensor> &operands, const Path &path) {
    TORCH_CHECK(!operands.empty(), "einsum requires at least one operand");
    c10::DeviceGuard guard(operands.front().device());
    for (const auto &operand : operands) {
        TORCH_CHECK(operand.device() == operands.front().device(), "einsum operands must share a device");
    }
    if (path) {
        TORCH_CHECK(path->size() == 2 * (operands.size() - 1), "invalid einsum path length");
        for (size_t stage = 0; stage < operands.size() - 1; ++stage) {
            const int64_t remaining = operands.size() - stage;
            const auto first = (*path)[2 * stage], second = (*path)[2 * stage + 1];
            TORCH_CHECK(first >= 0 && second >= 0 && first < remaining && second < remaining &&
                        first != second, "invalid einsum contraction indices");
        }
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "stream setup failed");
    }
    if (operands.size() == 2) {
        const bool projection = equation == "bclhn,bchpn->bclhp";
        if (projection || equation == "bclhn,bcshn->bclsh") {
            auto result = try_nt(operands[0], operands[1], projection, stream);
            if (result.defined()) return result;
        }
        if (equation == "bclsh,bcshp->bclhp") {
            auto result = try_nn(operands[0], operands[1], stream);
            if (result.defined()) return result;
        }
        if (equation == "bclhn,bclhp->bchpn") {
            auto result = try_tn(operands[0], operands[1], stream);
            if (result.defined()) return result;
        }
    }
    return generic_einsum(equation, operands, path, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("equation"), pybind11::arg("operands"),
               pybind11::arg("path") = pybind11::none());
}
