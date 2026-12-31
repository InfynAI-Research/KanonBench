#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "aclrtlaunch_einsum_nt.h"
#include "aclrtlaunch_einsum_tn.h"
#include "aclrtlaunch_einsum_pack.h"
#include "aclrtlaunch_einsum_nn.h"

using Tensor = at::Tensor;
using Sizes = std::vector<int64_t>;
using Path = std::optional<Sizes>;

Tensor general_einsum(const std::string& equation, const std::vector<Tensor>& operands, const Path& path);

namespace {
bool aligned_input(const Tensor& input) {
    if (reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 != 0 || input.stride(4) != 1) return false;
    for (int axis = 0; axis < 4; ++axis) {
        if (input.size(axis) > 1 && (input.stride(axis) <= 0 || input.stride(axis) % 8 != 0)) return false;
    }
    return true;
}

Tensor try_nt(const std::string& equation, const Tensor& left, const Tensor& right) {
    if (left.dim() != 5 || right.dim() != 5 || left.scalar_type() != at::kFloat ||
        right.scalar_type() != at::kFloat || left.device() != right.device() ||
        equation.size() != 18 || equation[5] != ',' || equation[11] != '-' || equation[12] != '>') return {};
    const char* lhs = equation.data();
    const char* rhs = lhs + 6;
    const char* out = lhs + 13;
    if (lhs[0] != rhs[0] || lhs[1] != rhs[1] || lhs[4] != rhs[4] ||
        out[0] != lhs[0] || out[1] != lhs[1] || out[2] != lhs[2]) return {};
    const int headAxis = rhs[2] == lhs[3] ? 2 : 3;
    const int freeAxis = 5 - headAxis;
    if (rhs[headAxis] != lhs[3]) return {};
    const bool headLast = out[4] == lhs[3];
    if (out[headLast ? 3 : 4] != rhs[freeAxis] || out[headLast ? 4 : 3] != lhs[3]) return {};
    uint64_t seen = 0;
    for (char label : std::array<char, 6>{lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], rhs[freeAxis]}) {
        int index = label >= 'a' && label <= 'z' ? label - 'a' :
                    label >= 'A' && label <= 'Z' ? label - 'A' + 26 : -1;
        if (index < 0 || (seen & (uint64_t{1} << index))) return {};
        seen |= uint64_t{1} << index;
    }
    const int64_t batches = left.size(0), groups = left.size(1), heads = left.size(3);
    const int64_t height = left.size(2), width = right.size(freeAxis), depth = left.size(4);
    if (batches != right.size(0) || groups != right.size(1) || heads != right.size(headAxis) ||
        depth != right.size(4) || !left.numel() || !right.numel() || width > UINT32_MAX ||
        !aligned_input(left) || !aligned_input(right) || left.is_neg() || right.is_neg()) return {};
    const int64_t leftPitch = left.stride(2), rightPitch = right.stride(freeAxis);
    if (leftPitch < depth || rightPitch < depth || leftPitch > UINT32_MAX / sizeof(float) ||
        rightPitch > UINT32_MAX / sizeof(float) || leftPitch % 8 || rightPitch % 8) return {};
    const int64_t leftBatch = left.stride(0), leftGroup = left.stride(1), leftHead = left.stride(3);
    const int64_t rightBatch = right.stride(0), rightGroup = right.stride(1), rightHead = right.stride(headAxis);
    auto output = at::empty({batches, groups, heads, height, width}, left.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "einsum stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2("einsum_nt", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(einsum_nt)(28, stream, left.data_ptr(), right.data_ptr(), output.data_ptr(),
            batches, groups, heads, height, width, depth, leftBatch, leftGroup, leftHead, leftPitch,
            rightBatch, rightGroup, rightHead, rightPitch);
    });
    if (headLast) return output.permute({0, 1, 3, 4, 2});
    return output.permute({0, 1, 3, 2, 4});
}

Tensor try_packed_nn(const std::string& equation, const Tensor& left, const Tensor& right) {
    if (left.dim() != 5 || right.dim() != 5 || left.scalar_type() != at::kFloat ||
        right.scalar_type() != at::kFloat || left.device() != right.device() ||
        equation.size() != 18 || equation[5] != ',' || equation[11] != '-' || equation[12] != '>') return {};
    const char* lhs = equation.data();
    const char* rhs = lhs + 6;
    const char* out = lhs + 13;
    if (rhs[0] != lhs[0] || rhs[1] != lhs[1] || rhs[2] != lhs[3] || rhs[3] != lhs[4] ||
        out[0] != lhs[0] || out[1] != lhs[1] || out[2] != lhs[2] ||
        out[3] != lhs[4] || out[4] != rhs[4]) return {};
    uint64_t seen = 0;
    for (char label : std::array<char, 6>{lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], rhs[4]}) {
        int index = label >= 'a' && label <= 'z' ? label - 'a' :
                    label >= 'A' && label <= 'Z' ? label - 'A' + 26 : -1;
        if (index < 0 || (seen & (uint64_t{1} << index))) return {};
        seen |= uint64_t{1} << index;
    }
    const int64_t batches = left.size(0), groups = left.size(1), height = left.size(2);
    const int64_t depth = left.size(3), heads = left.size(4), width = right.size(4);
    if (batches != right.size(0) || groups != right.size(1) || depth != right.size(2) ||
        heads != right.size(3) || !left.numel() || !right.numel() || height % 128 || depth % 64 ||
        width % 64 || heads % 16 || left.is_neg() || right.is_neg() ||
        !aligned_input(left) || !aligned_input(right) || left.stride(3) != heads) return {};
    const int64_t leftBatch = left.stride(0), leftGroup = left.stride(1), leftPitch = left.stride(2);
    const int64_t rightBatch = right.stride(0), rightGroup = right.stride(1);
    const int64_t rightHead = right.stride(3), rightPitch = right.stride(2);
    constexpr int64_t maxPitch = UINT32_MAX / sizeof(float);
    if (leftPitch < depth * heads || rightHead < width || rightPitch < width ||
        rightPitch > maxPitch || depth > maxPitch || heads > maxPitch ||
        height > maxPitch / depth) return {};
    auto packed = at::empty({batches, groups, heads, height, depth}, left.options());
    auto output = at::empty({batches, groups, heads, height, width}, left.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "einsum stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2("einsum_packed_nn", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        if (auto error = ACLRT_LAUNCH_KERNEL(einsum_pack)(56, stream, left.data_ptr(), packed.data_ptr(),
                batches, groups, heads, height, depth, leftBatch, leftGroup, leftPitch)) return error;
        return ACLRT_LAUNCH_KERNEL(einsum_nn)(28, stream, packed.data_ptr(), right.data_ptr(), output.data_ptr(),
            batches, groups, heads, height, width, depth, rightBatch, rightGroup, rightHead, rightPitch);
    });
    return output.permute({0, 1, 3, 2, 4});
}

Tensor try_tn(const std::string& equation, const Tensor& left, const Tensor& right) {
    if (left.dim() != 5 || right.dim() != 5 || left.scalar_type() != at::kFloat ||
        right.scalar_type() != at::kFloat || left.device() != right.device() ||
        equation.size() != 18 || equation[5] != ',' || equation[11] != '-' || equation[12] != '>') return {};
    const char* lhs = equation.data();
    const char* rhs = lhs + 6;
    const char* out = lhs + 13;
    for (int axis = 0; axis < 4; ++axis) {
        if (lhs[axis] != rhs[axis] || left.size(axis) != right.size(axis)) return {};
    }
    if (out[0] != lhs[0] || out[1] != lhs[1] || out[2] != lhs[3] ||
        out[3] != rhs[4] || out[4] != lhs[4]) return {};
    uint64_t seen = 0;
    for (char label : std::array<char, 6>{lhs[0], lhs[1], lhs[2], lhs[3], lhs[4], rhs[4]}) {
        int index = label >= 'a' && label <= 'z' ? label - 'a' :
                    label >= 'A' && label <= 'Z' ? label - 'A' + 26 : -1;
        if (index < 0 || (seen & (uint64_t{1} << index))) return {};
        seen |= uint64_t{1} << index;
    }
    const int64_t batches = left.size(0), groups = left.size(1), heads = left.size(3);
    const int64_t height = right.size(4), width = left.size(4), depth = left.size(2);
    if (!left.numel() || !right.numel() || height % 64 || width % 128 || depth % 64 ||
        width > UINT32_MAX || left.is_neg() || right.is_neg() ||
        !aligned_input(left) || !aligned_input(right)) return {};
    const int64_t leftPitch = left.stride(2), rightPitch = right.stride(2);
    if (leftPitch < width || rightPitch < height || leftPitch > UINT32_MAX / sizeof(float) ||
        rightPitch > UINT32_MAX / sizeof(float)) return {};
    const int64_t leftBatch = left.stride(0), leftGroup = left.stride(1), leftHead = left.stride(3);
    const int64_t rightBatch = right.stride(0), rightGroup = right.stride(1), rightHead = right.stride(3);
    auto output = at::empty({batches, groups, heads, height, width}, left.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "einsum stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2("einsum_tn", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(einsum_tn)(28, stream, right.data_ptr(), left.data_ptr(), output.data_ptr(),
            batches, groups, heads, height, width, depth, rightBatch, rightGroup, rightHead, rightPitch,
            leftBatch, leftGroup, leftHead, leftPitch);
    });
    return output;
}
}

Tensor run(const std::string& equation, const std::vector<Tensor>& operands, const Path& path) {
    TORCH_CHECK(!operands.empty(), "einsum requires at least one operand");
    c10::DeviceGuard guard(operands.front().device());
    if (operands.size() == 2 && (!path || (path->size() == 2 && (*path)[0] == 0 && (*path)[1] == 1))) {
        auto result = try_nt(equation, operands[0], operands[1]);
        if (result.defined()) return result;
        result = try_tn(equation, operands[0], operands[1]);
        if (result.defined()) return result;
        result = try_packed_nn(equation, operands[0], operands[1]);
        if (result.defined()) return result;
    }
    return general_einsum(equation, operands, path);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("equation"), pybind11::arg("operands"),
               pybind11::arg("path") = pybind11::none());
}
