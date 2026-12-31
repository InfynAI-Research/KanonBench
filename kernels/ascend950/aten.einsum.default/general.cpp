#include <torch/extension.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_einsum_strided.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using Tensor = at::Tensor;
using Sizes = std::vector<int64_t>;
using Path = std::optional<Sizes>;

Tensor launch_contraction(const Tensor& left, const Tensor& right, const Sizes& outputSizes,
                          const Sizes& reductionSizes, const Sizes& leftStrides, const Sizes& rightStrides) {
    const bool binary = right.defined();
    const auto type = left.scalar_type();
    TORCH_CHECK(!binary || right.scalar_type() == type, "Expected matching contraction dtypes");
    const bool promote = !binary && at::isIntegralType(type, true);
    auto result = at::empty(outputSizes, left.options().dtype(promote ? at::kLong : type));
    if (!result.numel()) return result;
    int64_t reduction = 1;
    for (auto size : reductionSizes) {
        TORCH_CHECK(!size || reduction <= INT64_MAX / size, "Reduction extent overflow");
        reduction *= size;
    }
    const int64_t rank = outputSizes.size(), axes = leftStrides.size();
    Sizes meta;
    meta.reserve(3 * axes + 1);
    for (int64_t axis = 0; axis < axes; ++axis) {
        meta.push_back(axis < rank ? outputSizes[axis] : reductionSizes[axis - rank]);
        meta.push_back(leftStrides[axis]);
        meta.push_back(rightStrides[axis]);
    }
    if (meta.empty()) meta.push_back(0);
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), left.options().dtype(at::kLong));
    int64_t kind = 0;
    switch (type) {
        case at::kFloat: kind = 0; break;
        case at::kHalf: kind = 1; break;
        case at::kBFloat16: kind = 2; break;
        case at::kDouble:
        case at::kComplexDouble:
            TORCH_CHECK(false, "Native FP64 contraction arithmetic is unavailable on this Ascend target");
        case at::kLong: kind = 4; break;
        case at::kInt: kind = 5; break;
        case at::kShort: kind = 6; break;
        case at::kChar: kind = 7; break;
        case at::kByte: kind = 8; break;
        case at::kBool: kind = 9; break;
        case at::kComplexFloat: kind = 10; break;
        default: TORCH_CHECK(false, "Unsupported contraction dtype: ", type);
    }
    const int64_t flags = binary | (left.is_neg() << 1) | ((binary && right.is_neg()) << 2) |
                          (left.is_conj() << 3) | ((binary && right.is_conj()) << 4);
    const int64_t count = result.numel();
    const uint32_t blocks = std::min<int64_t>(56, (count + 255) / 256);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "einsum stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2("einsum_strided", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        auto lhs = reduction ? left.data_ptr() : result.data_ptr();
        auto rhs = binary && reduction ? right.data_ptr() : lhs;
        return ACLRT_LAUNCH_KERNEL(einsum_strided)(blocks, stream, lhs, rhs, result.data_ptr(),
            metadata.data_ptr(), count, reduction, rank, axes, kind, flags);
    });
    return result;
}

namespace {
constexpr int64_t letters = 52;
constexpr int64_t dots = -1;

struct Operand {
    Tensor tensor;
    Sizes labels;
};

Sizes parse_labels(const std::string& text) {
    Sizes labels;
    bool ellipsis = false;
    for (size_t pos = 0; pos < text.size(); ++pos) {
        const char symbol = text[pos];
        if (symbol >= 'A' && symbol <= 'Z') labels.push_back(symbol - 'A');
        else if (symbol >= 'a' && symbol <= 'z') labels.push_back(symbol - 'a' + 26);
        else {
            TORCH_CHECK(!ellipsis && text.compare(pos, 3, "...") == 0, "Invalid einsum label");
            ellipsis = true;
            labels.push_back(dots);
            pos += 2;
        }
    }
    return labels;
}

bool contains(const Sizes& labels, int64_t label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
}

Sizes expand_labels(const Sizes& labels, int64_t count, int64_t maximum) {
    Sizes expanded;
    for (auto label : labels) {
        if (label != dots) expanded.push_back(label);
        else for (int64_t axis = maximum - count; axis < maximum; ++axis) expanded.push_back(letters + axis);
    }
    return expanded;
}

Operand diagonal_view(const Tensor& tensor, const Sizes& labels) {
    Sizes unique, shape, strides;
    for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
        auto found = std::find(unique.begin(), unique.end(), labels[axis]);
        if (found == unique.end()) {
            unique.push_back(labels[axis]);
            shape.push_back(tensor.size(axis));
            strides.push_back(tensor.stride(axis));
        } else {
            auto index = found - unique.begin();
            TORCH_CHECK(shape[index] == tensor.size(axis), "Repeated einsum label has unequal dimensions");
            strides[index] += tensor.stride(axis);
        }
    }
    return {unique.size() == labels.size() ? tensor : tensor.as_strided(shape, strides), unique};
}

int64_t extent(const Operand& operand, int64_t label) {
    auto found = std::find(operand.labels.begin(), operand.labels.end(), label);
    return found == operand.labels.end() ? 1 : operand.tensor.size(found - operand.labels.begin());
}

int64_t effective_stride(const Operand& operand, int64_t label) {
    auto found = std::find(operand.labels.begin(), operand.labels.end(), label);
    if (found == operand.labels.end()) return 0;
    auto axis = found - operand.labels.begin();
    return operand.tensor.size(axis) == 1 ? 0 : operand.tensor.stride(axis);
}

Operand contract(const Operand& left, const Operand& right, const Sizes& wanted) {
    Sizes shared, leftFree, rightFree, reduced;
    for (auto label : wanted) {
        const bool inLeft = contains(left.labels, label);
        const bool inRight = contains(right.labels, label);
        if (inLeft && inRight) shared.push_back(label);
        else if (inLeft) leftFree.push_back(label);
        else if (inRight) rightFree.push_back(label);
    }
    for (const auto* operand : {&left, &right}) {
        for (auto label : operand->labels) {
            if (!contains(wanted, label) && !contains(reduced, label)) reduced.push_back(label);
        }
    }
    if (!right.tensor.defined() && reduced.empty()) {
        Sizes order;
        for (auto label : wanted) {
            order.push_back(std::find(left.labels.begin(), left.labels.end(), label) - left.labels.begin());
        }
        return {left.tensor.permute(order), wanted};
    }
    const bool swap = !leftFree.empty() && !rightFree.empty() &&
        std::find(wanted.begin(), wanted.end(), rightFree.front()) <
        std::find(wanted.begin(), wanted.end(), leftFree.front());
    if (swap) std::swap(leftFree, rightFree);
    Sizes physical = shared;
    physical.insert(physical.end(), leftFree.begin(), leftFree.end());
    physical.insert(physical.end(), rightFree.begin(), rightFree.end());
    Sizes outputSizes, reductionSizes, leftStrides, rightStrides;
    for (const auto* axes : {&physical, &reduced}) {
        for (auto label : *axes) {
            const auto lhs = extent(left, label), rhs = extent(right, label);
            TORCH_CHECK(lhs == rhs || lhs == 1 || rhs == 1, "Incompatible einsum extents");
            (axes == &physical ? outputSizes : reductionSizes).push_back(lhs == 1 ? rhs : lhs);
            leftStrides.push_back(effective_stride(left, label));
            rightStrides.push_back(effective_stride(right, label));
        }
    }
    auto result = swap ? launch_contraction(right.tensor, left.tensor, outputSizes, reductionSizes, rightStrides, leftStrides)
                       : launch_contraction(left.tensor, right.tensor, outputSizes, reductionSizes, leftStrides, rightStrides);
    Sizes order;
    for (auto label : wanted) {
        order.push_back(std::find(physical.begin(), physical.end(), label) - physical.begin());
    }
    return {result.permute(order), wanted};
}
}

Tensor general_einsum(const std::string& equation, const std::vector<Tensor>& operands, const Path& path) {
    std::string text;
    for (char symbol : equation) if (symbol != ' ') text.push_back(symbol);
    const auto arrow = text.find("->");
    const auto inputs = text.substr(0, arrow);
    std::vector<Sizes> terms;
    Sizes counts(letters, 0), ellipsisRanks;
    int64_t maximum = 0;
    size_t begin = 0;
    while (true) {
        const auto comma = inputs.find(',', begin);
        TORCH_CHECK(terms.size() < operands.size(), "Too few einsum operands");
        auto labels = parse_labels(inputs.substr(begin, comma - begin));
        const auto& tensor = operands[terms.size()];
        TORCH_CHECK(tensor.device() == operands.front().device(), "Expected operands on one device");
        const bool hasDots = contains(labels, dots);
        const int64_t extra = tensor.dim() - static_cast<int64_t>(labels.size()) + hasDots;
        TORCH_CHECK(extra >= 0 && (hasDots || extra == 0), "Einsum rank mismatch");
        for (auto label : labels) if (label != dots) ++counts[label];
        maximum = std::max(maximum, extra);
        ellipsisRanks.push_back(extra);
        terms.push_back(std::move(labels));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    TORCH_CHECK(terms.size() == operands.size(), "Too many einsum operands");
    TORCH_CHECK(!path || path->size() == 2 * (operands.size() - 1), "Invalid einsum path length");
    Sizes output;
    if (arrow == std::string::npos) {
        for (int64_t axis = 0; axis < maximum; ++axis) output.push_back(letters + axis);
        for (int64_t label = 0; label < letters; ++label) if (counts[label] == 1) output.push_back(label);
    } else {
        for (auto label : expand_labels(parse_labels(text.substr(arrow + 2)), maximum, maximum)) {
            TORCH_CHECK((label >= letters || counts[label]) && !contains(output, label), "Invalid einsum output");
            output.push_back(label);
        }
    }
    std::vector<Operand> active;
    for (size_t index = 0; index < operands.size(); ++index) {
        active.push_back(diagonal_view(operands[index], expand_labels(terms[index], ellipsisRanks[index], maximum)));
    }
    if (active.size() == 1) return contract(active.front(), Operand{}, output).tensor;
    size_t cursor = 0;
    while (active.size() > 1) {
        int64_t first = path ? (*path)[cursor++] : 0;
        int64_t second = path ? (*path)[cursor++] : 1;
        if (first > second) std::swap(first, second);
        TORCH_CHECK(first >= 0 && first != second && second < static_cast<int64_t>(active.size()), "Invalid einsum path index");
        auto left = std::move(active[first]);
        auto right = std::move(active[second]);
        active.erase(active.begin() + second);
        active.erase(active.begin() + first);
        Sizes wanted;
        for (auto label : output) {
            if (contains(left.labels, label) || contains(right.labels, label)) wanted.push_back(label);
        }
        for (const auto& remaining : active) {
            for (auto label : remaining.labels) {
                if (!contains(wanted, label) && (contains(left.labels, label) || contains(right.labels, label)))
                    wanted.push_back(label);
            }
        }
        auto result = contract(left, right, wanted);
        if (path) active.push_back(std::move(result));
        else active.insert(active.begin(), std::move(result));
    }
    return active.front().tensor;
}
