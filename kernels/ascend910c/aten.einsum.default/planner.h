#pragma once
#include <ATen/ATen.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace einsum {
using Labels = std::vector<int>;
using Dimensions = std::map<int, int64_t>;
using Path = std::optional<std::vector<int64_t>>;
constexpr int ellipsis = -1;
constexpr int ellipsisBase = 128;

struct Operand {
    at::Tensor tensor;
    Dimensions sizes;
    Dimensions strides;

    bool has(int label) const { return sizes.count(label) != 0; }
    int64_t size(int label) const { return has(label) ? sizes.at(label) : 1; }
    int64_t stride(int label) const { return size(label) == 1 ? 0 : strides.at(label); }
};

struct Equation {
    std::vector<Operand> operands;
    Labels output;
};

inline Labels tokenize(const std::string &text) {
    Labels labels;
    bool seenEllipsis = false;
    for (size_t index = 0; index < text.size(); ++index) {
        const char symbol = text[index];
        if (symbol == '.') {
            TORCH_CHECK(!seenEllipsis && text.compare(index, 3, "...") == 0,
                        "invalid einsum ellipsis");
            labels.push_back(ellipsis);
            seenEllipsis = true;
            index += 2;
        } else {
            TORCH_CHECK((symbol >= 'a' && symbol <= 'z') || (symbol >= 'A' && symbol <= 'Z'),
                        "invalid einsum label");
            labels.push_back(symbol);
        }
    }
    return labels;
}

inline Labels expand(const Labels &tokens, int width, int maxWidth) {
    Labels result;
    for (int label : tokens) {
        if (label == ellipsis) {
            for (int axis = maxWidth - width; axis < maxWidth; ++axis)
                result.push_back(ellipsisBase + axis);
        } else {
            result.push_back(label);
        }
    }
    return result;
}

inline int64_t broadcast(int64_t first, int64_t second) {
    TORCH_CHECK(first == second || first == 1 || second == 1,
                "incompatible einsum dimensions");
    return first == 1 ? second : first;
}

inline Equation parse(std::string equation, const std::vector<at::Tensor> &inputs) {
    equation.erase(std::remove(equation.begin(), equation.end(), ' '), equation.end());
    const auto arrow = equation.find("->");
    const auto source = equation.substr(0, arrow);
    std::vector<Labels> tokens;
    std::vector<int> widths;
    std::map<int, int> occurrences;
    int maxWidth = 0;
    size_t start = 0;
    for (;;) {
        const auto comma = source.find(',', start);
        TORCH_CHECK(tokens.size() < inputs.size(), "too many einsum operand specifications");
        auto labels = tokenize(source.substr(start, comma - start));
        bool hasEllipsis = false;
        for (int label : labels) {
            if (label == ellipsis) hasEllipsis = true;
            else ++occurrences[label];
        }
        const int width = static_cast<int>(inputs[tokens.size()].dim()) -
                          static_cast<int>(labels.size()) + static_cast<int>(hasEllipsis);
        TORCH_CHECK(width >= 0 && (hasEllipsis || width == 0),
                    "einsum operand rank does not match its labels");
        maxWidth = std::max(maxWidth, width);
        widths.push_back(width);
        tokens.push_back(std::move(labels));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    TORCH_CHECK(tokens.size() == inputs.size(), "missing einsum operand specification");
    Equation result;
    Dimensions globalSizes;
    for (size_t index = 0; index < inputs.size(); ++index) {
        const auto &input = inputs[index];
        auto labels = expand(tokens[index], widths[index], maxWidth);
        Operand operand{input, {}, {}};
        for (size_t axis = 0; axis < labels.size(); ++axis) {
            const int label = labels[axis];
            const auto extent = input.size(axis);
            TORCH_CHECK(!operand.has(label) || operand.size(label) == extent,
                        "repeated einsum label has unequal dimensions");
            operand.sizes[label] = extent;
            operand.strides[label] += input.stride(axis);
            auto entry = globalSizes.emplace(label, extent);
            if (!entry.second) entry.first->second = broadcast(entry.first->second, extent);
        }
        result.operands.push_back(std::move(operand));
    }
    if (arrow == std::string::npos) {
        for (int axis = 0; axis < maxWidth; ++axis) result.output.push_back(ellipsisBase + axis);
        for (const auto &entry : occurrences)
            if (entry.second == 1) result.output.push_back(entry.first);
    } else {
        result.output = expand(tokenize(equation.substr(arrow + 2)), maxWidth, maxWidth);
        std::set<int> seen;
        for (int label : result.output) {
            TORCH_CHECK(globalSizes.count(label) && seen.insert(label).second,
                        "invalid or repeated einsum output label");
        }
    }
    return result;
}

inline at::Tensor view(const Operand &operand, const Labels &labels) {
    std::vector<int64_t> sizes, strides;
    for (int label : labels) {
        sizes.push_back(operand.sizes.at(label));
        strides.push_back(operand.strides.at(label));
    }
    return operand.tensor.as_strided(sizes, strides, operand.tensor.storage_offset());
}

struct Stage {
    Operand left, right;
    Labels output, reduction;
    Dimensions sizes;
    bool unary;
};

inline Stage plan_stage(Operand left, Operand right, const Labels &requested,
                        const std::vector<Operand> &remaining, bool unary) {
    Stage stage{std::move(left), std::move(right), {}, {}, {}, unary};
    stage.sizes = stage.left.sizes;
    for (const auto &entry : stage.right.sizes)
        stage.sizes[entry.first] = broadcast(stage.left.size(entry.first), entry.second);
    std::set<int> keep(requested.begin(), requested.end());
    for (const auto &operand : remaining)
        for (const auto &entry : operand.sizes) keep.insert(entry.first);
    Labels ordered;
    for (int label : requested)
        if (stage.sizes.count(label)) ordered.push_back(label);
    for (const auto &entry : stage.sizes) {
        const int label = entry.first;
        if (!keep.count(label)) stage.reduction.push_back(label);
        else if (std::find(requested.begin(), requested.end(), label) == requested.end())
            ordered.push_back(label);
    }
    if (unary || stage.reduction.empty()) {
        stage.output = std::move(ordered);
        return stage;
    }
    Labels shared, leftFree, rightFree;
    bool reverse = false;
    for (int label : ordered) {
        if (stage.left.has(label) && stage.right.has(label)) shared.push_back(label);
        else if (stage.left.has(label)) leftFree.push_back(label);
        else {
            if (leftFree.empty()) reverse = true;
            rightFree.push_back(label);
        }
    }
    if (reverse && !leftFree.empty()) {
        std::swap(stage.left, stage.right);
        std::swap(leftFree, rightFree);
    }
    stage.output = std::move(shared);
    stage.output.insert(stage.output.end(), leftFree.begin(), leftFree.end());
    stage.output.insert(stage.output.end(), rightFree.begin(), rightFree.end());
    return stage;
}

template <class Execute>
at::Tensor contract(Equation equation, const Path &path, Execute execute) {
    auto &operands = equation.operands;
    if (operands.size() == 1) {
        if (operands.front().sizes.size() == equation.output.size())
            return view(operands.front(), equation.output);
        auto stage = plan_stage(std::move(operands.front()), {}, equation.output, {}, true);
        return view(execute(stage), equation.output);
    }
    size_t step = 0;
    while (operands.size() > 1) {
        size_t first = path ? (*path)[2 * step] : 0;
        size_t second = path ? (*path)[2 * step + 1] : 1;
        if (first > second) std::swap(first, second);
        auto left = std::move(operands[first]);
        auto right = std::move(operands[second]);
        operands.erase(operands.begin() + second);
        operands.erase(operands.begin() + first);
        auto stage = plan_stage(std::move(left), std::move(right), equation.output, operands, false);
        auto result = execute(stage);
        if (path) operands.push_back(std::move(result));
        else operands.insert(operands.begin(), std::move(result));
        ++step;
    }
    return view(operands.front(), equation.output);
}
}
