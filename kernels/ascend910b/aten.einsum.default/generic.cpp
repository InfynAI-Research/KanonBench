#include "planner.h"
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_einsum_fallback.h"
#include <limits>

namespace {
using namespace einsum;

int64_t dtype_code(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return 0;
        case at::kHalf: return 1;
        case at::kBFloat16: return 2;
        case at::kDouble:
        case at::kComplexDouble:
            TORCH_CHECK(false, "FP64 arithmetic is unavailable on this AscendC target");
        case at::kLong: return 4;
        case at::kInt: return 5;
        case at::kShort: return 6;
        case at::kChar: return 7;
        case at::kByte: return 8;
        case at::kBool: return 9;
        case at::kComplexFloat: return 10;
        default: TORCH_CHECK(false, "unsupported einsum scalar type ", type);
    }
}

struct Launch {
    at::Tensor left, right, output;
    int64_t offset, count, outputRank, rank, reductionSize, dtype, unary, vectorRows;
    uint32_t blocks;
};

struct Executor {
    std::vector<int64_t> metadata;
    std::vector<Launch> launches;

    Operand prepare(const Stage &stage) {
        const auto &left = stage.left.tensor;
        const auto &right = stage.unary ? left : stage.right.tensor;
        TORCH_CHECK(left.scalar_type() == right.scalar_type(),
                    "einsum contraction requires matching operand types");
        std::vector<int64_t> shape;
        Operand result;
        for (int label : stage.output) {
            const int64_t extent = stage.sizes.at(label);
            shape.push_back(extent);
            result.sizes[label] = extent;
        }
        auto outputType = left.scalar_type();
        if (stage.unary && at::isIntegralType(outputType, true)) outputType = at::kLong;
        result.tensor = at::empty(shape, left.options().dtype(outputType));
        for (size_t axis = 0; axis < shape.size(); ++axis)
            result.strides[stage.output[axis]] = result.tensor.stride(axis);
        const int64_t count = result.tensor.numel();
        if (count == 0) return result;
        const int64_t offset = metadata.size();
        auto append = [&](int label) {
            metadata.push_back(stage.sizes.at(label));
            metadata.push_back(stage.left.stride(label));
            metadata.push_back(stage.unary ? 0 : stage.right.stride(label));
        };
        for (int label : stage.output) append(label);
        int64_t reductionSize = 1;
        for (int label : stage.reduction) {
            append(label);
            const auto extent = stage.sizes.at(label);
            TORCH_CHECK(extent == 0 || reductionSize <= std::numeric_limits<int64_t>::max() / extent,
                        "einsum reduction size overflow");
            reductionSize *= extent;
        }
        const int64_t outputRank = stage.output.size();
        const int64_t rank = outputRank + stage.reduction.size();
        const int64_t dtype = dtype_code(left.scalar_type());
        bool vectorRows = false;
        int64_t tasks = (count + 31 / result.tensor.element_size()) / (32 / result.tensor.element_size());
        if (!stage.unary && dtype == 0 && outputRank && stage.reduction.size() == 1 && reductionSize) {
            const int last = stage.output.back();
            const int reduction = stage.reduction.front();
            const auto columns = stage.sizes.at(last);
            const auto pitch = stage.right.stride(reduction);
            vectorRows = stage.left.stride(last) == 0 && stage.right.stride(last) == 1 &&
                         pitch >= columns && pitch <= UINT32_MAX / sizeof(float);
            if (vectorRows) tasks = count / columns * ((columns + 127) / 128);
        }
        launches.push_back({left, right, result.tensor, offset, count, outputRank, rank,
                            reductionSize, dtype, stage.unary, vectorRows,
                            static_cast<uint32_t>(std::min<int64_t>(40, tasks))});
        return result;
    }

    void execute(aclrtStream stream) {
        if (launches.empty()) return;
        if (metadata.empty()) metadata.push_back(0);
        const auto &input = launches.front().left;
        auto deviceMeta = at::tensor(at::ArrayRef<int64_t>(metadata), input.options().dtype(at::kLong));
        for (const auto &launch : launches) {
            at_npu::native::OpCommand::RunOpApiV2("einsum_fallback", [launch, deviceMeta, stream]() -> int {
                if (c10_npu::check_dequeue_need_use(stream)) {
                    if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
                }
                return ACLRT_LAUNCH_KERNEL(einsum_fallback)(launch.blocks, stream,
                    launch.left.data_ptr(), launch.right.data_ptr(), launch.output.data_ptr(),
                    deviceMeta.data_ptr(), launch.offset, launch.count, launch.outputRank,
                    launch.rank, launch.reductionSize, launch.dtype, launch.unary, launch.vectorRows);
            });
        }
    }
};
}

at::Tensor generic_einsum(const std::string &equation, const std::vector<at::Tensor> &inputs,
                          const einsum::Path &path, aclrtStream stream) {
    Executor executor;
    auto output = einsum::contract(einsum::parse(equation, inputs), path,
        [&](const einsum::Stage &stage) { return executor.prepare(stage); });
    executor.execute(stream);
    return output;
}
