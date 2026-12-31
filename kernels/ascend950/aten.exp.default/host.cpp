#include "axes.h"
#include <algorithm>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_exp_vector.h"
#include "aclrtlaunch_exp_aligned.h"
#include "aclrtlaunch_exp_medium.h"
#include "aclrtlaunch_exp_one_pass.h"
#include "aclrtlaunch_exp_medium_stream.h"
#include "aclrtlaunch_exp_stream.h"
#include "aclrtlaunch_exp_view.h"

#define KANON_TUNE_CORE_COUNT 18

static int kindOf(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return 0;
        case at::kHalf: return 1;
        case at::kBFloat16: return 2;
        case at::kBool: return 9;
        case at::kByte: return 3;
        case at::kChar: return 4;
        case at::kShort: return 5;
        case at::kInt: return 6;
        case at::kLong: return 7;
        case at::kComplexFloat: return 8;
        default: TORCH_CHECK(false, "Unsupported exp input: ", type);
    }
}

at::Tensor run(at::Tensor input) {
    TORCH_CHECK(input.defined() && input.device().type() == c10::DeviceType::PrivateUse1 &&
                input.layout() == at::kStrided, "exp expects a strided NPU tensor");
    c10::DeviceGuard guard(input.device());
    int64_t count = input.numel();
    bool flat = input.scalar_type() == at::kFloat && input.is_contiguous() && !input.is_neg();
    bool tiny = flat && count > 0 && count <= 64;
    int kind = kindOf(input.scalar_type());
    auto dtype = at::isIntegralType(input.scalar_type(), true) ? at::kFloat : input.scalar_type();
    auto output = at::empty_like(input, input.options().dtype(dtype));
    if (!count) return output;
    ViewAxes metadata{};
    int64_t step = 1;
    int32_t rank = 0;
    TORCH_CHECK(!input.is_neg() || input.scalar_type() != at::kBool, "Boolean negation is undefined");
    const int32_t flags = (input.is_neg() ? 1 : 0) | (input.is_conj() ? 2 : 0);
    if (!flat) {
        std::vector<int64_t> axes, meta;
        for (int axis = 0; axis < input.dim(); ++axis)
            if (input.size(axis) > 1) axes.push_back(axis);
        std::sort(axes.begin(), axes.end(), [&](int left, int right) {
            return output.stride(left) < output.stride(right);
        });
        for (auto axis : axes) {
            auto stride = input.stride(axis);
            if (!meta.empty() && meta[meta.size()-2] * meta.back() == stride)
                meta[meta.size()-2] *= input.size(axis);
            else meta.insert(meta.end(), {input.size(axis), stride});
        }
        if (meta.size() == 2) step = meta.back();
        if (meta.size() > 2) {
            rank = meta.size() / 2;
            TORCH_CHECK(rank <= 64, "too many strides for exp");
            std::copy(meta.begin(), meta.end(), metadata.fields);
        }
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("native_exp", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        auto src = input.data_ptr(), dst = output.data_ptr();
        const bool aligned = !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31U);
        if (tiny && aligned && !(count & 7))
            return ACLRT_LAUNCH_KERNEL(exp_aligned)(1, stream, src, dst, uint32_t(count));
        if (tiny) return ACLRT_LAUNCH_KERNEL(exp_vector)(1, stream, src, dst, uint32_t(count));
        int64_t vectors = (count + 63) / 64;
        uint32_t blocks = std::min<int64_t>(56, vectors);
        constexpr uint32_t capacity = 24576;
        if (flat && count > capacity && count <= blocks * capacity && count % 64 == 0 && aligned) {
            return ACLRT_LAUNCH_KERNEL(exp_one_pass)(blocks, stream, src, dst,
                static_cast<uint32_t>(vectors / blocks), static_cast<uint32_t>(vectors % blocks));
        }
        if (flat && count <= blocks * 16384) {
            const uint32_t minBlocks = (count + 16383) / 16384;
            if (minBlocks > 16 && minBlocks <= 32) {
                constexpr uint32_t active = KANON_TUNE_CORE_COUNT;
                static_assert(active >= 16 && active <= 24);
                return ACLRT_LAUNCH_KERNEL(exp_medium_stream)(active, stream, src, dst,
                    uint32_t(count), uint32_t(vectors / active * 64), uint32_t(vectors % active));
            }
            blocks = std::min(blocks, std::max<uint32_t>(minBlocks, 32));
            uint32_t baseLength = (vectors / blocks) * 64;
            uint32_t extraBlocks = vectors % blocks;
            return ACLRT_LAUNCH_KERNEL(exp_medium)(blocks, stream, src, dst, uint32_t(count), baseLength, extraBlocks);
        }
        if (flat) return ACLRT_LAUNCH_KERNEL(exp_stream)(blocks, stream, src, dst, count);
        ViewAxes info = metadata;
        return ACLRT_LAUNCH_KERNEL(exp_view)(blocks, stream, src, dst, count, &info, step, rank, kind, flags);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("run", &run); }
