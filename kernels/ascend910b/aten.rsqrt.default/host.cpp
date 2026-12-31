#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_aligned_vec.h"
#include "aclrtlaunch_single_block_vec.h"
#include "aclrtlaunch_single_vec.h"
#include "aclrtlaunch_stream_vec.h"
#include "aclrtlaunch_generic_vec.h"

at::Tensor run(at::Tensor input) {
    c10::DeviceGuard guard(input.device());
    const auto type = input.scalar_type();
    const auto count = input.numel();
    const bool fast = type == at::kFloat && input.is_contiguous() && !input.is_neg();
    const auto target = at::isIntegralType(type, true) ? c10::get_default_dtype_as_scalartype() : type;
    const bool dense = fast || input.is_non_overlapping_and_dense();
    auto options = input.options().dtype(target);
    auto output = dense && !fast ? at::empty_strided(input.sizes(), input.strides(), options)
                                 : at::empty(input.sizes(), options);
    if (!count) return output;
    TORCH_CHECK(target == at::kFloat || target == at::kHalf || target == at::kBFloat16 ||
                target == at::kComplexFloat || target == at::kComplexHalf, "Unsupported AIV rsqrt dtype: ", target);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    if (fast) {
        const uint32_t blocks = count <= 48LL * 64
            ? uint32_t((count - 1) / 64 + 1)
            : std::min<int64_t>(48, (count - 1) / 512 + 1);
        at_npu::native::OpCommand::RunOpApiV2("DenseRsqrt", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            if (count <= 256 / sizeof(float) && count % (32 / sizeof(float)) == 0 &&
                (reinterpret_cast<uintptr_t>(input.data_ptr()) & 31) == 0 &&
                (reinterpret_cast<uintptr_t>(output.data_ptr()) & 31) == 0)
                return ACLRT_LAUNCH_KERNEL(aligned_vec)(1, stream, input.data_ptr(), output.data_ptr(), count);
            if (count == 1) return ACLRT_LAUNCH_KERNEL(single_block_vec)(1, stream, input.data_ptr(), output.data_ptr());
            if (count <= 64) return ACLRT_LAUNCH_KERNEL(single_vec)(1, stream, input.data_ptr(), output.data_ptr(), count);
            return ACLRT_LAUNCH_KERNEL(stream_vec)(blocks, stream, input.data_ptr(), output.data_ptr(), count);
        });
        return output;
    }
    std::vector<int64_t> meta;
    if (!dense) {
        for (int dim = input.dim() - 1; dim >= 0; --dim) {
            if (input.size(dim) == 1) continue;
            meta.push_back(input.size(dim));
            meta.push_back(input.stride(dim));
        }
    }
    const int rank = meta.size() / 2;
    meta.resize(std::max<size_t>(4, meta.size()));
    auto extra = rank > 2 ? at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong)) : at::Tensor();
    int flags = input.is_neg() + 2 * input.is_conj();
    uint32_t blocks = std::min<int64_t>(48, (count - 1) / 256 + 1);
    at_npu::native::OpCommand::RunOpApiV2("GenericRsqrt", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return ACLRT_LAUNCH_KERNEL(generic_vec)(blocks, stream, input.data_ptr(), output.data_ptr(), count,
            int(type), int(target), flags, rank, meta[0], meta[1], meta[2], meta[3], rank > 2 ? extra.data_ptr() : nullptr);
    });
    return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("run", &run); }
