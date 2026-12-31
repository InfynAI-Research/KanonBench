#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_widen_vf.h"
#include "aclrtlaunch_narrow_vf.h"
#include "aclrtlaunch_widen_bf.h"
#include "aclrtlaunch_narrow_bf.h"
#include "aclrtlaunch_expand_bool.h"
#include "aclrtlaunch_truth_line.h"
#include "aclrtlaunch_cast_generic.h"
#include <ATen/ExpandUtils.h>

namespace {
int32_t dtype_code(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return 0;
        case at::kBFloat16: return 1;
        case at::kHalf: return 2;
        case at::kLong: return 4;
        case at::kInt: return 5;
        case at::kShort: return 6;
        case at::kChar: return 7;
        case at::kByte: return 8;
        case at::kBool: return 9;
        default: TORCH_CHECK(false, "Unsupported cast dtype: ", type);
    }
}

std::vector<int64_t> layout_metadata(const at::Tensor &source, const at::Tensor &result) {
    std::vector<int64_t> meta;
    for (int64_t axis = source.dim() - 1; axis >= 0; --axis) {
        const auto size = source.size(axis);
        if (size == 1) continue;
        const auto input_stride = source.stride(axis);
        const auto output_stride = result.stride(axis);
        const auto end = meta.size();
        if (end && input_stride == meta[end - 3] * meta[end - 2] &&
            output_stride == meta[end - 3] * meta[end - 1]) {
            meta[end - 3] *= size;
        } else {
            meta.insert(meta.end(), {size, input_stride, output_stride});
        }
    }
    return meta;
}

}

at::Tensor decode(at::Tensor input, at::ScalarType dtype, bool non_blocking, bool copy,
                  pybind11::object memory_format) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1, "expected NPU tensor");
    c10::DeviceGuard guard(input.device());
    if (!copy && memory_format.is_none() && input.scalar_type() == dtype) return input;
    const bool widen = input.scalar_type() == at::kBFloat16 && dtype == at::kFloat;
    const bool narrow = input.scalar_type() == at::kFloat && dtype == at::kBFloat16;
    const bool expand = input.scalar_type() == at::kFloat && dtype == at::kBool &&
        input.numel() <= 16384 && std::all_of(input.strides().begin(), input.strides().end(),
                                              [](int64_t stride) { return stride == 0; });
    TORCH_CHECK(memory_format.is_none(), "explicit memory_format is unsupported");
    const auto opt = input.options().dtype(dtype);
    const bool packed = input.is_contiguous() || input.is_non_overlapping_and_dense();
    auto output = packed ? at::empty_strided(input.sizes(), input.strides(), opt)
                         : at::empty_strided(input.sizes(), at::infer_dense_strides(input.sizes(), input.strides()), opt);
    if (!input.numel()) return output;
    if (!expand && (!(widen || narrow) || !packed || input.numel() > UINT32_MAX - 16384)) {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream))
            TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
        const int32_t from = dtype_code(input.scalar_type());
        const int32_t to = dtype_code(dtype);
        const int64_t count = input.numel();
        const uint32_t blocks = std::min<int64_t>(56, (count - 1) / 1024 + 1);
        at::Tensor metadata;
        int32_t rank = 0;
        if (!packed) {
            auto meta = layout_metadata(input, output);
            rank = meta.size() / 3;
            if (rank) metadata = at::tensor(at::ArrayRef<int64_t>(meta), opt.dtype(at::kLong));
        }
        at_npu::native::OpCommand::RunOpApiV2("cast_general", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream))
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            return ACLRT_LAUNCH_KERNEL(cast_generic)(rank ? 1U : blocks, stream, input.data_ptr(), output.data_ptr(),
                metadata.defined() ? metadata.data_ptr() : nullptr, count, rank, from, to);
        });
        return output;
    }
    const uint32_t count = input.numel();
    const bool aligned = ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
                           reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0;
    const bool whole = aligned && count % 128 == 0 && count <= 203136 / 6;
    // Whole cache lines suitable for unrolled one-core writes.
    constexpr uint32_t lineBytes = 64;
    const bool line = expand && count <= 2 * lineBytes && count % lineBytes == 0 &&
                      (reinterpret_cast<uintptr_t>(output.data_ptr()) & (lineBytes - 1)) == 0;
    auto launch = line ? ACLRT_LAUNCH_KERNEL(truth_line) :
        expand ? ACLRT_LAUNCH_KERNEL(expand_bool) :
        whole ? (widen ? ACLRT_LAUNCH_KERNEL(widen_vf) : ACLRT_LAUNCH_KERNEL(narrow_vf)) :
                (widen ? ACLRT_LAUNCH_KERNEL(widen_bf) : ACLRT_LAUNCH_KERNEL(narrow_bf));
    const uint32_t blocks = expand || whole ? 1 : count > 16384 ? 56 : count >= 2048 ? 4 : 1;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("decode_cast", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return launch(blocks, stream, input.data_ptr(), output.data_ptr(), count);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("decode", &decode, py::arg("self"), py::arg("dtype"), py::arg("non_blocking") = false,
               py::arg("copy") = false, py::arg("memory_format") = py::none());
}
