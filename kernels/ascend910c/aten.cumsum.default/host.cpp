#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_inner_scan.h"
#include "aclrtlaunch_dense_last_scan.h"
#include "aclrtlaunch_strided_scan.h"
#include "aclrtlaunch_typed_scan.h"
#include "tiles.h"

namespace {
template<class Launch>
void enqueue(const char* name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

at::Tensor run(at::Tensor input, int64_t dim, std::optional<at::ScalarType> dtype) {
    c10::DeviceGuard guard(input.device());
    const int64_t rank = input.dim();
    const int64_t dims = std::max<int64_t>(1, rank);
    TORCH_CHECK_INDEX(dim >= -dims && dim < dims, "Dimension out of range for cumsum");
    if (dim < 0) dim += dims;
    auto sourceType = input.scalar_type();
    auto resultType = dtype.value_or(at::isIntegralType(sourceType, true) ? at::kLong : sourceType);
    auto output = at::empty(input.sizes(), input.options().dtype(resultType));
    if (!input.numel()) return output;
    TORCH_CHECK(sourceType != at::kDouble && resultType != at::kDouble &&
                sourceType != at::kComplexDouble && resultType != at::kComplexDouble,
                "The Ascend 910C AIV compiler does not support FP64 scan arithmetic or conversions");
    const bool dense = input.is_contiguous();
    const int64_t scan = rank ? input.size(dim) : 1;
    int64_t inner = 1;
    for (int64_t axis = dim + 1; axis < rank; ++axis) inner *= input.size(axis);
    const int64_t lines = input.numel() / scan;
    const int64_t outer = lines / inner;
    if (dense && sourceType == at::kFloat && resultType == at::kFloat && inner > 1) {
        int64_t jobs = outer * ((inner - 1) / tileCols + 1);
        uint32_t blocks = std::min<int64_t>(48, jobs);
        enqueue("inner_scan", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(inner_scan)(blocks, stream, input.data_ptr(),
                output.data_ptr(), outer, scan, inner);
        });
        return output;
    }
    if (dense && sourceType == at::kFloat && resultType == at::kFloat && inner == 1 && lines >= 64) {
        uint32_t blocks = std::min<int64_t>(48, (lines - 1) / 64 + 1);
        enqueue("dense_last_scan", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(dense_last_scan)(blocks, stream, input.data_ptr(),
                output.data_ptr(), lines, scan);
        });
        return output;
    }
    std::vector<int64_t> layout;
    if (!dense) {
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            if (axis == dim || input.size(axis) == 1) continue;
            if (!layout.empty() && input.stride(axis) == layout.back() * layout[layout.size() - 2]) {
                layout[layout.size() - 2] *= input.size(axis);
            } else {
                layout.push_back(input.size(axis));
                layout.push_back(input.stride(axis));
            }
        }
    }
    int64_t axes = dense ? -1 : static_cast<int64_t>(layout.size() / 2);
    int64_t stride = dense ? inner : input.stride(dim);
    if (!dense && sourceType == at::kFloat && resultType == at::kFloat && inner == 1 &&
        axes == 2 && layout[3] == 1 && stride == layout[2] && layout[1] == scan * stride) {
        const int64_t indices = layout[0];
        const int64_t jobs = indices * ((stride - 1) / 64 + 1);
        uint32_t blocks = std::min<int64_t>(48, jobs);
        enqueue("strided_scan", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(strided_scan)(blocks, stream, input.data_ptr(),
                output.data_ptr(), indices, scan, stride);
        });
        return output;
    }
    at::Tensor metadata;
    if (axes > 4) {
        metadata = at::tensor(at::ArrayRef<int64_t>(layout), input.options().dtype(at::kLong));
    }
    layout.resize(8, 0);
    std::array<int64_t, 8> args{};
    std::copy_n(layout.begin(), 8, args.begin());
    uint32_t blocks = std::min<int64_t>(48, lines);
    enqueue("typed_scan", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(typed_scan)(blocks, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, lines, scan, inner, stride, axes,
            args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
            static_cast<int32_t>(sourceType), static_cast<int32_t>(resultType));
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("dtype") = pybind11::none());
}
