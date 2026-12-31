#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <vector>
#include "aclrtlaunch_gather_decode.h"
#include "aclrtlaunch_gather_tiled.h"
#include "aclrtlaunch_gather_strided.h"

namespace {
template <typename Launch>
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

at::Tensor run(at::Tensor source, int64_t dim, at::Tensor index, bool sparseGrad) {
    TORCH_CHECK(source.device() == index.device() && source.device().is_privateuseone(),
                "gather expects source and index on the same NPU");
    c10::DeviceGuard guard(source.device());
    int64_t rank = std::max<int64_t>(source.dim(), 1);
    TORCH_CHECK_INDEX(dim >= -rank && dim < rank, "gather dimension out of range");
    if (dim < 0) dim += rank;
    auto output = at::empty(index.sizes(), source.options());
    int64_t count = index.numel();
    if (count == 0) return output;
    if (source.dim() == 2 && index.dim() == 2 && dim == 1 &&
        source.scalar_type() == at::kFloat && index.scalar_type() == at::kLong &&
        source.is_contiguous() && index.is_contiguous() &&
        source.size(1) > 0 && source.size(1) <= 128 && index.size(1) <= 8) {
        int64_t rows = index.size(0);
        TORCH_CHECK(rows <= source.size(0), "gather index exceeds source rows");
        uint32_t sourceWidth = source.size(1);
        uint32_t indexWidth = index.size(1);
        if (rows == 1) {
            enqueue("gather_decode", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(gather_decode)(1, stream, source.data_ptr(),
                    index.data_ptr(), output.data_ptr(), rows, sourceWidth, indexWidth);
            });
        } else {
            uint32_t blocks = std::min<int64_t>(56, (rows - 1) / 32 + 1);
            enqueue("gather_tiled", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(gather_tiled)(blocks, stream, source.data_ptr(),
                    index.data_ptr(), output.data_ptr(), rows, sourceWidth, indexWidth);
            });
        }
        return output;
    }

    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                "gather index must be int64 or int32");
    TORCH_CHECK(std::max<int64_t>(index.dim(), 1) == rank, "gather rank mismatch");
    int64_t axisSize = source.dim() ? source.size(dim) : 1;
    int64_t axisStride = source.dim() ? source.stride(dim) : 0;
    TORCH_CHECK_INDEX(axisSize > 0, "cannot gather from an empty axis");
    uint32_t bytes = source.element_size();
    uint32_t indexBytes = index.element_size();
    TORCH_CHECK(bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8 || bytes == 16,
                "unsupported gather payload width");
    std::array<int64_t, 12> local{};
    std::vector<int64_t> meta;
    if (rank > 4) meta.resize(rank * 3);
    auto fields = rank > 4 ? meta.data() : local.data();
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        int64_t extent = index.dim() ? index.size(axis) : 1;
        TORCH_CHECK(axis == dim || extent <= source.size(axis),
                    "gather index exceeds source at dimension ", axis);
        *fields++ = extent;
        *fields++ = axis == dim ? 0 : source.stride(axis);
        *fields++ = index.dim() ? index.stride(axis) : 0;
    }
    at::Tensor metadata;
    if (rank > 4) {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), source.options().dtype(at::kLong));
    }
    uint32_t blocks = std::min<int64_t>(56, (count - 1) / 256 + 1);
    enqueue("gather_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(gather_strided)(blocks, stream, source.data_ptr(),
            index.data_ptr(), output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr,
            count, axisSize, axisStride, static_cast<uint32_t>(rank), bytes, indexBytes,
            local[0], local[1], local[2], local[3], local[4], local[5],
            local[6], local[7], local[8], local[9], local[10], local[11]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("self"), py::arg("dim"), py::arg("index"),
               py::kw_only(), py::arg("sparse_grad") = false);
}
