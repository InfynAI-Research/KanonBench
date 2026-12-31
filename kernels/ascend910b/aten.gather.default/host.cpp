#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <vector>
#include "aclrtlaunch_gather_tiny.h"
#include "aclrtlaunch_gather_batched.h"
#include "aclrtlaunch_gather_strided.h"

template <typename Launch>
static void enqueueGather(const char *name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "gather stream setup failed");
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

static at::Tensor gather(at::Tensor source, int64_t dim, at::Tensor index, bool sparseGrad) {
    TORCH_CHECK(source.device() == index.device(), "gather inputs must share a device");
    c10::DeviceGuard guard(source.device());
    const int64_t rank = std::max<int64_t>(1, source.dim());
    TORCH_CHECK(dim >= -rank && dim < rank, "gather dimension out of range");
    if (dim < 0) dim += rank;
    auto output = at::empty(index.sizes(), source.options());
    const int64_t total = index.numel();
    if (total == 0) return output;

    TORCH_CHECK(source.device().type() == c10::DeviceType::PrivateUse1 &&
                source.layout() == at::kStrided && index.layout() == at::kStrided &&
                !source.is_quantized(), "gather expects strided NPU inputs");
    TORCH_CHECK(source.element_size() == 1 || source.element_size() == 2 ||
                source.element_size() == 4 || source.element_size() == 8 ||
                source.element_size() == 16, "unsupported element size");
    const bool signedSource = source.is_neg();
    const bool conjugate = source.is_conj();
    const bool signedIndex = index.is_neg();
    TORCH_CHECK(!signedSource || source.scalar_type() != at::kBool,
                "Boolean tensors do not support negation");
    const uint32_t flags = uint32_t(signedSource) | (uint32_t(conjugate) << 1) |
                           (uint32_t(signedIndex) << 2) | (uint32_t(source.is_complex()) << 3) |
                           (uint32_t(source.is_floating_point()) << 4);

    if (!(flags & 7u) && dim == 1 && source.dim() == 2 && index.dim() == 2 &&
        source.scalar_type() == at::kFloat && index.scalar_type() == at::kLong &&
        source.size(1) > 0 && source.size(1) <= 256 && index.size(1) <= 32 &&
        source.is_contiguous() && index.is_contiguous()) {
        const int64_t rows = index.size(0);
        TORCH_CHECK(rows <= source.size(0), "gather index has too many rows");
        const uint32_t width = source.size(1);
        const uint32_t columns = index.size(1);
        if (rows == 1) {
            enqueueGather("gather_tiny", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(gather_tiny)(1, stream, source.data_ptr(),
                    index.data_ptr(), output.data_ptr(), width, columns);
            });
        } else {
            const uint32_t blocks = std::min<int64_t>(40, 1 + (rows - 1) / 32);
            enqueueGather("gather_batched", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(gather_batched)(blocks, stream, source.data_ptr(),
                    index.data_ptr(), output.data_ptr(), rows, width, columns);
            });
        }
        return output;
    }

    TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                "gather requires integer indices");
    TORCH_CHECK(std::max<int64_t>(1, index.dim()) == rank, "gather rank mismatch");
    const int64_t extent = source.dim() ? source.size(dim) : 1;
    const int64_t axisStride = source.dim() ? source.stride(dim) : 0;
    TORCH_CHECK(extent > 0, "cannot gather from an empty dimension");
    std::array<int64_t, 12> small{};
    std::vector<int64_t> meta(rank > 4 ? 3 * rank : 0);
    auto values = rank > 4 ? meta.data() : small.data();
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t size = index.dim() ? index.size(axis) : 1;
        TORCH_CHECK(axis == dim || size <= source.size(axis), "gather index shape mismatch");
        values[3 * axis] = size;
        values[3 * axis + 1] = source.dim() ? source.stride(axis) : 0;
        values[3 * axis + 2] = index.dim() ? index.stride(axis) : 0;
    }
    at::Tensor metadata;
    if (rank > 4) {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), source.options().dtype(at::kLong));
    }
    const uint32_t blocks = std::min<int64_t>(40, 1 + (total - 1) / 128);
    enqueueGather("gather_strided", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(gather_strided)(blocks, stream, source.data_ptr(),
            index.data_ptr(), output.data_ptr(), metadata.defined() ? metadata.data_ptr() : nullptr,
            total, extent, axisStride, rank, dim, index.element_size(), source.element_size(), flags,
            small[0], small[1], small[2], small[3], small[4], small[5],
            small[6], small[7], small[8], small[9], small[10], small[11]);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("gather", &gather, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::arg("index"), pybind11::arg("sparse_grad") = false);
}
