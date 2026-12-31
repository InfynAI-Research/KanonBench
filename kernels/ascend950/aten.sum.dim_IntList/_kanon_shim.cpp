#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>

namespace py = pybind11;

extern "C" void launch_sum(void*, void*, void*, uint32_t, uint32_t, uint32_t);

static at::Tensor sum_dim(at::Tensor input, py::object dim, bool keepdim,
                          std::optional<at::ScalarType> dtype) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 && input.is_contiguous(),
                "expected a contiguous NPU tensor");
    TORCH_CHECK(!dtype || *dtype == input.scalar_type(), "unsupported output dtype");
    TORCH_CHECK(!input.is_neg(), "requires materialized input");
    int64_t axis;
    if (py::isinstance<py::int_>(dim)) {
        axis = dim.cast<int64_t>();
    } else {
        auto axes = dim.cast<std::vector<int64_t>>();
        TORCH_CHECK(axes.size() == 1, "expected one reduction axis");
        axis = axes.front();
    }
    const auto rank = input.dim();
    if (axis < 0) axis += rank;
    TORCH_CHECK(axis >= 0 && axis < rank && input.numel() > 0, "invalid reduction");
    const bool fp32 = input.scalar_type() == at::kFloat;
    TORCH_CHECK(fp32 || input.scalar_type() == at::kBFloat16, "unsupported reduction dtype");
    const uint64_t reduced = input.size(axis);
    uint64_t inner = 1;
    for (int64_t i = axis + 1; i < rank; ++i) inner *= input.size(i);
    const uint64_t outer = static_cast<uint64_t>(input.numel()) / reduced / inner;
    const uint32_t ob = 63u - __builtin_clzll(outer);
    const uint32_t ib = 63u - __builtin_clzll(inner);
    const uint32_t rb = 63u - __builtin_clzll(reduced);
    const uint64_t packed = (outer ^ (1ULL << ob)) |
        ((inner ^ (1ULL << ib)) << ob) |
        ((reduced ^ (1ULL << rb)) << (ob + ib));
    const bool vectorRows = fp32 && inner == 1 && reduced % 8 == 0 && reduced / 8 <= 255;
    const uint64_t tasks = inner == 1 ? (vectorRows ? (outer + 7) / 8 : outer)
                                      : outer * ((inner + 255) / 256);
    const uint32_t blocks = static_cast<uint32_t>(tasks < 56 ? tasks : 56);
    const uint32_t route = static_cast<uint32_t>(!fp32) | (ob << 1) | (ib << 7) |
                           (rb << 13) | (blocks << 19);
    const uint32_t count = static_cast<uint32_t>(packed);
    const uint32_t width = static_cast<uint32_t>(packed >> 32);
    c10::DeviceGuard guard(input.device());
    auto shape = input.sizes().vec();
    if (keepdim) shape[axis] = 1;
    else shape.erase(shape.begin() + axis);
    auto output = at::empty(shape, input.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "stream binding failed with code ", status);
    }
    auto callback = [input, output, stream, route, count, width]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        launch_sum(stream, input.data_ptr(), output.data_ptr(), route, count, width);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("KanonSumDim", callback);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("sum_dim", &sum_dim, py::arg("self"), py::arg("dim"),
               py::arg("keepdim") = false, py::kw_only(), py::arg("dtype") = py::none());
}
