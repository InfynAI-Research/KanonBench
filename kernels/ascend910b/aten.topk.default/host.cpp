#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <tuple>

extern "C" void launch_selection(void *, uint8_t *, uint8_t *, uint8_t *, uint32_t, uint32_t, uint32_t);

static std::tuple<at::Tensor, at::Tensor> run(const at::Tensor &input, int64_t count, int64_t dim,
                                              bool largest, bool) {
    const auto rank = input.dim();
    const auto width = rank ? input.size(-1) : 0;
    if (input.device().type() != c10::DeviceType::PrivateUse1 || input.scalar_type() != at::kFloat ||
        !input.is_contiguous() || (dim != -1 && dim != rank - 1) || !largest ||
        rank == 0 || width > UINT32_MAX || count < 0 || count > width) {
        throw pybind11::value_error("unsupported input for last-axis selection");
    }
    const auto rows = width ? input.numel() / width : 0;
    if (rows > UINT32_MAX) throw pybind11::value_error("too many rows for launch");
    auto shape = input.sizes().vec();
    shape.back() = count;
    auto values = input.new_empty(shape);
    auto indices = input.new_empty(shape, input.options().dtype(at::kLong));
    if (rows && count) {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        const bool needUse = c10_npu::check_enqueue_need_use(stream);
        at_npu::native::OpCommand::RunOpApiV2("KanonTopK", [input, values, indices, stream, needUse, rows, width, count]() -> int {
            const bool dequeueUse = c10_npu::check_dequeue_need_use(stream);
            if (needUse || dequeueUse) {
                const aclError status = aclrtUseStreamResInCurrentThread(stream);
                if (status != ACL_SUCCESS) return status;
            }
            launch_selection(stream, static_cast<uint8_t *>(input.data_ptr()),
                static_cast<uint8_t *>(values.data_ptr()), static_cast<uint8_t *>(indices.data_ptr()),
                rows, width, count);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        });
    }
    return {values, indices};
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("k"),
               pybind11::arg("dim") = -1, pybind11::arg("largest") = true,
               pybind11::arg("sorted") = true);
}
