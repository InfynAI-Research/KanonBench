#include <torch/extension.h>
#include <torch/csrc/Layout.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include "aclrtlaunch_zeros_fp32.h"
#include "aclrtlaunch_zeros_fp32_aligned.h"
#include "aclrtlaunch_zeros_bytes.h"
#include "aclrtlaunch_zeros_stream.h"

namespace {
namespace py = pybind11;

void fillDense(at::Tensor output) {
    const uint64_t count = output.numel();
    if (!count) return;
    const uint64_t bytes = count * output.element_size();
    constexpr uint32_t maxCores = 56;
    const uint32_t cores = std::min<uint64_t>(maxCores, (bytes + 16383) / 16384);
    const bool streaming = bytes > maxCores * 65536ULL;
    const bool fp32 = output.scalar_type() == at::kFloat;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2("zeros_like_fill",
        [output, stream, cores, count, bytes, streaming, fp32]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            if (streaming) {
                return ACLRT_LAUNCH_KERNEL(zeros_stream)(cores, stream, output.data_ptr(), bytes);
            }
            if (fp32) {
                if (count > 1 && bytes % (cores * 256ULL) == 0 && bytes / cores <= 65536ULL) {
                    const uint32_t span = static_cast<uint32_t>(bytes / cores);
                    return ACLRT_LAUNCH_KERNEL(zeros_fp32_aligned)(cores, stream, output.data_ptr(), span);
                }
                return ACLRT_LAUNCH_KERNEL(zeros_fp32)(cores, stream, output.data_ptr(), count);
            }
            return ACLRT_LAUNCH_KERNEL(zeros_bytes)(cores, stream, output.data_ptr(), bytes);
        });
}

at::Tensor run(const at::Tensor& input, std::optional<at::ScalarType> dtype,
               py::object layoutArg, py::object deviceArg, std::optional<bool> pinMemory,
               std::optional<at::MemoryFormat> memoryFormat) {
    std::optional<at::Layout> layout;
    if (!layoutArg.is_none()) {
        TORCH_CHECK(THPLayout_Check(layoutArg.ptr()), "expected torch.layout");
        layout = reinterpret_cast<THPLayout*>(layoutArg.ptr())->layout;
    }
    std::optional<at::Device> device;
    if (!deviceArg.is_none()) {
        if (py::isinstance<py::str>(deviceArg)) {
            device = at::Device(deviceArg.cast<std::string>());
        } else if (py::isinstance<py::int_>(deviceArg)) {
            device = at::Device(c10::DeviceType::PrivateUse1, deviceArg.cast<c10::DeviceIndex>());
        } else {
            device = deviceArg.cast<at::Device>();
        }
    }
    TORCH_CHECK(input.device().is_privateuseone() && device.value_or(input.device()).is_privateuseone(),
                "zeros_like requires NPU input and output");
    TORCH_CHECK(input.layout() == at::kStrided && layout.value_or(input.layout()) == at::kStrided,
                "zeros_like supports strided storage");
    TORCH_CHECK(!pinMemory.value_or(false), "pinned memory is unavailable for NPU");
    c10::DeviceGuard guard(device.value_or(input.device()));
    const auto target = layout.value_or(input.layout());
    if (target == at::kStrided && input.layout() == at::kStrided &&
        input.scalar_type() == at::kFloat && dtype.value_or(at::kFloat) == at::kFloat &&
        !device && !pinMemory.value_or(false) &&
        memoryFormat.value_or(at::MemoryFormat::Preserve) == at::MemoryFormat::Preserve &&
        input.is_contiguous()) {
        auto output = at::empty_strided(input.sizes(), input.strides(), input.options());
        fillDense(output);
        return output;
    }
    auto output = at::empty_like(input, dtype, layout, device, pinMemory, memoryFormat);
    fillDense(output);
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, py::arg("self"), py::kw_only(),
               py::arg("dtype") = py::none(), py::arg("layout") = py::none(),
               py::arg("device") = py::none(), py::arg("pin_memory") = py::none(),
               py::arg("memory_format") = py::none());
}
