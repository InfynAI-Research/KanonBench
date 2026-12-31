#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <optional>

extern "C" void scan_launch(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);

static at::Tensor scan(const at::Tensor& input, int64_t dim, std::optional<at::ScalarType> dtype) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1, "expected NPU input");
    TORCH_CHECK(!dtype || *dtype == input.scalar_type(), "unsupported scan dtype");
    const auto rank = input.dim();
    const auto axis = dim < 0 ? dim + rank : dim;
    TORCH_CHECK(axis >= 0 && axis < rank, "invalid scan dimension");
    uint32_t mode = 0;
    uint64_t outer = 1, width = 1, batches = 1;
    const uint64_t height = input.size(axis);
    const uint64_t elements = input.numel();
    if (input.scalar_type() == at::kInt && dtype && rank == 1 && input.is_contiguous()) {
        mode = 3;
    } else {
        TORCH_CHECK(input.scalar_type() == at::kFloat, "unsupported scan dtype");
        if (rank >= 2 && input.is_contiguous() && axis == rank - 2) {
            width = input.size(-1);
            if (elements) outer = elements / height / width;
        } else if (input.is_contiguous() && axis == rank - 1) {
            mode = 1;
            if (elements) outer = elements / height;
        } else if (rank == 4 && axis == rank - 1 && input.is_contiguous(at::MemoryFormat::ChannelsLast)) {
            mode = 2;
            batches = input.size(0);
            width = input.size(1);
            outer = input.size(2);
        } else {
            TORCH_CHECK(false, "unsupported scan layout");
        }
    }
    const c10::DeviceGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options());
    if (!elements) return output;
    uint32_t words[3] = {mode | (input.is_neg() ? 4u : 0u), 0, 0};
    unsigned byte = 1;
    auto encode = [&](uint64_t value) {
        do {
            uint32_t digit = static_cast<uint32_t>(value & 127);
            value >>= 7;
            if (value) digit |= 128;
            TORCH_CHECK(byte < sizeof(words), "scan extent encoding exceeds launch fields");
            words[byte / 4] |= digit << ((byte % 4) * 8);
            ++byte;
        } while (value);
    };
    encode(outer);
    encode(height);
    encode(width);
    const uint32_t route = words[0], count = words[1], slab = words[2];
    const uint64_t batchBytes = elements / batches * sizeof(float);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        const aclError status = aclrtUseStreamResInCurrentThread(stream);
        TORCH_CHECK(status == ACL_SUCCESS, "scan stream binding failed with code ", status);
    }
    auto launch = [input, output, stream, route, count, slab, batches, batchBytes]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            const aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        for (uint64_t batch = 0; batch < batches; ++batch) {
            scan_launch(stream, static_cast<uint8_t*>(input.data_ptr()) + batch * batchBytes,
                        static_cast<uint8_t*>(output.data_ptr()) + batch * batchBytes, route, count, slab);
        }
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("KanonScan", launch);
    return output;
}

PYBIND11_MODULE(kanon_op, module) {
    module.def("scan", &scan, pybind11::arg("self"), pybind11::arg("dim"),
               pybind11::kw_only(), pybind11::arg("dtype") = pybind11::none());
}
