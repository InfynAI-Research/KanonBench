#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "config.h"
#include "aclrtlaunch_grouped_conv.h"
#include "aclrtlaunch_short_depthwise.h"
#include "aclrtlaunch_short_depthwise_single.h"
#include "aclrtlaunch_channel_dense_depthwise.h"

namespace {
int32_t data_type(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return BF16_DATA;
        case at::kHalf: return HALF_DATA;
        case at::kFloat: return FLOAT_DATA;
        case at::kDouble: return DOUBLE_DATA;
        case at::kComplexHalf: return COMPLEX_HALF_DATA;
        case at::kComplexFloat: return COMPLEX_FLOAT_DATA;
        case at::kComplexDouble: return COMPLEX_DOUBLE_DATA;
        case at::kByte: return BYTE_DATA;
        case at::kChar: return CHAR_DATA;
        case at::kShort: return SHORT_DATA;
        case at::kInt: return INT_DATA;
        case at::kLong: return LONG_DATA;
        default: TORCH_CHECK(false, "Unsupported convolution dtype: ", type);
    }
}

int64_t parameter(const pybind11::object& value) {
    if (pybind11::isinstance<pybind11::int_>(value)) return value.cast<int64_t>();
    auto values = value.cast<std::vector<int64_t>>();
    TORCH_CHECK(values.size() == 1, "Expected one convolution parameter");
    return values.front();
}

at::Tensor run(at::Tensor input, at::Tensor weight, std::optional<at::Tensor> bias,
               pybind11::object stride, pybind11::object padding, pybind11::object dilation,
               int64_t groups) {
    TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
                "conv1d expects an NPU tensor");
    const bool has_bias = bias.has_value() && bias->defined();
    const auto plain = [](const at::Tensor& tensor) {
        return tensor.layout() == at::kStrided && !tensor.is_nested();
    };
    TORCH_CHECK(plain(input) && plain(weight) && (!has_bias || plain(*bias)),
                "conv1d expects ordinary strided tensors");
    const int64_t step = parameter(stride);
    const int64_t pad = parameter(padding);
    const int64_t spacing = parameter(dilation);
    TORCH_CHECK(input.dim() == 2 || input.dim() == 3, "Expected CL or NCL input");
    TORCH_CHECK(weight.dim() == 3 && weight.device() == input.device() &&
                weight.scalar_type() == input.scalar_type(), "Invalid weight");
    TORCH_CHECK(groups > 0 && step > 0 && spacing > 0 && pad >= 0, "Invalid convolution parameters");
    const bool batched = input.dim() == 3;
    const int64_t batches = batched ? input.size(0) : 1;
    const int64_t channels = input.size(-2);
    const int64_t length = input.size(-1);
    const int64_t outputs = weight.size(0);
    const int64_t local_channels = weight.size(1);
    const int64_t taps = weight.size(2);
    TORCH_CHECK(taps > 0 && outputs >= groups && outputs % groups == 0 &&
                channels % groups == 0 && channels / groups == local_channels, "Invalid grouped weight shape");
    TORCH_CHECK(!has_bias || (bias->device() == input.device() && bias->scalar_type() == input.scalar_type() &&
                bias->dim() == 1 && bias->size(0) == outputs), "Invalid bias");
    TORCH_CHECK(length > 0 && pad <= (INT64_MAX - length) / 2,
                "Invalid or overflowing padded input length");
    const __int128 span = static_cast<__int128>(length) + 2 * static_cast<__int128>(pad)
                        - static_cast<__int128>(spacing) * (taps - 1) - 1;
    TORCH_CHECK(span >= 0 && span / step < INT64_MAX, "Invalid convolution output length");
    const int64_t out_length = static_cast<int64_t>(span / step) + 1;
    c10::DeviceGuard guard(input.device());
    const int64_t out_channels = channels == 0 ? 0 : outputs;
    auto result = batched ? at::empty({batches, out_channels, out_length}, input.options())
                          : at::empty({out_channels, out_length}, input.options());
    const int64_t total = result.numel();
    const int32_t type = data_type(input.scalar_type());
    if (!total) return result;
    // A channel tile has room for eight input values and eight taps per channel.
    const bool fast = input.numel() <= UINT32_MAX && batched && type == BF16_DATA && groups == channels && outputs == channels &&
                      step == 1 && spacing == 1 && pad == 0 && taps <= length && length <= 8 &&
                      input.is_contiguous() && weight.is_contiguous() && (!has_bias || bias->is_contiguous()) &&
                      !input.is_neg() && !weight.is_neg() && (!has_bias || !bias->is_neg());
    const int64_t batch_stride = batched ? input.stride(0) : 0;
    const int64_t channel_stride = input.stride(-2);
    const int64_t time_stride = input.stride(-1);
    // Broadcast over complete vectors. Smaller channel tails use the grouped kernel.
    const bool dense = !fast && channels % 64 == 0 && batched && type == BF16_DATA && groups == channels &&
                       outputs == channels && channel_stride == 1 && time_stride == channels &&
                       step == 1 && spacing == 1 && taps <= 8 && weight.is_contiguous() &&
                       (!has_bias || bias->is_contiguous()) && !input.is_neg() &&
                       !weight.is_neg() && (!has_bias || !bias->is_neg());
    const int64_t tiles = fast ? batches * (1 + (channels - 1) / KANON_TUNE_TILE_C)
                        : dense ? batches * (1 + (channels - 1) / 64) * (1 + (out_length - 1) / 64)
                                : total;
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(48, tiles));
    const auto aligned = [](const at::Tensor& tensor) {
        return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31U) == 0;
    };
    const bool single = fast && channels % KANON_TUNE_TILE_C == 0 && tiles <= 48 &&
                        aligned(input) && aligned(weight) && aligned(result) &&
                        (!has_bias || aligned(*bias));
    const int64_t weight_outer = weight.stride(0);
    const int64_t weight_inner = weight.stride(1);
    const int64_t weight_tap = weight.stride(2);
    const int64_t bias_stride = has_bias ? bias->stride(0) : 0;
    const int32_t flags = int(has_bias) | (int(input.is_conj()) << 1) | (int(weight.is_conj()) << 2) |
                          (int(has_bias && bias->is_conj()) << 3) | (int(input.is_neg()) << 4) |
                          (int(weight.is_neg()) << 5) | (int(has_bias && bias->is_neg()) << 6);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "NPU stream setup failed");
    }
    const char* name = single ? "short_depthwise_single" : fast ? "short_depthwise"
                       : dense ? "channel_dense_depthwise" : "grouped_conv";
    at_npu::native::OpCommand::RunOpApiV2(name, [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        void* bias_ptr = has_bias ? bias->data_ptr() : weight.data_ptr();
        if (single) {
            return ACLRT_LAUNCH_KERNEL(short_depthwise_single)(blocks, stream, input.data_ptr(),
                weight.data_ptr(), bias_ptr, result.data_ptr(), static_cast<int32_t>(channels),
                static_cast<int32_t>(length), static_cast<int32_t>(taps), static_cast<int32_t>(has_bias));
        }
        if (fast) {
            return ACLRT_LAUNCH_KERNEL(short_depthwise)(blocks, stream, input.data_ptr(), weight.data_ptr(),
                bias_ptr, result.data_ptr(), tiles, channels, static_cast<int32_t>(length),
                static_cast<int32_t>(taps), static_cast<int32_t>(has_bias));
        }
        if (dense) {
            return ACLRT_LAUNCH_KERNEL(channel_dense_depthwise)(blocks, stream, input.data_ptr(),
                weight.data_ptr(), bias_ptr, result.data_ptr(), tiles, channels, length, out_length,
                batch_stride, pad, static_cast<int32_t>(taps), static_cast<int32_t>(has_bias));
        }
        return ACLRT_LAUNCH_KERNEL(grouped_conv)(blocks, stream, input.data_ptr(), weight.data_ptr(),
            bias_ptr, result.data_ptr(), total, outputs, out_length, length, local_channels, outputs / groups,
            taps, step, pad, spacing, batch_stride, channel_stride, time_stride, weight_outer, weight_inner,
            weight_tap, bias_stride, type, flags);
    });
    return result;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    namespace py = pybind11;
    module.def("run", &run, py::arg("input"), py::arg("weight"), py::arg("bias") = py::none(),
               py::arg("stride") = 1, py::arg("padding") = 0, py::arg("dilation") = 1, py::arg("groups") = 1);
}
