#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_linear_decode.h"
#include "aclrtlaunch_deep_rows.h"
#include "aclrtlaunch_row_stream.h"
#include "aclrtlaunch_single_row.h"
#include "aclrtlaunch_linear_prefill.h"
#include "aclrtlaunch_linear_generic.h"

namespace {
using Tensor = at::Tensor;

template <typename Launch>
void enqueue(const char* name, aclrtStream stream, Launch launch) {
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch();
    });
}

Tensor linear(Tensor input, Tensor weight, std::optional<Tensor> bias) {
    c10::DeviceGuard guard(input.device());
    TORCH_CHECK(input.dim() >= 1 && (weight.dim() == 1 || weight.dim() == 2),
                "linear expects an input with a feature axis and a vector or matrix weight");
    TORCH_CHECK(input.device() == weight.device() && input.scalar_type() == weight.scalar_type(),
                "input and weight must have matching devices and dtypes");
    int64_t width = input.size(-1);
    TORCH_CHECK(width == weight.size(-1), "incompatible input and weight dimensions");
    bool matrix = weight.dim() == 2;
    int64_t columns = matrix ? weight.size(0) : 1;
    auto shape = input.sizes().vec();
    shape.pop_back();
    int64_t rows = 1;
    for (auto extent : shape) rows *= extent;
    if (matrix) shape.push_back(columns);
    int64_t rank = shape.size();
    if (bias) {
        TORCH_CHECK(bias->device() == input.device() && bias->scalar_type() == input.scalar_type(),
                    "bias must match input device and dtype");
        TORCH_CHECK(bias->dim() <= rank, "bias rank exceeds output rank");
        for (int64_t axis = 0; axis < bias->dim(); ++axis) {
            TORCH_CHECK(bias->size(axis) == 1 || bias->size(axis) == shape[rank - bias->dim() + axis],
                        "bias cannot broadcast to linear output");
        }
    }
    auto output = at::empty(shape, input.options());
    if (!rows || !columns) return output;
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    bool dense = !bias && matrix && width > 0 && width % 16 == 0 &&
                 input.scalar_type() == at::kBFloat16 && input.is_contiguous() && weight.is_contiguous() &&
                 ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
                   reinterpret_cast<uintptr_t>(weight.data_ptr())) & 31) == 0;

    // With many outputs, stream eight complete rows per AIV transfer
    // when double buffering fits in UB and the Cube path would
    // require a partial K panel or the activation fits in 8 KiB.
    constexpr uint32_t stripeCores = 44;
    constexpr uint32_t maxStride = 5760;
    if (dense && rows == 1 && width % 64 == 0 && width <= maxStride &&
        (width <= 4096 || width % 1024 != 0) && columns % 16 == 0 &&
        columns > 28 * 256 && columns <= stripeCores * 1024) {
        const uint32_t groups = columns / 16;
        const uint32_t active = std::min<uint32_t>(groups,stripeCores);
        const uint32_t quota = groups / active, extra = groups % active;
        enqueue("row_stream", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(row_stream)(active, stream, input.data_ptr(),
                weight.data_ptr(), output.data_ptr(), width, quota, extra);
        });
        return output;
    }
    // Keep long reductions on the vector engine. Use compact M=1 Cube
    // only for K aligned to a complete L0A transfer unit and a full output block.
    if (dense && rows == 1 && columns % 16 == 0 && columns <= UINT32_MAX &&
        width % 256 == 0 && width <= 8192) {
        const uint32_t groups = columns / 16;
        // For narrow stripes use the fewest cores with the same maximum
        // number of aligned 16-column groups as all 28 Cube cores.
        const uint32_t maxGroups = (groups+27)/28;
        const uint32_t lanes = maxGroups <= 16 ? (groups+maxGroups-1)/maxGroups : 28;
        const uint32_t quota = groups / lanes, extra = groups % lanes;
        enqueue("single_row", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(single_row)(lanes, stream, input.data_ptr(),
                weight.data_ptr(), output.data_ptr(), columns, width, quota, extra);
        });
        return output;
    }
    if (dense && rows == 1 && width > 8192 && width <= 32768 && width % 64 == 0 &&
        columns % 16 == 0 && columns <= 56 * 512) {
        const uint32_t groups = columns / 8;
        const uint32_t blocks = std::min<uint32_t>(groups,56);
        const uint32_t quota = groups/blocks, tail = groups%blocks;
        const uint32_t panels = (width+2752-1)/2752;
        const uint32_t tile = (width / 64 + panels - 1) / panels * 64;
        enqueue("deep_rows",stream,[=]() {
            return ACLRT_LAUNCH_KERNEL(deep_rows)(blocks,stream,input.data_ptr(),weight.data_ptr(),
                output.data_ptr(),width,quota,tail,tile,panels);
        });
        return output;
    }
    // Use tiled Cube GEMV when the reduction cannot use the cached
    // 64-lane vector path and enough output tiles fill the Cube cores.
    if (dense && rows == 1 && columns % 16 == 0 && columns <= UINT32_MAX &&
        width <= UINT32_MAX / sizeof(at::BFloat16) &&
        (width > 32768 || width % 64 != 0) && (columns + 127) / 128 >= 28) {
        uint32_t blocks = std::min<int64_t>(28, (columns + 127) / 128);
        enqueue("linear_prefill", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(linear_prefill)(blocks, stream, input.data_ptr(), weight.data_ptr(),
                                                        output.data_ptr(), rows, columns, width);
        });
        return output;
    }
    if (dense && rows == 1) {
        uint32_t blocks = std::min<int64_t>(56, (columns + 15) / 16);
        enqueue("linear_decode", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(linear_decode)(blocks, stream, input.data_ptr(), weight.data_ptr(),
                                                       output.data_ptr(), columns, width);
        });
        return output;
    }
    if (dense && rows > 1 && columns % 16 == 0 && columns <= UINT32_MAX) {
        uint32_t blocks = std::min<int64_t>(28, ((rows + 255) / 256) * ((columns + 255) / 256));
        enqueue("linear_prefill", stream, [=]() {
            return ACLRT_LAUNCH_KERNEL(linear_prefill)(blocks, stream, input.data_ptr(), weight.data_ptr(),
                                                        output.data_ptr(), rows, columns, width);
        });
        return output;
    }
    int32_t dtype;
    switch (input.scalar_type()) {
        case at::kBFloat16: dtype = 0; break;
        case at::kHalf: dtype = 1; break;
        case at::kFloat: dtype = 2; break;
        case at::kDouble: dtype = 3; break;
        case at::kByte: dtype = 4; break;
        case at::kChar: dtype = 5; break;
        case at::kShort: dtype = 6; break;
        case at::kInt: dtype = 7; break;
        case at::kLong: dtype = 8; break;
        default: TORCH_CHECK(false, "unsupported linear dtype");
    }
    std::vector<int64_t> meta{input.stride(-1), weight.stride(-1), matrix ? weight.stride(0) : 0};
    for (int64_t axis = 0; axis < rank; ++axis) {
        int64_t biasAxis = bias ? axis + bias->dim() - rank : -1;
        meta.push_back(shape[axis]);
        meta.push_back(axis < input.dim() - 1 ? input.stride(axis) : 0);
        meta.push_back(biasAxis >= 0 && bias->size(biasAxis) != 1 ? bias->stride(biasAxis) : 0);
    }
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    int64_t elements = output.numel();
    uint32_t blocks = std::min<int64_t>(56, (elements + 31) / 32);
    enqueue("linear_generic", stream, [=]() {
        return ACLRT_LAUNCH_KERNEL(linear_generic)(blocks, stream, input.data_ptr(), weight.data_ptr(),
            bias ? bias->data_ptr() : nullptr, output.data_ptr(), metadata.data_ptr(),
            elements, columns, width, rank, dtype);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("linear", &linear, pybind11::arg("input"), pybind11::arg("weight"),
               pybind11::arg("bias") = pybind11::none());
}
