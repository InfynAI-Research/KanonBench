#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_linear_decode.h"
#include "aclrtlaunch_linear_dense.h"
#include "aclrtlaunch_linear_dense_fp32.h"
#include "aclrtlaunch_linear_bias.h"
#include "aclrtlaunch_linear_general.h"
#include "tiles.h"

static bool aligned(const at::Tensor& tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0;
}

static at::Tensor run(at::Tensor input, at::Tensor weight,
                      std::optional<at::Tensor> biasArg) {
    c10::DeviceGuard guard(input.device());
    TORCH_CHECK(input.dim() >= 1 && (weight.dim() == 1 || weight.dim() == 2),
                "linear expects input rank >= 1 and weight rank 1 or 2");
    TORCH_CHECK(input.device() == weight.device() && input.scalar_type() == weight.scalar_type(),
                "linear operands must share dtype and device");
    const bool vectorWeight = weight.dim() == 1;
    const int64_t depth = input.size(-1);
    const int64_t cols = vectorWeight ? 1 : weight.size(0);
    TORCH_CHECK(weight.size(-1) == depth, "incompatible contraction dimensions");
    auto bias = biasArg.value_or(at::Tensor());
    const bool hasBias = bias.defined();
    auto shape = input.sizes().vec();
    shape.pop_back();
    if (!vectorWeight) shape.push_back(cols);
    const int64_t rank = shape.size();
    if (hasBias) {
        TORCH_CHECK(bias.device() == input.device() && bias.scalar_type() == input.scalar_type(),
                    "bias must share input dtype and device");
        TORCH_CHECK(bias.dim() <= rank, "invalid bias rank");
        for (int64_t axis = 0; axis < bias.dim(); ++axis) {
            TORCH_CHECK(bias.size(axis) == 1 || bias.size(axis) == shape[rank - bias.dim() + axis],
                        "bias is not broadcastable to linear output");
        }
    }
    auto output = at::empty(shape, input.options());
    const int64_t total = output.numel();
    if (total == 0) return output;
    const int64_t rows = total / cols;
    const bool cube = !vectorWeight && input.scalar_type() == at::kBFloat16 &&
        depth > 0 && depth <= 65535 && depth % 16 == 0 && cols % 16 == 0 &&
        cols <= UINT32_MAX && input.is_contiguous() && weight.is_contiguous() &&
        aligned(input) && aligned(weight) &&
        (!hasBias || (rows > 1 && bias.dim() == 1 && bias.size(0) == cols &&
                      bias.is_contiguous() && aligned(bias)));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    if (cube) {
        const bool decode = rows == 1;
        const bool compact = decode && depth <= LinearGemv::maxDepth &&
            depth % LinearGemv::vectorBlock == 0 && cols % LinearGemv::columns == 0;
        const int64_t tileN = compact ? LinearGemv::columns : decode ? KANON_TUNE_TILE_N : 128;
        const int64_t tiles = ((rows + 127) / 128) * ((cols + tileN - 1) / tileN);
        const uint32_t blocks = std::min<int64_t>(24, tiles);
        auto result = hasBias ? at::empty(shape, input.options().dtype(at::kFloat)) : output;
        at_npu::native::OpCommand::RunOpApiV2("linear_cube", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
            }
            if (decode) {
                return ACLRT_LAUNCH_KERNEL(linear_decode)(blocks, stream, input.data_ptr(),
                    weight.data_ptr(), output.data_ptr(), rows, cols, depth);
            }
            if (!hasBias) {
                return ACLRT_LAUNCH_KERNEL(linear_dense)(blocks, stream, input.data_ptr(),
                    weight.data_ptr(), output.data_ptr(), rows, cols, depth);
            }
            auto status = ACLRT_LAUNCH_KERNEL(linear_dense_fp32)(blocks, stream, input.data_ptr(),
                weight.data_ptr(), result.data_ptr(), rows, cols, depth);
            if (status != ACL_SUCCESS) return status;
            return ACLRT_LAUNCH_KERNEL(linear_bias)(std::min<int64_t>(48, rows), stream,
                result.data_ptr(), bias.data_ptr(), output.data_ptr(), rows, cols);
        });
        return output;
    }
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kFloat || dtype == at::kBFloat16 ||
                dtype == at::kComplexHalf || dtype == at::kComplexFloat ||
                at::isIntegralType(dtype, false) && dtype <= at::kLong,
                "No native AscendC linear arithmetic available for ", dtype);
    std::vector<int64_t> meta = {rank, depth, input.stride(-1), weight.stride(-1),
        vectorWeight ? 0 : weight.stride(0), hasBias, static_cast<int64_t>(input.scalar_type()),
        input.is_conj(), weight.is_conj(), hasBias && bias.is_conj()};
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t biasAxis = hasBias ? axis + bias.dim() - rank : -1;
        meta.push_back(shape[axis]);
        meta.push_back(axis < input.dim() - 1 ? input.stride(axis) : 0);
        meta.push_back(biasAxis >= 0 && bias.size(biasAxis) != 1 ? bias.stride(biasAxis) : 0);
    }
    auto metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    const uint32_t blocks = std::min<int64_t>(48, (total + 31) / 32);
    at_npu::native::OpCommand::RunOpApiV2("linear_general", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        }
        return ACLRT_LAUNCH_KERNEL(linear_general)(blocks, stream, input.data_ptr(),
            weight.data_ptr(), hasBias ? bias.data_ptr() : output.data_ptr(), output.data_ptr(),
            metadata.data_ptr(), total, cols);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("input"), pybind11::arg("weight"),
               pybind11::arg("bias") = pybind11::none());
}
