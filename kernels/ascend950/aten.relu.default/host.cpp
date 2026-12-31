#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "aclrtlaunch_relu_small.h"
#include "aclrtlaunch_relu_small_aligned.h"
#include "aclrtlaunch_relu_stream.h"
#include "aclrtlaunch_relu_fallback.h"
#include "relu_types.h"

namespace {
uint32_t TypeCode(at::ScalarType type)
{
    switch (type) {
        case at::kBFloat16: return ReluBF16;
        case at::kHalf: return ReluHalf;
        case at::kFloat: return ReluFloat;
        case at::kDouble: return ReluDouble;
        case at::kByte: return ReluByte;
        case at::kChar: return ReluChar;
        case at::kShort: return ReluShort;
        case at::kInt: return ReluInt;
        case at::kLong: return ReluLong;
        case at::ScalarType::UInt16: return ReluUInt16;
        case at::ScalarType::UInt32: return ReluUInt32;
        case at::ScalarType::UInt64: return ReluUInt64;
        default: TORCH_CHECK(false, "Unsupported ReLU dtype: ", type);
    }
}

template <typename Launch>
void Enqueue(const char* name, aclrtStream stream, Launch launch)
{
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

at::Tensor Run(at::Tensor input)
{
    c10::DeviceGuard guard(input.device());
    const auto dtype = input.scalar_type();
    const bool contiguous = input.is_contiguous();
    const int64_t total = input.numel();
    const bool denseBF16 = dtype == at::kBFloat16 && contiguous;
    auto output = at::empty_like(input);
    if (total == 0) return output;
    const uint32_t blocks = std::min<int64_t>(56, (total - 1) / 2048 + 1);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (denseBF16) {
        const bool small = total <= 16384;
        if (small && total % 128 == 0 &&
            reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 32 == 0) {
            const uint32_t count = static_cast<uint32_t>(total);
            Enqueue("relu_small_aligned", stream, [=]() -> int {
                return ACLRT_LAUNCH_KERNEL(relu_small_aligned)(
                    1, stream, input.data_ptr(), output.data_ptr(), count);
            });
            return output;
        }
        Enqueue(small ? "relu_small" : "relu_stream", stream, [=]() -> int {
            if (small) {
                return ACLRT_LAUNCH_KERNEL(relu_small)(blocks, stream, input.data_ptr(),
                                                       output.data_ptr(), total);
            }
            return ACLRT_LAUNCH_KERNEL(relu_stream)(blocks, stream, input.data_ptr(),
                                                    output.data_ptr(), total);
        });
        return output;
    }
    const uint32_t type = TypeCode(dtype);
    const uint32_t rank = contiguous ? 0 : input.dim();
    std::array<int64_t, 12> local{};
    at::Tensor metadata;
    std::vector<int64_t> meta(rank > 4 ? 3 * rank : 0);
    auto fields = rank > 4 ? meta.data() : local.data();
    for (uint32_t axis = 0; axis < rank; ++axis) {
        fields[3 * axis] = input.size(axis);
        fields[3 * axis + 1] = input.stride(axis);
        fields[3 * axis + 2] = output.stride(axis);
    }
    if (rank > 4) {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    Enqueue("relu_fallback", stream, [=]() -> int {
        return ACLRT_LAUNCH_KERNEL(relu_fallback)(
            rank ? 1U : blocks, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, total, type, rank,
            local[0], local[1], local[2], local[3], local[4], local[5],
            local[6], local[7], local[8], local[9], local[10], local[11]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("run", &Run, pybind11::arg("self"));
}
