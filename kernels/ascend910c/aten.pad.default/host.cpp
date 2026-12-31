#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/TypeCast.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <optional>
#include "aclrtlaunch_pad_dense.h"
#include "aclrtlaunch_pad_permuted.h"
#include "aclrtlaunch_pad_strided.h"
#include "aclrtlaunch_pad_general.h"
#include "tuning.h"

namespace {
using Shape = std::vector<int64_t>;
using Fill = std::array<uint64_t, 2>;

template <typename Scalar>
Fill encode(double value) {
    const Scalar converted = c10::checked_convert<Scalar>(value, "padding value");
    Fill bits{};
    static_assert(sizeof(Scalar) <= sizeof(bits));
    std::memcpy(bits.data(), &converted, sizeof(converted));
    return bits;
}

Fill encodeFill(at::ScalarType dtype, double value) {
    if (value == 0 && !std::signbit(value)) return {};
    switch (dtype) {
#define PAD_TYPE(type, name) case at::ScalarType::name: return encode<type>(value);
        AT_FORALL_SCALAR_TYPES_WITH_COMPLEX(PAD_TYPE)
#undef PAD_TYPE
        case at::ScalarType::UInt16: return encode<uint16_t>(value);
        case at::ScalarType::UInt32: return encode<uint32_t>(value);
        case at::ScalarType::UInt64: return encode<uint64_t>(value);
        default: TORCH_CHECK(false, "Unsupported padding dtype ", dtype);
    }
}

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

uint32_t blocks(int64_t tasks, int64_t limit = 48) {
    return static_cast<uint32_t>(std::min(tasks, limit));
}

bool collapsible(const at::Tensor& input, int64_t begin, int64_t end, int64_t stride) {
    for (int64_t axis = end; axis-- > begin;) {
        if (input.size(axis) > 1 && input.stride(axis) != stride) return false;
        stride *= input.size(axis);
    }
    return true;
}

at::Tensor run(at::Tensor input, Shape pad, const std::string& mode, std::optional<double> value) {
    c10::DeviceGuard guard(input.device());
    const int64_t rank = input.dim();
    const int64_t pairs = pad.size() / 2;
    TORCH_CHECK(pad.size() % 2 == 0 && pairs <= rank, "Invalid padding length");
    const uint32_t kind = mode == "constant" ? 0 : mode == "reflect" ? 1 :
                          mode == "replicate" ? 2 : mode == "circular" ? 3 : 4;
    TORCH_CHECK(kind < 4, "Unknown padding mode");
    const double scalar = value.value_or(0.0);
    if (kind != 0) {
        TORCH_CHECK(scalar == 0 && pairs >= 1 && pairs <= 3 &&
                    (rank == pairs + 1 || rank == pairs + 2), "Invalid nonconstant padding");
        if (kind != 3) TORCH_CHECK(input.size(rank - pairs - 1) > 0, "Empty channel dimension");
    }
    Shape shape = input.sizes().vec();
    int64_t singleAxis = -1;
    bool positive = false;
    bool suffix = kind == 0 && scalar == 0 && !std::signbit(scalar) &&
                  input.scalar_type() == at::kFloat && input.numel() > 0;
    for (int64_t pair = 0; pair < pairs; ++pair) {
        const int64_t axis = rank - pair - 1;
        const int64_t size = shape[axis];
        const int64_t left = pad[2 * pair], right = pad[2 * pair + 1];
        const __int128 extent = static_cast<__int128>(size) + left + right;
        TORCH_CHECK(extent >= 0 && extent <= INT64_MAX, "Invalid padded extent");
        if (kind == 0 || kind == 3) {
            TORCH_CHECK(static_cast<__int128>(size) + std::min<int64_t>(left, 0) +
                        std::min<int64_t>(right, 0) >= 0, "Invalid crop");
        }
        if (kind == 1 || kind == 2) TORCH_CHECK(size > 0, "Empty spatial dimension");
        if (kind == 1) TORCH_CHECK(left < size && right < size, "Reflection exceeds input");
        if (kind == 3) {
            TORCH_CHECK(left <= size && right <= size, "Circular padding wraps more than once");
            TORCH_CHECK(!extent || size + std::min<int64_t>(left, 0) +
                        std::min<int64_t>(right, 0) > 0, "Empty circular source");
        }
        shape[axis] = static_cast<int64_t>(extent);
        positive |= left > 0 || right > 0;
        if (left || right) {
            suffix &= left == 0 && right > 0 && singleAxis < 0;
            singleAxis = axis;
        }
    }
    auto format = input.suggest_memory_format();
    if (kind == 3 || (kind != 0 && pairs == 1)) format = at::MemoryFormat::Contiguous;
    at::Tensor output;
    if (kind == 0 && !positive) {
        auto cropped = input;
        for (int64_t pair = 0; pair < pairs; ++pair) {
            const int64_t axis = rank - pair - 1;
            cropped = cropped.narrow(axis, -pad[2 * pair], shape[axis]);
        }
        output = at::empty_like(cropped, at::MemoryFormat::Preserve);
    } else {
        output = at::empty(shape, input.options(), format);
    }
    if (output.numel() == 0) return output;
    if (suffix && singleAxis >= 0 && output.is_contiguous()) {
        const int64_t columns = std::accumulate(shape.begin() + singleAxis + 1, shape.end(),
                                                int64_t{1}, std::multiplies<int64_t>());
        const int64_t rows = input.size(singleAxis), paddedRows = shape[singleAxis];
        const int64_t slabs = input.numel() / rows / columns;
        if (input.is_contiguous() && columns % 8 == 0 &&
            ((reinterpret_cast<uintptr_t>(input.data_ptr()) |
              reinterpret_cast<uintptr_t>(output.data_ptr())) & 31) == 0) {
            const int64_t payloadBytes = rows * columns * 4;
            const int64_t slabBytes = paddedRows * columns * 4;
            const auto cores = blocks(slabs * ((slabBytes - 1) / KANON_TUNE_TILE_BYTES + 1),
                                      KANON_TUNE_CORES);
            enqueue("pad_dense", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(pad_dense)(cores, stream, input.data_ptr(),
                    output.data_ptr(), slabs, payloadBytes, slabBytes);
            });
            return output;
        }
        if (singleAxis + 1 < rank && input.stride(singleAxis) == 1 &&
            rows <= UINT32_MAX / 4 && columns <= UINT32_MAX / 4 &&
            collapsible(input, singleAxis + 1, rank, rows) &&
            collapsible(input, 0, singleAxis, rows * columns)) {
            const auto cores = blocks(slabs * ((paddedRows + 31) / 32) * ((columns + 31) / 32));
            enqueue("pad_permuted", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(pad_permuted)(cores, stream, input.data_ptr(),
                    output.data_ptr(), slabs, rows, paddedRows, columns);
            });
            return output;
        }
    }
    if (kind == 0 && scalar == 0 && !std::signbit(scalar) && pairs == 1 &&
        input.scalar_type() == at::kFloat && input.numel() && output.is_contiguous() &&
        pad[0] >= 0 && pad[1] >= 0 && shape.back() <= 4096) {
        const int64_t rows = input.numel() / input.size(-1);
        int64_t rowStride = 0;
        for (int64_t axis = rank - 2; axis >= 0; --axis) {
            if (input.size(axis) > 1) {
                rowStride = input.stride(axis);
                break;
            }
        }
        if (collapsible(input, 0, rank - 1, rowStride)) {
            const int64_t elementStride = input.stride(-1);
            const uint32_t width = input.size(-1), paddedWidth = shape.back(), left = pad[0];
            enqueue("pad_strided", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(pad_strided)(blocks(rows), stream, input.data_ptr(),
                    output.data_ptr(), rows, rowStride, elementStride, width, paddedWidth, left);
            });
            return output;
        }
    }
    Shape order(rank);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int64_t first, int64_t second) {
        return output.stride(first) < output.stride(second);
    });
    Shape meta;
    for (auto axis : order) {
        const int64_t pair = rank - axis - 1;
        meta.insert(meta.end(), {shape[axis], input.size(axis), input.stride(axis),
                                 pair < pairs ? pad[2 * pair] : 0});
    }
    std::array<int64_t, 16> small{};
    at::Tensor metadata;
    if (rank <= 4) {
        std::copy(meta.begin(), meta.end(), small.begin());
    } else {
        metadata = at::tensor(at::ArrayRef<int64_t>(meta), input.options().dtype(at::kLong));
    }
    const Fill fill = kind == 0 && positive ? encodeFill(input.scalar_type(), scalar) : Fill{};
    const uint32_t bytes = input.element_size();
    TORCH_CHECK(bytes <= 16, "Unsupported element width");
    const int64_t elements = output.numel();
    const auto cores = blocks((elements - 1) / (4096 / bytes) + 1);
    enqueue("pad_general", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(pad_general)(cores, stream, input.data_ptr(), output.data_ptr(),
            metadata.defined() ? metadata.data_ptr() : nullptr, elements, static_cast<uint32_t>(rank),
            kind, bytes, fill[0], fill[1], small[0], small[1], small[2], small[3],
            small[4], small[5], small[6], small[7], small[8], small[9], small[10], small[11],
            small[12], small[13], small[14], small[15]);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("pad"),
               pybind11::arg("mode") = "constant", pybind11::arg("value") = pybind11::none());
}
