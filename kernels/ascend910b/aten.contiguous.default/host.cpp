#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include "strided_copy.h"
#include "aclrtlaunch_broadcast_rows.h"
#include "aclrtlaunch_broadcast_single_row.h"
#include "aclrtlaunch_swap_dense_axes.h"
#include "aclrtlaunch_strided_materialize.h"

namespace {
constexpr uint32_t vectorCores = 40;
using Format = at::MemoryFormat;

uint32_t blocks(int64_t tasks)
{
    return static_cast<uint32_t>(std::min<int64_t>(vectorCores, tasks));
}

template <typename Launch>
void enqueue(const char* name, Launch launch)
{
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return launch(stream);
    });
}

// Axes are recorded from the fastest output index to the slowest.
// Only fold affine neighbours. In particular consecutive zero strides stay zero.
StridedCopyLayout describe(const at::Tensor& input, Format format)
{
    StridedCopyLayout m{};
    m.elements = input.numel();
    m.bytes = input.element_size();
    TORCH_CHECK(m.bytes && m.bytes <= 16 && m.elements <= INT64_MAX / m.bytes,
                "Invalid tensor byte extent");
    auto append = [&](int64_t axis) {
        const int64_t n = input.size(axis), step = input.stride(axis);
        if (n <= 1) return;
        TORCH_CHECK(step >= 0, "Negative storage stride is unsupported");
        if (m.rank && static_cast<__int128>(m.sizes[m.rank-1]) * m.strides[m.rank-1] == step) {
            m.sizes[m.rank-1] *= n;
        } else {
            TORCH_CHECK(m.rank < 64, "Tensor exceeds supported rank");
            m.sizes[m.rank] = n;
            m.strides[m.rank++] = step;
        }
    };
    if (format == Format::Contiguous) {
        for (int64_t axis = input.dim(); axis-- > 0;) append(axis);
    } else {
        append(1);
        for (int64_t axis = input.dim(); axis-- > 2;) append(axis);
        append(0);
    }
    // Logical views must be materialized into normal destination storage.
    const bool complexValue = input.is_complex();
    const bool negate = input.is_neg();
    if (complexValue || input.is_floating_point()) {
        const uint32_t component = complexValue ? m.bytes / 2 : m.bytes;
        if (negate) m.signBits |= 1u << (component - 1);
        if (complexValue && negate != input.is_conj()) m.signBits |= 1u << (m.bytes - 1);
    } else if (negate) {
        TORCH_CHECK(input.scalar_type() != at::kBool, "Boolean negation is unsupported");
        m.integerNegate = 1;
    }
    return m;
}

bool fastTransfer(const at::Tensor& input, const at::Tensor& output, const StridedCopyLayout& m)
{
    // Work in raw halfwords for every aligned row, independent of the scalar type.
    if (m.signBits || m.integerNegate || m.rank < 2 || m.rank > 4 || m.strides[0] != 1 ||
        reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 ||
        reinterpret_cast<uintptr_t>(output.data_ptr()) % 32) return false;
    const int64_t rowBytes = m.sizes[0] * m.bytes;
    constexpr int64_t stageBytes = 64 * 1024;
    if (rowBytes % 32 || rowBytes > stageBytes) return false;
    const uint32_t width = static_cast<uint32_t>(rowBytes / 2);
    const int64_t columns = m.sizes[1];
    const int64_t sequence = m.rank > 2 ? m.sizes[2] : 1;
    const int64_t rows = m.elements / m.sizes[0] / columns;
    if (!m.strides[1] && columns <= stageBytes / rowBytes) {
        const int64_t inner = m.strides[2], outer = m.strides[3];
        if (inner > INT64_MAX / m.bytes || outer > INT64_MAX / m.bytes ||
            (inner * m.bytes) % 32 || (outer * m.bytes) % 32) return false;
        const int64_t pitch = inner * m.bytes / 2, batchPitch = outer * m.bytes / 2;
        const uint32_t repeats = static_cast<uint32_t>(columns);
        if (m.rank <= 3 && rows <= vectorCores) {
            enqueue("broadcast_single_row", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(broadcast_single_row)(static_cast<uint32_t>(rows),
                    stream, input.data_ptr(), output.data_ptr(), pitch, repeats, width);
            });
        } else {
            enqueue("broadcast_rows", [=](aclrtStream stream) {
                return ACLRT_LAUNCH_KERNEL(broadcast_rows)(blocks(rows), stream, input.data_ptr(),
                    output.data_ptr(), rows, sequence, batchPitch, pitch, repeats, width);
            });
        }
        return true;
    }
    // Source [..., column, row, run], output [..., row, column, run].
    if (m.rank < 3 || m.strides[2] != m.sizes[0] ||
        m.strides[1] != sequence * m.sizes[0] ||
        (m.rank > 3 && m.strides[3] != columns * sequence * m.sizes[0]) ||
        columns - 1 > UINT16_MAX / (rowBytes / 32)) return false;
    const uint32_t tileRows = static_cast<uint32_t>(
        std::min<int64_t>(sequence, std::min<int64_t>(4095, stageBytes / rowBytes)));
    const int64_t tiles = 1 + (sequence - 1) / tileRows;
    const int64_t tasks = m.elements / m.sizes[0] / sequence * tiles;
    enqueue("swap_dense_axes", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(swap_dense_axes)(blocks(tasks), stream, input.data_ptr(),
            output.data_ptr(), tasks, sequence, columns, width, tileRows, tiles);
    });
    return true;
}

at::Tensor run(const at::Tensor& input, Format format)
{
    TORCH_CHECK(input.layout() == at::kStrided && !input.is_quantized(), "Expected a strided tensor");
    if (input.is_contiguous(format)) return input;
    TORCH_CHECK(format == Format::Contiguous || (format == Format::ChannelsLast && input.dim() == 4) ||
                (format == Format::ChannelsLast3d && input.dim() == 5), "Invalid memory format for tensor rank");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options().memory_format(format));
    if (input.numel() == 0) return output;
    auto m = describe(input, format);
    if (fastTransfer(input, output, m)) return output;
    const int64_t tile = StridedTileBytes / m.bytes;
    const int64_t run = (m.strides[0] == 1 && !m.signBits && !m.integerNegate) ? m.sizes[0] : m.elements;
    const int64_t tasks = (m.elements / run) * (1 + (run - 1) / tile);
    enqueue("strided_materialize", [=](aclrtStream stream) mutable {
        return ACLRT_LAUNCH_KERNEL(strided_materialize)(blocks(tasks), stream,
            input.data_ptr(), output.data_ptr(), &m);
    });
    return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("run", &run, pybind11::arg("self"), pybind11::kw_only(),
               pybind11::arg("memory_format") = Format::Contiguous);
}
