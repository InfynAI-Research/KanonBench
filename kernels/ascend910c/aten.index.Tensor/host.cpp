#include "launch.h"
#include "tuning.h"
#include "aclrtlaunch_gather_slices.h"
#include "aclrtlaunch_gather_rows.h"

static bool aligned(const at::Tensor& tensor) {
    return (reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 31) == 0;
}

at::Tensor run(at::Tensor source, const Indices& indices) {
    c10::DeviceGuard guard(source.device());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (indices.size() == 1 && indices.front().has_value() && source.dim() > 0 && source.is_contiguous()) {
        const auto index = *indices.front();
        if (index.device() == source.device() && index.is_contiguous() &&
            (index.scalar_type() == at::kLong || index.scalar_type() == at::kInt)) {
            auto shape = index.sizes().vec();
            shape.insert(shape.end(), source.sizes().begin() + 1, source.sizes().end());
            auto output = at::empty(shape, source.options());
            if (output.numel() == 0) return output;
            const int64_t extent = source.size(0);
            TORCH_CHECK_INDEX(extent > 0, "cannot index an empty dimension");
            const int64_t rows = index.numel();
            const int64_t length = source.numel() / extent;
            const int64_t rowBytes = length * source.element_size();
            const int64_t indexBytes = index.element_size();
            if (source.scalar_type() == at::kBFloat16 && index.scalar_type() == at::kLong &&
                index.dim() == 1 && rowBytes >= KANON_TUNE_TILE_BYTES && rowBytes % 32 == 0 &&
                aligned(source) && aligned(index) && aligned(output)) {
                const int64_t tiles = rows * ((rowBytes - 1) / KANON_TUNE_TILE_BYTES + 1);
                const uint32_t blocks = std::min<int64_t>(tiles, KANON_TUNE_CORES);
                enqueueKernel("gather_slices", stream, [=]() {
                    return ACLRT_LAUNCH_KERNEL(gather_slices)(blocks, stream, source.data_ptr(),
                        index.data_ptr(), output.data_ptr(), extent, rows, length);
                });
            } else {
                const int64_t tiles = rows * ((rowBytes - 1) / 32768 + 1);
                const uint32_t blocks = std::min<int64_t>(tiles, 48);
                enqueueKernel("gather_rows", stream, [=]() {
                    return ACLRT_LAUNCH_KERNEL(gather_rows)(blocks, stream, source.data_ptr(),
                        index.data_ptr(), output.data_ptr(), extent, rows, rowBytes, indexBytes);
                });
            }
            return output;
        }
    }
    return advancedIndex(source, indices, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("indices"));
}
