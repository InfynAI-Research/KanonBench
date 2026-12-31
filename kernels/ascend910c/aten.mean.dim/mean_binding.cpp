#include <ATen/ops/empty.h>
#include <acl/acl_rt.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <unordered_map>

extern "C" {
extern const unsigned char row_mean_image_begin[];
extern const unsigned char row_mean_image_end[];
}

namespace {

struct RowMeanKernel {
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle function = nullptr;
};

struct RowMeanArgs {
    void* input;
    void* output;
    uint32_t rows;
    uint32_t width;
    uint32_t tile;
    float scale;
    void* overflow_status;
};

static_assert(sizeof(RowMeanArgs) == 40);

aclError get_row_mean_kernel(c10::DeviceIndex device, aclrtFuncHandle& function) {
    static std::mutex mutex;
    static std::unordered_map<c10::DeviceIndex, RowMeanKernel> kernels;
    const std::lock_guard<std::mutex> lock(mutex);
    auto& kernel = kernels[device];
    if (kernel.function == nullptr) {
        aclrtBinaryLoadOption magic{};
        magic.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        magic.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
        aclrtBinaryLoadOptions options{&magic, 1};
        const auto size = reinterpret_cast<uintptr_t>(row_mean_image_end) -
                          reinterpret_cast<uintptr_t>(row_mean_image_begin);
        RowMeanKernel loaded;
        auto status = aclrtBinaryLoadFromData(row_mean_image_begin, size, &options, &loaded.binary);
        if (status != ACL_SUCCESS) {
            return status;
        }
        status = aclrtBinaryGetFunction(loaded.binary, "row_mean_0", &loaded.function);
        if (status != ACL_SUCCESS) {
            aclrtBinaryUnLoad(loaded.binary);
            return status;
        }
        kernel = loaded;
    }
    function = kernel.function;
    return ACL_SUCCESS;
}

bool is_last_axis(const pybind11::object& dim, int64_t rank) {
    if (rank == 0) {
        return false;
    }
    int64_t axis;
    if (PyLong_Check(dim.ptr())) {
        axis = dim.cast<int64_t>();
    } else {
        auto axes = pybind11::reinterpret_steal<pybind11::object>(
            PySequence_Fast(dim.ptr(), "expected an integer or iterable of integers"));
        if (!axes) {
            throw pybind11::error_already_set();
        }
        if (PySequence_Fast_GET_SIZE(axes.ptr()) != 1) {
            return false;
        }
        axis = pybind11::cast<int64_t>(
            pybind11::handle(PySequence_Fast_GET_ITEM(axes.ptr(), 0)));
    }
    return axis == -1 || axis == rank - 1;
}

at::Tensor mean_dim(const at::Tensor& source, const pybind11::object& dim,
                    bool keepdim, std::optional<at::ScalarType> dtype) {
    if (!is_last_axis(dim, source.dim()) || !keepdim ||
        (dtype && *dtype != at::kFloat) || source.scalar_type() != at::kFloat ||
        source.device().type() != c10::DeviceType::PrivateUse1 || !source.is_contiguous()) {
        throw pybind11::value_error(
            "expected contiguous NPU FP32 last-axis mean with keepdim");
    }

    auto output_shape = source.sizes().vec();
    const auto width = output_shape.back();
    if (width <= 0 || width > 5376 || width % 64 != 0) {
        throw pybind11::value_error("unsupported reduction width");
    }
    TORCH_CHECK(source.numel() <= std::numeric_limits<uint32_t>::max(),
                "input exceeds the row mean kernel's index range");
    const auto rows = static_cast<uint32_t>(source.numel() / width);
    output_shape.back() = 1;
    const c10_npu::NPUGuard device_guard(source.device());
    auto result = at::empty(output_shape, source.options());
    if (rows == 0) {
        return result;
    }

    const auto columns = static_cast<uint32_t>(width);
    const auto blocks = std::min<uint32_t>(48, rows);
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    c10_npu::check_enqueue_need_use(stream);
    at_npu::native::OpCommand::RunOpApiV2(
        "KanonRowMean", [source, result, stream, rows, columns, blocks]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                const aclError status = aclrtUseStreamResInCurrentThread(stream);
                if (status != ACL_SUCCESS) {
                    return status;
                }
            }
            aclrtFuncHandle function = nullptr;
            const aclError status = get_row_mean_kernel(source.device().index(), function);
            if (status != ACL_SUCCESS) {
                return status;
            }
            RowMeanArgs args{source.data_ptr(), result.data_ptr(), rows, columns, columns,
                             1.0f / static_cast<float>(columns), nullptr};
            return aclrtLaunchKernelWithHostArgs(
                function, blocks, stream, nullptr, &args, sizeof(args), nullptr, 0);
        });
    return result;
}

}

PYBIND11_MODULE(kanon_op, module) {
    namespace py = pybind11;
    module.def("mean_dim", &mean_dim, py::arg("self"), py::arg("dim"),
               py::arg("keepdim") = false, py::kw_only(), py::arg("dtype") = py::none());
}
