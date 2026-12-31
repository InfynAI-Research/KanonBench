#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_panel_solve.h"
#include "aclrtlaunch_general_solve.h"
#include "panel.h"
#include "double_args.h"

extern "C" unsigned int double_solve(unsigned int, void *, void *, void *, size_t);

using at::Tensor;

template<class Launch>
static void enqueue(const char *name, Launch launch) {
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2(name, [stream, launch]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return launch(stream);
    });
}

static Tensor run(Tensor matrix, Tensor rhs, bool upper, bool left, bool unit) {
    TORCH_CHECK(matrix.device() == rhs.device() && matrix.scalar_type() == rhs.scalar_type());
    TORCH_CHECK(matrix.dim() >= 2 && rhs.dim() >= 2);
    c10::DeviceGuard guard(matrix.device());
    auto order = matrix.size(-1), columns = rhs.size(left ? -1 : -2);
    TORCH_CHECK(matrix.size(-2) == order && rhs.size(left ? -2 : -1) == order);
    auto dtype = matrix.scalar_type();
    if (left && !upper && unit && dtype == at::kFloat && order > 0 && order <= maxOrder &&
        order % 8 == 0 && columns > 0 && columns % 8 == 0 && !matrix.is_neg() && !rhs.is_neg() &&
        matrix.is_contiguous() && rhs.is_contiguous() &&
        matrix.sizes().slice(0, matrix.dim()-2) == rhs.sizes().slice(0, rhs.dim()-2) &&
        ((uintptr_t(matrix.data_ptr()) | uintptr_t(rhs.data_ptr())) & 31) == 0) {
        auto output = at::empty(rhs.sizes(), rhs.options());
        if (!output.numel()) return output;
        auto batches = matrix.numel() / order / order;
        auto blocks = std::min<int64_t>(56, batches * ((columns-1)/panelWidth+1));
        enqueue("panel_solve", [=](aclrtStream stream) {
            return ACLRT_LAUNCH_KERNEL(panel_solve)(blocks, stream, matrix.data_ptr(), rhs.data_ptr(),
                                                    output.data_ptr(), order, columns, batches);
        });
        return output;
    }

    int64_t kind;
    switch (dtype) {
        case at::kFloat: kind = 0; break;
        case at::kDouble: kind = 1; break;
        case at::kComplexFloat: kind = 2; break;
        case at::kComplexDouble: kind = 3; break;
        case at::kHalf: kind = 4; break;
        case at::kBFloat16: kind = 5; break;
        default: TORCH_CHECK(false, "Expected floating or complex triangular system");
    }
    int64_t rank = std::max(matrix.dim(), rhs.dim()) - 2;
    std::vector<int64_t> shape(rank), meta;
    for (int64_t axis = rank-1; axis >= 0; --axis) {
        int64_t dim = axis - rank - 2;
        auto sizeA = dim < -matrix.dim() ? 1 : matrix.size(dim);
        auto sizeB = dim < -rhs.dim() ? 1 : rhs.size(dim);
        TORCH_CHECK(sizeA == sizeB || sizeA == 1 || sizeB == 1, "Incompatible batch shapes");
        shape[axis] = sizeA == 1 ? sizeB : sizeA;
        meta.insert(meta.end(), {shape[axis], sizeA == 1 ? 0 : matrix.stride(dim),
                                 sizeB == 1 ? 0 : rhs.stride(dim)});
    }
    shape.insert(shape.end(), {order, columns});
    auto output = at::empty(shape, rhs.options());
    if (!left) output = output.transpose(-1, -2);
    if (!output.numel()) return output;
    auto batches = output.numel() / order / columns;
    int row = left ? -2 : -1, col = left ? -1 : -2;
    auto rowA = matrix.stride(row), colA = matrix.stride(col);
    auto rowB = rhs.stride(row), colB = rhs.stride(col);
    int64_t flags = (upper != !left) | (unit << 1) | (matrix.is_conj() << 2) |
                    (rhs.is_conj() << 3) | (matrix.is_neg() << 4) | (rhs.is_neg() << 5);
    auto metadata = rank ? at::tensor(at::ArrayRef<int64_t>(meta), matrix.options().dtype(at::kLong)) : Tensor();
    if (kind == 1 || kind == 3) {
        enqueue("double_solve", [=](aclrtStream stream) {
            DoubleArgs args{matrix.data_ptr(), rhs.data_ptr(), output.data_ptr(),
                            rank ? metadata.data_ptr<int64_t>() : nullptr, rank, order, columns,
                            batches, rowA, colA, rowB, colB, flags, kind};
            return double_solve(1, nullptr, stream, &args, sizeof(args));
        });
        return output;
    }
    auto blocks = std::min<int64_t>(56, batches * ((columns - 1) / 128 + 1));
    if (kind != 0 && (columns * rhs.element_size()) % 64) blocks = 1;
    enqueue("general_solve", [=](aclrtStream stream) {
        return ACLRT_LAUNCH_KERNEL(general_solve)(blocks, stream, matrix.data_ptr(), rhs.data_ptr(),
            output.data_ptr(), rank ? metadata.data_ptr() : nullptr, rank, order, columns, batches,
            rowA, colA, rowB, colB, flags, kind);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("run", &run, pybind11::arg("self"), pybind11::arg("B"), pybind11::arg("upper"),
               pybind11::arg("left") = true, pybind11::arg("unitriangular") = false);
}
