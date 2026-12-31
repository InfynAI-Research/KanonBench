#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <ATen/ops/empty.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <limits>

extern "C" void launch_product(void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

static PyObject* run(PyObject*, PyObject* const* args, Py_ssize_t count) {
    HANDLE_TH_ERRORS
    TORCH_CHECK(count == 2 && THPVariable_Check(args[0]) && THPVariable_Check(args[1]), "expected two tensors");
    const auto& left = THPVariable_Unpack(args[0]);
    const auto& right = THPVariable_Unpack(args[1]);
    TORCH_CHECK(left.device().type() == c10::DeviceType::PrivateUse1 && left.device() == right.device() && left.scalar_type() == at::kFloat && right.scalar_type() == at::kFloat, "expected FP32 operands on one NPU");
    TORCH_CHECK(left.dim() >= 2 && left.dim() == right.dim() && left.sizes().slice(0,left.dim()-2) == right.sizes().slice(0,right.dim()-2), "unsupported batch shape");
    auto rows = left.size(-2), depth = left.size(-1), cols = right.size(-1);
    TORCH_CHECK(rows > 0 && depth > 0 && cols > 0 && cols % 64 == 0 && right.size(-2) == depth, "unsupported panel shape");
    bool trans_a = left.stride(-2) == 1, trans_b = right.stride(-2) == 1;
    TORCH_CHECK(!(trans_a && trans_b) && left.stride(-2) == (trans_a ? 1 : depth) && left.stride(-1) == (trans_a ? rows : 1) && right.stride(-2) == (trans_b ? 1 : cols) && right.stride(-1) == (trans_b ? depth : 1), "unsupported panel strides");
    auto batch = left.numel() / rows / depth;
    auto pitch = batch > 1 ? left.stride(-3) : rows * depth;
    int64_t inner = 1;
    for (auto axis = left.dim()-3; axis >= 0; --axis) {
        TORCH_CHECK(left.size(axis) == 1 || (left.stride(axis) == inner*pitch && right.stride(axis) == inner*depth*cols), "unsupported batch strides");
        inner *= left.size(axis);
    }
    constexpr int64_t limit = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(batch > 0 && pitch >= rows*depth && pitch <= limit && batch <= limit/pitch && right.numel() <= limit && batch*rows <= limit/cols, "unsupported address range");
    c10::DeviceGuard guard(left.device());
    auto shape = left.sizes().vec();
    shape.back() = cols;
    auto output = at::empty(shape, left.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    c10_npu::check_enqueue_need_use(stream);
    at_npu::native::OpCommand::RunOpApiV2("KanonPanelGemm", [left, right, output, stream, batch, pitch, rows, depth, cols, trans_a, trans_b]() -> aclError {
        if (c10_npu::check_dequeue_need_use(stream)) {
            aclError status = aclrtUseStreamResInCurrentThread(stream);
            if (status != ACL_SUCCESS) return status;
        }
        launch_product(stream, static_cast<uint8_t*>(left.data_ptr()),
                       static_cast<uint8_t*>(right.data_ptr()),
                       static_cast<uint8_t*>(output.data_ptr()),
                       batch, pitch, rows, depth, cols, trans_a, trans_b);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    });
    return THPVariable_Wrap(output);
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {{"run", reinterpret_cast<PyCFunction>(run), METH_FASTCALL, nullptr}, {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
