#include <algorithm>
#include <Python.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>

extern "C" uint32_t aclrtlaunch_cached_root(uint32_t, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_rsqrt_tiny(uint32_t, void*, void*, void*, uint32_t);
extern "C" uint32_t aclrtlaunch_rsqrt_tiles(uint32_t, void*, void*, void*, uint32_t);

static PyObject* candidate(PyObject*, PyObject* arg) {
    HANDLE_TH_ERRORS
    TORCH_CHECK_TYPE(THPVariable_Check(arg), "expected tensor");
    const auto input = THPVariable_Unpack(arg);
    const auto count = input.numel();
    TORCH_CHECK_VALUE(input.scalar_type() == at::kFloat && input.device().is_privateuseone() &&
                      input.is_contiguous() && !input.is_neg() && count <= UINT32_MAX,
                      "expected nonempty contiguous FP32 on NPU");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty_like(input);
    if (!count) return THPVariable_Wrap(output);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS, "stream setup failed");
    const uint32_t size = static_cast<uint32_t>(count);
    const uint32_t grid = std::min<int64_t>(56, (count + 2047) / 2048);
    at_npu::native::OpCommand::RunOpApiV2("rsqrt_dma", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        if (size == 1)
            return aclrtlaunch_cached_root(1, stream, input.data_ptr(), output.data_ptr());
        if (size <= 2048)
            return aclrtlaunch_rsqrt_tiny(1, stream, input.data_ptr(), output.data_ptr(), size);
        return aclrtlaunch_rsqrt_tiles(grid, stream, input.data_ptr(), output.data_ptr(), size);
    });
    return THPVariable_Wrap(output);
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {{"candidate", candidate, METH_O, nullptr}, {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
