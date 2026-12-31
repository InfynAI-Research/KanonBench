#include <Python.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

extern "C" void launch_zero(void*, uint32_t, uint32_t, uint32_t, void*);

static PyObject* fill(PyObject*, PyObject* args, PyObject* kwargs) {
    try {
        static torch::PythonArgParser parser({
            "fill(Tensor input, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None)"
        });
        torch::ParsedArgs<6> parsed;
        auto options = parser.parse(args, kwargs, parsed);
        auto out = at::empty_like(options.tensor(0), options.scalartypeOptional(1),
                                  options.layoutOptional(2), options.deviceOptional(3),
                                  options.toBoolOptional(4), options.memoryformatOptional(5));
        const auto count = out.numel();
        if (out.scalar_type() != at::kFloat || out.device().type() != c10::DeviceType::PrivateUse1 || count > UINT32_MAX) {
            PyErr_SetString(PyExc_ValueError, "expected an NPU float32 output with a 32-bit element count");
            return nullptr;
        }
        if (count) {
            constexpr uint32_t grain = 8192;
            const uint32_t wanted = 1 + (count - 1) / grain;
            const uint32_t blocks = wanted < 48 ? wanted : 48;
            const uint32_t span = (((count - 1) / blocks) + 8) & ~7U;
            auto stream = c10_npu::getCurrentNPUStream(out.get_device()).stream();
            launch_zero(out.data_ptr(), static_cast<uint32_t>(count), blocks, span, stream);
        }
        return THPVariable_Wrap(out);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

static PyMethodDef methods[] = {{"fill", reinterpret_cast<PyCFunction>(fill), METH_VARARGS | METH_KEYWORDS, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
