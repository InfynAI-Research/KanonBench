#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/MemoryFormat.h>
#include <ATen/ops/empty.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>

extern "C" void launch_dtype(void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);


static PyObject* reject(const char* reason) {
    PyErr_SetString(PyExc_ValueError, reason);
    return nullptr;
}

static PyObject* run(PyObject*, PyObject* args, PyObject* kwargs) {
    try {
        static const char* names[] = {"self", "dtype", "non_blocking", "copy", "memory_format", nullptr};
        PyObject *self, *target, *memory_format = Py_None;
        int non_blocking = 0, copy = 0;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|ppO:run", const_cast<char**>(names),
                                         &self, &target, &non_blocking, &copy, &memory_format))
            return nullptr;
        if (!THPVariable_Check(self) || !THPDtype_Check(target))
            return reject("expected tensor and dtype");
        const auto input = THPVariable_Unpack(self);
        const auto dtype = reinterpret_cast<THPDtype*>(target)->scalar_type;
        if (input.device().type() != c10::DeviceType::PrivateUse1) return reject("unsupported device");
        if (memory_format != Py_None) {
            if (!THPMemoryFormat_Check(memory_format)) return reject("unsupported layout");
            auto format = reinterpret_cast<THPMemoryFormat*>(memory_format)->memory_format;
            if (format != at::MemoryFormat::Preserve && format != at::MemoryFormat::Contiguous) return reject("unsupported layout");
        }
        auto count = input.numel();
        if (count > UINT32_MAX) return reject("too many elements");
        uint32_t mode = 0;
        if (dtype == at::kBool && input.scalar_type() == at::kFloat) {
            for (int64_t axis = 0; axis < input.dim(); ++axis)
                if (input.size(axis) > 1 && input.stride(axis) != 0)
                    return reject("expected scalar broadcast");
            mode = 2;
        } else {
            if (!input.is_contiguous()) return reject("expected contiguous input");
            if (input.scalar_type() == at::kBFloat16 && dtype == at::kFloat) mode = 0;
            else if (input.scalar_type() == at::kFloat && dtype == at::kBFloat16) mode = 1;
            else return reject("unsupported dtype pair");
        }
        const uint32_t grain = mode == 2 ? 16384 : 4096;
        const uint32_t wanted = count ? 1 + (count - 1) / grain : 1;
        const uint32_t blocks = wanted < 48 ? wanted : 48;
        const uint32_t span = ((count + blocks - 1) / blocks + 63) & ~63LL;
        auto result = at::empty(input.sizes(), at::TensorOptions().dtype(dtype).device(input.device()));
        if (!count) return THPVariable_Wrap(result);
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        {
            pybind11::gil_scoped_release release;
            c10_npu::check_enqueue_need_use(stream);
            at_npu::native::OpCommand::RunOpApiV2("KanonCastDtype",
                [input, result, stream, count, mode, blocks, span]() -> aclError {
                    if (c10_npu::check_dequeue_need_use(stream)) {
                        const aclError status = aclrtUseStreamResInCurrentThread(stream);
                        if (status != ACL_SUCCESS) return status;
                    }
                    auto source = static_cast<uint8_t*>(input.data_ptr());
                    auto dest = static_cast<uint8_t*>(result.data_ptr());
                    launch_dtype(stream, source, dest, count, mode, blocks, span);
                    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
                });
        }
        return THPVariable_Wrap(result);
    } catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

static PyMethodDef methods[] = {{"run", reinterpret_cast<PyCFunction>(run), METH_VARARGS | METH_KEYWORDS, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
