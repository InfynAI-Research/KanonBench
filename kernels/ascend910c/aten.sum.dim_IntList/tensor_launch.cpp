#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <torch/csrc/Dtype.h>

extern "C" void launch_sum(void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

static PyObject* launch(PyObject*, PyObject* positional, PyObject* keywords) {
    HANDLE_TH_ERRORS
    static const char* names[] = {"self", "dim", "keepdim", "dtype", nullptr};
    PyObject* args[] = {nullptr, nullptr, Py_False, Py_None};
    if (!PyArg_ParseTupleAndKeywords(positional, keywords, "OO|O$O:launch",
            const_cast<char**>(names), &args[0], &args[1], &args[2], &args[3])) return nullptr;
    TORCH_CHECK(THPVariable_Check(args[0]), "invalid launch arguments");
    const auto& source = THPVariable_Unpack(args[0]);
    const auto dtype = source.scalar_type();
    TORCH_CHECK_VALUE(source.device().type() == c10::DeviceType::PrivateUse1 && source.is_contiguous() &&
        (args[3] == Py_None || (THPDtype_Check(args[3]) && reinterpret_cast<THPDtype*>(args[3])->scalar_type == dtype)),
        "unsupported sum device, layout or dtype");
    PyObject* dimension = args[1];
    if (PyList_Check(dimension)) {
        TORCH_CHECK_VALUE(PyList_GET_SIZE(dimension) == 1, "expected one reduction axis");
        dimension = PyList_GET_ITEM(dimension, 0);
    } else if (PyTuple_Check(dimension)) {
        TORCH_CHECK_VALUE(PyTuple_GET_SIZE(dimension) == 1, "expected one reduction axis");
        dimension = PyTuple_GET_ITEM(dimension, 0);
    }
    auto axis = PyLong_AsLongLong(dimension);
    if (PyErr_Occurred()) return nullptr;
    const auto rank = source.dim();
    TORCH_CHECK_VALUE(axis >= -rank && axis < rank, "invalid reduction axis");
    if (axis < 0) axis += rank;
    const int keepdim = PyObject_IsTrue(args[2]);
    if (keepdim < 0) return nullptr;
    const auto rows = source.size(axis);
    TORCH_CHECK_VALUE(rows > 0, "unsupported reduction size");
    const auto elements = source.numel() / rows;
    constexpr uint32_t tile = 128;
    TORCH_CHECK_VALUE(dtype == at::kFloat || dtype == at::kBFloat16, "unsupported sum dtype");
    TORCH_CHECK_VALUE(rows <= UINT32_MAX, "reduction field overflow");
    int64_t inner = 1;
    if (elements != 0) {
        for (int64_t d = axis + 1; d < rank; ++d) inner *= source.size(d);
    }
    TORCH_CHECK_VALUE(inner <= UINT32_MAX, "width field overflow");
    const uint32_t width = static_cast<uint32_t>(inner);
    const uint32_t mode = dtype == at::kBFloat16 ? 2 : (inner == 1 ? 3 : 0);
    const int64_t count = elements / inner;
    TORCH_CHECK_VALUE(count <= UINT32_MAX, "launch field overflow");
    auto shape = source.sizes();
    c10::SmallVector<int64_t, 4> sizes(shape.begin(), shape.end());
    if (keepdim) sizes[axis] = 1;
    else sizes.erase(sizes.begin() + axis);
    auto result = source.new_empty(sizes);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const bool need_use = c10_npu::check_enqueue_need_use(stream);
    at_npu::native::OpCommand::RunOpApiV2("KanonSum",
        [source, result, stream, need_use, mode, count, rows, width, tile]() -> aclError {
            const bool bind = c10_npu::check_dequeue_need_use(stream);
            if (need_use || bind) {
                const aclError status = aclrtUseStreamResInCurrentThread(stream);
                if (status != ACL_SUCCESS) return status;
            }
            launch_sum(stream, source.data_ptr(), result.data_ptr(), mode, count, rows, width, tile);
            return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        });
    return THPVariable_Wrap(std::move(result));
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {{"launch", reinterpret_cast<PyCFunction>(launch), METH_VARARGS | METH_KEYWORDS, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
