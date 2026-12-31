#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>

extern "C" int32_t launch_range(uint8_t*, uint32_t, uint32_t, int32_t);

static inline bool parse_ptr(PyObject* obj, void** out) {
    if (obj == Py_None) { *out = nullptr; return true; }
    auto value = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) return false;
    *out = reinterpret_cast<void*>(static_cast<uintptr_t>(value));
    return true;
}

static PyObject* wrap_range(PyObject*, PyObject* args) {
    PyObject *output_obj, *specialize_obj;
    void* output;
    uint32_t count;
    int32_t device, status;
    if (!PyArg_ParseTuple(args, "OIOi:launch_range", &output_obj, &count, &specialize_obj, &device) || !parse_ptr(output_obj, &output)) return nullptr;
    auto specialize = PyLong_AsUnsignedLongLong(specialize_obj);
    if (PyErr_Occurred()) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    status = launch_range(static_cast<uint8_t*>(output), count, static_cast<uint32_t>(specialize), device);
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(status);
}

static PyMethodDef _kanon_shim_methods[] = {
    {"launch_range", wrap_range, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
static PyModuleDef _kanon_shim_module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, _kanon_shim_methods};
PyMODINIT_FUNC PyInit_kanon_op(void) { return PyModule_Create(&_kanon_shim_module); }
