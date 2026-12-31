#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>

extern "C" PyObject* _kanon_orig_init(void);
extern "C" void launch_div(void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, float, uint32_t, uint32_t);

static inline bool parse_ptr(PyObject* obj, void** out) {
    if (obj == Py_None) { *out = nullptr; return true; }
    auto v = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) return false;
    *out = reinterpret_cast<void*>(static_cast<uintptr_t>(v));
    return true;
}

static PyObject* _c_launch_div(PyObject*, PyObject* args) {
    PyObject* obj[4];
    void* ptr[4];
    unsigned count, mode, blocks;
    float divisor;
    if (!PyArg_ParseTuple(args, "OOOOIfII", &obj[0], &obj[1], &obj[2], &obj[3], &count, &divisor, &mode, &blocks)) return nullptr;
    for (int i = 0; i < 4; ++i) if (!parse_ptr(obj[i], &ptr[i])) return nullptr;
    launch_div(ptr[0], static_cast<uint8_t*>(ptr[1]), static_cast<uint8_t*>(ptr[2]), static_cast<uint8_t*>(ptr[3]), count, divisor, mode, blocks);
    Py_RETURN_NONE;
}

static PyMethodDef _kanon_shim_methods[] = {
    {"_c_launch_div", _c_launch_div, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyMODINIT_FUNC PyInit_kanon_op(void) {
    PyObject* m = _kanon_orig_init();
    if (!m) return nullptr;
    if (PyModule_AddFunctions(m, _kanon_shim_methods) < 0) { Py_DECREF(m); return nullptr; }
    return m;
}
