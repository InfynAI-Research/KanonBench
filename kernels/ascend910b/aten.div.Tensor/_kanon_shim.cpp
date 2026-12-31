#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>

extern "C" PyObject* _kanon_orig_init(void);
extern "C" uint32_t aclrtlaunch_divide_tiles(uint32_t, void*, void*, void*, void*, uint32_t, uint32_t, float);

static inline bool parse_ptr(PyObject* obj, void** out) {
    if (obj == Py_None) { *out = nullptr; return true; }
    auto value = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) return false;
    *out = reinterpret_cast<void*>(static_cast<uintptr_t>(value));
    return true;
}

static PyObject* _c_aclrtlaunch_divide_tiles(PyObject*, PyObject* args) {
    uint32_t blocks, count, mode, status;
    PyObject *objects[4], *scalar_obj;
    void* ptr[4];
    if (!PyArg_ParseTuple(args, "IOOOOIIO", &blocks, &objects[0], &objects[1], &objects[2], &objects[3], &count, &mode, &scalar_obj)) return nullptr;
    for (int i = 0; i < 4; ++i) {
        if (!parse_ptr(objects[i], &ptr[i])) return nullptr;
    }
    float scalar = static_cast<float>(PyFloat_AsDouble(scalar_obj));
    if (PyErr_Occurred()) return nullptr;
    Py_BEGIN_ALLOW_THREADS
    status = aclrtlaunch_divide_tiles(blocks, ptr[0], ptr[1], ptr[2], ptr[3], count, mode, scalar);
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(status);
}

static PyMethodDef _kanon_shim_methods[] = {
    {"_c_aclrtlaunch_divide_tiles", _c_aclrtlaunch_divide_tiles, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyMODINIT_FUNC PyInit_kanon_op(void) {
    PyObject* m = _kanon_orig_init();
    if (!m) return nullptr;
    if (PyModule_AddFunctions(m, _kanon_shim_methods) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
