#include <Python.h>
#include <utility>
#include <ATen/ops/empty.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_sig_fp_lines.h"
#include "aclrtlaunch_sig_widen.h"
#include "aclrtlaunch_sig_scalar_lane.h"
#include "aclrtlaunch_sig_fp_complete.h"
#include "aclrtlaunch_sig_fp_tail.h"
#include "aclrtlaunch_sig_bf_lines.h"
#include "aclrtlaunch_sig_bf_tail.h"
#include "aclrtlaunch_sig_float.h"
#include "aclrtlaunch_sig_decode.h"
#include "aclrtlaunch_sig_bulk.h"
#include "aclrtlaunch_sig_negative.h"

static PyObject* candidate(PyObject*, PyObject* arg) {
    HANDLE_TH_ERRORS
    TORCH_CHECK_TYPE(THPVariable_Check(arg), "expected a tensor");
    const auto& input = THPVariable_Unpack(arg);
    const auto count = input.numel();
    const bool bf = input.scalar_type() == at::kBFloat16;
    const bool fp = input.scalar_type() == at::kFloat;
    TORCH_CHECK_VALUE(input.device().type() == c10::DeviceType::PrivateUse1 &&
        input.is_contiguous() && count <= INT32_MAX && (bf || fp), "unsupported NPU sigmoid input");
    c10::DeviceGuard guard(input.device());
    auto output = at::empty(input.sizes(), input.options(), at::MemoryFormat::Contiguous);
    if (!count) return THPVariable_Wrap(std::move(output));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream))
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("sigmoid", [input, output, stream, fp, count]() -> int {
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        auto src = input.data_ptr();
        auto dst = output.data_ptr();
        if (input.is_neg())
            return ACLRT_LAUNCH_KERNEL(sig_negative)(std::min<int64_t>(48, (count+4095)/4096),
                                                    stream, src, dst, count, uint32_t(fp));
        if (!fp && count == 1)
            return ACLRT_LAUNCH_KERNEL(sig_scalar_lane)(1, stream, src, dst);
        if (!fp && count <= 32 / sizeof(float))
            return ACLRT_LAUNCH_KERNEL(sig_widen)(1, stream, src, dst, count);
        // A whole number of 256-byte FP32 vectors, up to one regular UB tile.
        constexpr int64_t lanes = 256 / sizeof(float);
        if (fp && count <= 4096 && count % lanes == 0 &&
            !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u))
            return ACLRT_LAUNCH_KERNEL(sig_fp_complete)(1, stream, src, dst, uint32_t(count / lanes));
        if (count <= 64) {
            const uint64_t active = ~uint64_t{0} >> (64 - count);
            const bool aligned = !(count % (fp ? 8 : 16)) &&
                !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u);
            if (fp && aligned) return ACLRT_LAUNCH_KERNEL(sig_fp_lines)(1, stream, src, dst, count, active);
            if (fp) return ACLRT_LAUNCH_KERNEL(sig_fp_tail)(1, stream, src, dst, count, active);
            if (aligned) return ACLRT_LAUNCH_KERNEL(sig_bf_lines)(1, stream, src, dst, count, active);
            return ACLRT_LAUNCH_KERNEL(sig_bf_tail)(1, stream, src, dst, count, active);
        }
        if (fp) return ACLRT_LAUNCH_KERNEL(sig_float)(std::min<int64_t>(48, (count+4095)/4096), stream, src, dst, count);
        if (count % 1024 == 0 && count / 1024 <= 48 &&
            !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u))
            return ACLRT_LAUNCH_KERNEL(sig_decode)(count / 1024, stream, src, dst);
        return ACLRT_LAUNCH_KERNEL(sig_bulk)(std::min<int64_t>(48, (count+255)/256), stream, src, dst, count);
    });
    return THPVariable_Wrap(std::move(output));
    END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {{"candidate", candidate, METH_O, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "kanon_op", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_kanon_op() { return PyModule_Create(&module); }
