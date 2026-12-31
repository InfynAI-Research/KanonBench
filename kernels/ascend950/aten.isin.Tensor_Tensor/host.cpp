#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_isin_tiny.h"
#include "aclrtlaunch_isin_general.h"
#include "types.h"

static int32_t typeCode(at::ScalarType type) {
    switch (type) {
        case at::kByte: return IsinU8;
        case at::kChar: return IsinI8;
        case at::kShort: return IsinI16;
        case at::kInt: return IsinI32;
        case at::kLong: return IsinI64;
        case at::kHalf: return IsinF16;
        case at::kBFloat16: return IsinBF16;
        case at::kFloat: return IsinF32;
        case at::kDouble: return IsinF64;
        default: TORCH_CHECK(false, "Unsupported isin dtype: ", type);
    }
}

static int32_t appendLayout(const at::Tensor &input, std::vector<int64_t> &meta) {
    if (input.is_contiguous()) return 0;
    int32_t rank = 0;
    for (int64_t axis = input.dim() - 1; axis >= 0; --axis) {
        if (input.size(axis) == 1) continue;
        meta.push_back(input.size(axis));
        meta.push_back(input.stride(axis));
        ++rank;
    }
    return rank;
}

static at::Tensor isin(at::Tensor elements, at::Tensor tests, bool assumeUnique, bool invert) {
    TORCH_CHECK(elements.device() == tests.device(), "isin inputs must share a device");
    c10::DeviceGuard guard(elements.device());
    const int64_t count = elements.numel();
    const int64_t testCount = tests.numel();
    auto output = at::empty(elements.sizes(), elements.options().dtype(at::kBool));
    if (!count) return output;
    const bool tiny = count <= 32 / sizeof(int64_t) && testCount > 0 &&
        testCount <= 32 / sizeof(int64_t) && elements.scalar_type() == at::kLong &&
        tests.scalar_type() == at::kLong && elements.is_contiguous() && tests.is_contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) {
        TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    }
    const uint32_t flip = invert;
    if (tiny) {
        at_npu::native::OpCommand::RunOpApiV2("isin_tiny", [=]() -> int {
            if (c10_npu::check_dequeue_need_use(stream)) {
                if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
            }
            return ACLRT_LAUNCH_KERNEL(isin_tiny)(1, stream, elements.data_ptr(),
                tests.data_ptr(), output.data_ptr(), static_cast<uint32_t>(count),
                static_cast<uint32_t>(testCount), flip);
        });
        return output;
    }

    const int32_t elementType = typeCode(elements.scalar_type());
    const int32_t testType = typeCode(tests.scalar_type());
    const int32_t common = typeCode(c10::promoteTypes(elements.scalar_type(), tests.scalar_type()));
    std::vector<int64_t> meta;
    const int32_t elementRank = testCount ? appendLayout(elements, meta) : 0;
    const int32_t testRank = testCount ? appendLayout(tests, meta) : 0;
    at::Tensor layout;
    if (!meta.empty()) {
        layout = at::tensor(at::ArrayRef<int64_t>(meta), elements.options().dtype(at::kLong));
    }
    const uint32_t blocks = std::min<int64_t>(56, (count - 1) / 32 + 1);
    at_npu::native::OpCommand::RunOpApiV2("isin_general", [=]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) {
            if (auto error = aclrtUseStreamResInCurrentThread(stream)) return error;
        }
        return ACLRT_LAUNCH_KERNEL(isin_general)(blocks, stream, elements.data_ptr(),
            testCount ? tests.data_ptr() : elements.data_ptr(), output.data_ptr(),
            layout.defined() ? layout.data_ptr() : elements.data_ptr(), count, testCount,
            elementType, testType, common, elementRank, testRank, flip);
    });
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("isin", &isin, pybind11::arg("elements"), pybind11::arg("test_elements"),
        pybind11::arg("assume_unique") = false, pybind11::arg("invert") = false);
}
