#include "launch.h"
#include "aclrtlaunch_mask_positions.h"
#include "aclrtlaunch_advanced_copy.h"
#include <cstdlib>
#include <memory>
#include <unistd.h>

namespace {
using Shape = std::vector<int64_t>;

struct Mapping {
    void* host = nullptr;
    void* device = nullptr;
    bool owned = false;
    bool registered = false;

    Mapping(void* address, size_t bytes) : host(address), owned(address == nullptr) {
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        if (owned) {
            bytes = ((bytes + page - 1) / page) * page;
            TORCH_CHECK(posix_memalign(&host, page, bytes) == 0, "host allocation failed");
        } else if (aclrtHostGetDevicePointer(host, &device, 0) == ACL_SUCCESS && device) {
            return;
        }
        auto error = aclrtHostRegister(host, bytes, ACL_HOST_REGISTER_MAPPED, &device);
        if (error != ACL_SUCCESS) {
            if (owned) std::free(host);
            TORCH_CHECK(false, "host mapping failed: ", error);
        }
        registered = true;
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() {
        if (registered) aclrtHostUnregister(host);
        if (owned) std::free(host);
    }
};

void finish(aclrtStream stream) {
    c10_npu::getCurrentNPUStream().stream();
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "index stream synchronization failed");
}

struct Axis {
    int64_t address, width, extent, stride, divisor, run;
    Shape sizes, strides;
};

void broadcast(Shape& common, const Shape& shape) {
    if (common.size() < shape.size()) common.insert(common.begin(), shape.size() - common.size(), 1);
    const size_t shift = common.size() - shape.size();
    for (size_t dim = 0; dim < shape.size(); ++dim) {
        auto& size = common[shift + dim];
        TORCH_CHECK_INDEX(size == shape[dim] || size == 1 || shape[dim] == 1,
                          "index shapes cannot be broadcast together");
        if (size == 1) size = shape[dim];
    }
}

struct Selection {
    at::Tensor positions;
    int64_t count, run;
};

Selection compact(const at::Tensor& source, const at::Tensor& mask, void* address, aclrtStream stream) {
    int64_t rank = mask.dim();
    int64_t run = 1;
    while (rank > 0 && mask.stride(rank - 1) == 0) run *= mask.size(--rank);
    const int64_t groups = mask.numel() == 0 ? 0 : mask.numel() / run;
    auto positions = at::empty({groups}, source.options().dtype(at::kLong));
    if (!groups) return {positions, 0, 1};
    auto mapped = std::make_shared<Mapping>(nullptr, (8 + 2 * rank) * sizeof(int64_t));
    auto host = static_cast<int64_t*>(mapped->host);
    host[0] = -1;
    int64_t dense = 1, expected = 1;
    for (int64_t dim = rank; dim-- > 0;) {
        host[8 + dim] = mask.size(dim);
        host[8 + rank + dim] = mask.stride(dim);
        if (mask.size(dim) > 1 && mask.stride(dim) != expected) dense = 0;
        expected *= mask.size(dim);
    }
    enqueueKernel("mask_positions", stream, [=]() {
        (void)mask;
        return ACLRT_LAUNCH_KERNEL(mask_positions)(1, stream, address, positions.data_ptr(),
            mapped->device, static_cast<int64_t*>(mapped->device) + 8, rank, groups, dense);
    });
    finish(stream);
    TORCH_CHECK(host[0] >= 0 && host[0] <= groups, "invalid mask count");
    return {positions, host[0] * run, run};
}
}

at::Tensor advancedIndex(const at::Tensor& source, const Indices& indices, aclrtStream stream) {
    Shape sizes, strides, common;
    std::vector<Axis> axes;
    std::vector<at::Tensor> owners;
    std::vector<std::shared_ptr<Mapping>> mappings;
    int64_t consumed = 0, start = -1;
    bool gap = false;
    const int64_t width = source.element_size();
    auto basic = [&]() {
        TORCH_CHECK_INDEX(consumed < source.dim(), "too many indices");
        sizes.push_back(source.size(consumed));
        strides.push_back(source.stride(consumed) * width);
        ++consumed;
        if (start >= 0) gap = true;
    };
    for (const auto& item : indices) {
        if (!item || !item->defined()) {
            basic();
            continue;
        }
        if (start < 0) start = static_cast<int64_t>(sizes.size());
        if (gap) start = 0;
        const auto& index = *item;
        TORCH_CHECK_INDEX(index.device() == source.device() || index.is_cpu(), "invalid index device");
        owners.push_back(index);
        void* address = index.data_ptr();
        if (index.is_cpu() && index.numel()) {
            void* base = index.storage().mutable_data();
            auto found = std::find_if(mappings.begin(), mappings.end(),
                [base](const auto& mapping) { return mapping->host == base; });
            if (found == mappings.end()) {
                mappings.push_back(std::make_shared<Mapping>(base, index.storage().nbytes()));
                found = mappings.end() - 1;
            }
            address = static_cast<uint8_t*>((*found)->device) + index.storage_offset() * index.element_size();
        }
        if (index.scalar_type() == at::kBool || index.scalar_type() == at::kByte) {
            TORCH_CHECK_INDEX(consumed + index.dim() <= source.dim(), "too many mask dimensions");
            for (int64_t dim = 0; dim < index.dim(); ++dim) {
                TORCH_CHECK_INDEX(index.size(dim) == source.size(consumed + dim), "mask shape mismatch");
            }
            auto selected = compact(source, index, address, stream);
            owners.push_back(selected.positions);
            broadcast(common, {selected.count});
            int64_t divisor = index.numel();
            for (int64_t dim = 0; dim < index.dim(); ++dim, ++consumed) {
                divisor /= std::max<int64_t>(1, index.size(dim));
                axes.push_back({reinterpret_cast<int64_t>(selected.positions.data_ptr()), 0,
                    source.size(consumed), source.stride(consumed) * width, divisor, selected.run,
                    {selected.count}, {1}});
            }
        } else {
            TORCH_CHECK_INDEX(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
                              "expected integer or boolean index");
            TORCH_CHECK_INDEX(consumed < source.dim(), "too many indices");
            broadcast(common, index.sizes().vec());
            axes.push_back({reinterpret_cast<int64_t>(address), static_cast<int64_t>(index.element_size()),
                source.size(consumed), source.stride(consumed) * width, 1, 1,
                index.sizes().vec(), index.strides().vec()});
            ++consumed;
        }
    }
    while (consumed < source.dim()) basic();
    if (start < 0) start = 0;
    sizes.insert(sizes.begin() + start, common.begin(), common.end());
    strides.insert(strides.begin() + start, common.size(), 0);
    auto output = at::empty(sizes, source.options());
    if (!output.numel()) return output;
    int64_t rowBytes = width;
    while (sizes.size() > static_cast<size_t>(start) + common.size() &&
           (sizes.back() == 1 || strides.back() == rowBytes)) {
        rowBytes *= sizes.back();
        sizes.pop_back();
        strides.pop_back();
    }
    const int64_t rows = output.numel() / (rowBytes / width);
    Shape meta{static_cast<int64_t>(sizes.size()), start, static_cast<int64_t>(common.size()),
               static_cast<int64_t>(axes.size())};
    meta.insert(meta.end(), sizes.begin(), sizes.end());
    meta.insert(meta.end(), strides.begin(), strides.end());
    for (const auto& axis : axes) {
        TORCH_CHECK_INDEX(axis.extent > 0, "cannot index an empty dimension");
        meta.insert(meta.end(), {axis.address, axis.width, axis.extent, axis.stride, axis.divisor, axis.run});
        meta.insert(meta.end(), common.size() - axis.sizes.size(), 0);
        for (size_t dim = 0; dim < axis.sizes.size(); ++dim) {
            meta.push_back(axis.sizes[dim] == 1 ? 0 : axis.strides[dim]);
        }
    }
    auto layout = at::tensor(at::ArrayRef<int64_t>(meta), source.options().dtype(at::kLong));
    const uint32_t blocks = std::min<int64_t>(48, rows);
    enqueueKernel("advanced_copy", stream, [=]() {
        (void)owners;
        (void)mappings;
        return ACLRT_LAUNCH_KERNEL(advanced_copy)(blocks, stream, source.data_ptr(), output.data_ptr(),
            layout.data_ptr(), rows, rowBytes);
    });
    if (!mappings.empty()) finish(stream);
    return output;
}
