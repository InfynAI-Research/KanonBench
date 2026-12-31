#include <acl/acl_rt.h>
#include <cstddef>
#include <cstdint>

asm(".pushsection .rodata\n.balign 64\n.hidden rows_image_start\n.hidden rows_image_end\nrows_image_start:\n.incbin \"" ROWS_IMAGE_PATH "\"\nrows_image_end:\n.popsection");
extern "C" const uint8_t rows_image_start[], rows_image_end[];

asm(".pushsection .rodata\n.balign 64\n.hidden singleton_image_start\n.hidden singleton_image_end\nsingleton_image_start:\n.incbin \"" SINGLETON_IMAGE_PATH "\"\nsingleton_image_end:\n.popsection");
extern "C" const uint8_t singleton_image_start[], singleton_image_end[];

struct RowsImage {
    aclrtBinHandle binary = nullptr;
    aclrtFuncHandle function = nullptr;
    aclError status;
    RowsImage(const uint8_t *start, const uint8_t *end) {
        const auto length = reinterpret_cast<uintptr_t>(end) - reinterpret_cast<uintptr_t>(start);
        status = aclrtBinaryLoadFromData(start, length, nullptr, &binary);
        if (!status) status = aclrtBinaryGetFunctionByEntry(binary, 0, &function);
    }
    ~RowsImage() { if (binary) aclrtBinaryUnLoad(binary); }
};

struct RowsPacket {
    uint8_t *output, *indices;
    uint32_t rows;
    float value;
    void *overflow;
    alignas(32) uint8_t status[32];
};
static_assert(offsetof(RowsPacket, overflow) == 24 && offsetof(RowsPacket, status) == 32);

extern "C" aclError scatter_rows_direct(void *stream, uint8_t *output, uint8_t *indices, uint32_t rows, float value) {
    static RowsImage prefill(rows_image_start, rows_image_end);
    static RowsImage singleton(singleton_image_start, singleton_image_end);
    const RowsImage &image = rows == 1 ? singleton : prefill;
    if (image.status) return image.status;
    RowsPacket packet{output, indices, rows, value, nullptr, {}};
    aclrtPlaceHolderInfo slot{offsetof(RowsPacket, overflow), offsetof(RowsPacket, status)};
    const uint32_t tiles = (rows + 2047) / 2048;
    const uint32_t blocks = rows == 1 ? 1 : (tiles < 32 ? tiles : 32);
    return aclrtLaunchKernelWithHostArgs(image.function, blocks, stream, nullptr, &packet, sizeof(packet), &slot, 1);
}
