/* CANN probes existence before opening a numbered node. A node advertised
 * as present but denied on open aborts enumeration. DAC and Landlock still
 * enforce every device open. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static char g_allowed[256];
static int g_initialized;

__attribute__((constructor)) static void init_allowed_devices(void)
{
    const char *value = getenv("KANON_ALLOWED_DAVINCI_ID");
    if (!value)
        value = getenv("ASCEND_RT_VISIBLE_DEVICES");
    if (value && strlen(value) < sizeof(g_allowed))
        memcpy(g_allowed, value, strlen(value) + 1);
    g_initialized = 1;
}

static int unassigned_node(const char *path)
{
    static const char prefix[] = "/dev/davinci";
    if (!path || strncmp(path, prefix, sizeof(prefix) - 1))
        return 0;
    const char *number = path + sizeof(prefix) - 1;
    const char *assigned = g_allowed;
    if (!*number || number[strspn(number, "0123456789")])
        return 0;
    if (!g_initialized)
        return 1;
    while (number[0] == '0' && number[1])
        ++number;
    size_t length = strlen(number);
    int matched = 0;
    for (;;) {
        assigned += strspn(assigned, " \t");
        size_t digits = strspn(assigned, "0123456789");
        if (!digits)
            return 1;
        const char *end = assigned + digits;
        while (assigned + 1 < end && *assigned == '0')
            ++assigned;
        if ((size_t)(end - assigned) == length && !memcmp(assigned, number, length))
            matched = 1;
        assigned = end + strspn(end, " \t");
        if (!*assigned)
            return !matched;
        if (*assigned++ != ',')
            return 1;
    }
}

int access(const char *path, int mode)
{
    if (unassigned_node(path)) {
        errno = ENOENT;
        return -1;
    }
    return syscall(SYS_faccessat, AT_FDCWD, path, mode);
}

int faccessat(int dir, const char *path, int mode, int flags)
{
    if (unassigned_node(path)) {
        errno = ENOENT;
        return -1;
    }
    if (!flags)
        return syscall(SYS_faccessat, dir, path, mode);
    /* libc handles flags even on kernels lacking the four-argument syscall. */
    int (*next)(int, const char *, int, int) = dlsym(RTLD_NEXT, "faccessat");
    if (!next) {
        errno = ENOSYS;
        return -1;
    }
    return next(dir, path, mode, flags);
}

/* Export the libc symbol without redefining older glibc headers' inline wrappers. */
#define FILTER_STAT(name, params, args) \
    int filter_##name params __asm__(#name); \
    int filter_##name params \
    { \
        if (unassigned_node(path)) { \
            errno = ENOENT; \
            return -1; \
        } \
        __typeof__(&filter_##name) next = dlsym(RTLD_NEXT, #name); \
        if (!next) { \
            errno = ENOSYS; \
            return -1; \
        } \
        return next args; \
    }

FILTER_STAT(stat, (const char *path, struct stat *buf), (path, buf))
FILTER_STAT(lstat, (const char *path, struct stat *buf), (path, buf))
FILTER_STAT(fstatat, (int dir, const char *path, struct stat *buf, int flags), (dir, path, buf, flags))
FILTER_STAT(stat64, (const char *path, struct stat64 *buf), (path, buf))
FILTER_STAT(lstat64, (const char *path, struct stat64 *buf), (path, buf))
FILTER_STAT(fstatat64, (int dir, const char *path, struct stat64 *buf, int flags), (dir, path, buf, flags))

FILTER_STAT(__xstat, (int ver, const char *path, struct stat *buf), (ver, path, buf))
FILTER_STAT(__lxstat, (int ver, const char *path, struct stat *buf), (ver, path, buf))
FILTER_STAT(__fxstatat, (int ver, int dir, const char *path, struct stat *buf, int flags),
            (ver, dir, path, buf, flags))
FILTER_STAT(__xstat64, (int ver, const char *path, struct stat64 *buf), (ver, path, buf))
FILTER_STAT(__lxstat64, (int ver, const char *path, struct stat64 *buf), (ver, path, buf))
FILTER_STAT(__fxstatat64, (int ver, int dir, const char *path, struct stat64 *buf, int flags),
            (ver, dir, path, buf, flags))
FILTER_STAT(statx, (int dir, const char *path, int flags, unsigned int mask, struct statx *buf),
            (dir, path, flags, mask, buf))

static int device_open(int dir, const char *path, int flags, mode_t mode)
{
    if (unassigned_node(path)) {
        errno = ENOENT;
        return -1;
    }
    return syscall(SYS_openat, dir, path, flags, mode);
}

#define OPEN_MODE(last) \
    mode_t mode = 0; \
    if ((flags & O_CREAT) || ((flags & O_TMPFILE) == O_TMPFILE)) { \
        va_list args; va_start(args, last); mode = va_arg(args, mode_t); va_end(args); \
    }

int open(const char *path, int flags, ...)
{
    OPEN_MODE(flags)
    return device_open(AT_FDCWD, path, flags, mode);
}

int openat(int dir, const char *path, int flags, ...)
{
    OPEN_MODE(flags)
    return device_open(dir, path, flags, mode);
}

/* Both admitted Linux architectures use a native 64-bit off_t. */
extern __typeof(open) open64 __attribute__((alias("open")));
extern __typeof(openat) openat64 __attribute__((alias("openat")));

