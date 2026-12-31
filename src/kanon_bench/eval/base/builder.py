"""Content-addressed native builds; the controller never loads a candidate DSO."""
from collections.abc import Mapping
from contextlib import ExitStack
import ctypes.util
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

from kanon_bench.common.hardware import detect_cann_version
from kanon_bench.common.io import atomic_write_bytes, open_directory, read_regular_at, sha256_file, sha256_json
from . import sandbox

ensure_ascend_device_filter = sandbox.ensure_ascend_device_filter

ASCEND_SECTION = re.compile(r'(?:\.ascend\.(?:kernel|meta)(?:\.[A-Za-z0-9_.+@$-]*)?|\.aicore_binary|__aicore_rel_binary|__aicore_rel_rec)')
CUDA_SECTION = re.compile(r'(?:\.nv_fatbin|__nv_relfatbin|\.nvFatBinSegment)')
ASCEND_SYMBOL = re.compile(r'(?:aclrtLaunchKernel\w*|aclrtBinaryLoad\w*|rtKernelLaunch\w*|rtDevBinaryRegister\w*|rtRegisterAllKernel\w*|__cce_rtKernel\w*)', re.ASCII)
CUDA_SYMBOL = re.compile(r'(?:cudaLaunchKernel\w*|__cudaRegisterFatBinary\w*|cuLaunchKernel\w*|cuModuleLoad\w*|nvrtcCompileProgram)', re.ASCII)
_FORBIDDEN_CANN_SYMBOL = re.compile(
    r'(?:aclnn[A-Z]\w*|aclop[A-Z]\w*|acl_op_\w+|(?:_ZN6at_npu6native\d+|at_npu::native::)npu_.*)',
    re.ASCII) 


_ALLOWED_ELF_ATEN_OPS = frozenset({
    'empty_memory_format', 'empty_strided', 'empty_like', 'new_empty', 'new_empty_strided', 'empty_out',
    'view', 'view_dtype', '_unsafe_view', 'reshape', 'as_strided', 'as_strided_', 'permute',
    'transpose_int', 't', 'squeeze', 'squeeze_dim', 'squeeze_dims', 'unsqueeze', 'expand',
    'slice_Tensor', 'select_int', 'narrow', 'alias', 'detach', 'detach_', 'flatten_using_ints',
    'unflatten_int', 'movedim_int', 'movedim_intlist', 'diagonal', 'split_Tensor', 'chunk',
    'unbind_int', 'split_with_sizes', '_pin_memory',
})
_ELF_ZERO_INIT_OPS = frozenset({'zero_', 'zeros', 'zeros_like', 'new_zeros'})
_ELF_ATEN_OP = re.compile(r'_ZN2at4_ops(\d+)([A-Za-z0-9_]+)', re.ASCII)
_FORBIDDEN_ATEN_SYMBOL = re.compile(
    r'(?:_ZN2at6native\d+|_ZNK2at10TensorBase(?:10contiguous|19__dispatch_contiguous|2to)|_ZN2at10TensorBase5copy_)',
    re.ASCII)


def _elf(data):
    if len(data) < 64 or data[:5] != b'\x7fELF\x02' or data[5] not in (1, 2) or data[6] != 1:
        raise ValueError('expected ELF64')
    order = '<' if data[5] == 1 else '>'
    def unpack(fmt, pos):
        return struct.unpack_from(order + fmt, data, pos)
    header = unpack('HHIQQQIHHHHHH', 16)
    offset, stride, count, strings = header[5], *header[-3:]
    if (header[0] != 3 or header[2] != 1 or offset < 64 or stride < 64 or not 0 < strings < count
            or offset + stride * count > len(data)):
        raise ValueError('invalid shared object section table')
    table = [unpack('IIQQQQIIQQ', offset + i * stride) for i in range(count)]
    if any(s[1] != 8 and s[4] + s[5] > len(data) for s in table):
        raise ValueError('section outside ELF file')
    def name(index, key):
        if index >= count or table[index][1] != 3 or key >= table[index][5]:
            raise ValueError('invalid ELF string reference')
        start, length = table[index][4:6]
        end = data.find(b'\0', start + key, start + length)
        if end < 0:
            raise ValueError('unterminated ELF string')
        return data[start + key:end].decode('utf-8', 'replace')
    names = [name(strings, s[0]) for s in table]
    sections, symbols, forbidden, zero_init, needed = set(), set(), set(), set(), []
    for label, (_, kind, _, _, pos, size, link, _, _, width) in zip(names, table):
        if kind == 1 and (ASCEND_SECTION.fullmatch(label) or CUDA_SECTION.fullmatch(label)):
            sections.add(label)
        if kind not in (6, 11):
            continue
        if width < (16 if kind == 6 else 24) or size % width or link >= count or table[link][1] != 3:
            raise ValueError('invalid ELF entry table')
        for i in range(pos, pos + size, width):
            if kind == 6:
                tag, val = unpack('qQ', i)
                if tag == 0:
                    break
                if tag == 1:
                    needed.append(name(link, val))
            else:
                key, info, _, shndx = unpack('IBBH', i)
                if shndx != 0:
                    continue
                symbol = name(link, key)
                if _FORBIDDEN_CANN_SYMBOL.fullmatch(symbol) or _FORBIDDEN_ATEN_SYMBOL.match(symbol):
                    forbidden.add(symbol)
                elif symbol.startswith('_ZN2at10TensorBase5zero_'):
                    zero_init.add(symbol)
                elif m := _ELF_ATEN_OP.match(symbol):
                    n = int(m.group(1))
                    op = m.group(2)[:n]
                    if op in _ELF_ZERO_INIT_OPS:
                        zero_init.add(symbol)
                    elif op not in _ALLOWED_ELF_ATEN_OPS:
                        forbidden.add(symbol)
                if info >> 4 == 1 and (info & 15) in (0, 2):
                    if ASCEND_SYMBOL.fullmatch(symbol) or CUDA_SYMBOL.fullmatch(symbol):
                        symbols.add(symbol)
    return {'sections': names, 'device_sections': sorted(sections), 'device_symbols': sorted(symbols),
            'forbidden_symbols': sorted(forbidden), 'zero_init_symbols': sorted(zero_init),
            'dt_needed': needed, 'has_ascend_kernel': bool(any(map(ASCEND_SECTION.fullmatch, sections)) or any(map(ASCEND_SYMBOL.fullmatch, symbols))),
            'has_cuda_kernel': bool(any(map(CUDA_SECTION.fullmatch, sections)) or any(map(CUDA_SYMBOL.fullmatch, symbols)))}


def _regular_bytes(fd):
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('expected a single-link regular file')
        return stream.read(), info


def elf_device_evidence(so_path: Path) -> dict[str, Any]:
    data, _ = _regular_bytes(os.open(so_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK))
    return _elf(data)


_BINDINGS = '''
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(op ${KANON_TARGET_NAME})
file(GLOB_RECURSE host CONFIGURE_DEPENDS "*.cpp" "*.cc" "*.cxx")
'''
_LINK = '''
target_include_directories(${op} PRIVATE ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR})
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${op} PRIVATE ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op})
set_target_properties(${op} PROPERTIES PREFIX "")
'''
_ASCEND_ABI = '''
  if(TARGET host_intf_pub AND DEFINED KANON_TORCH_CXX11_ABI)
    get_property(_kanon_hip_defs TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS)
    list(FILTER _kanon_hip_defs EXCLUDE REGEX "^(-D)?_GLIBCXX_USE_CXX11_ABI=")
    list(APPEND _kanon_hip_defs "_GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI}")
    set_target_properties(host_intf_pub PROPERTIES INTERFACE_COMPILE_DEFINITIONS "${_kanon_hip_defs}")
    get_property(_kanon_options TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS)
    list(FILTER _kanon_options EXCLUDE REGEX "^-D_GLIBCXX_USE_CXX11_ABI=")
    set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS "${_kanon_options}")
  endif()
'''
ASCENDC_CMAKELISTS_TEMPLATE = '''cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX)
''' + _BINDINGS + '''
file(GLOB_RECURSE kernels CONFIGURE_DEPENDS "*.cce" "*.asc")
foreach(src IN LISTS host)
  file(READ "${src}" source)
  string(REGEX REPLACE [=[/[*]([^*]|[*]+[^*/])*[*]+/]=] " " source "${source}")
  string(REGEX REPLACE "//[^\n]*" "" source "${source}")
  if(source MATCHES [=[(^|\n)[ \t]*#[ \t]*include[ \t]*["<]([^">]*/)?kernel_operator[.]h[">]|(^|\n)[ \t]*[^/*"\n]*__aicore__]=])
    list(APPEND kernels "${src}")
  endif()
endforeach()
if(kernels)
  list(REMOVE_ITEM host ${kernels})
  include("${KANON_ASCENDC_CMAKE}")
''' + _ASCEND_ABI + '''
endif()
if(kernels AND host)
  ascendc_library(device_code STATIC ${kernels})
  ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  add_library(${op} SHARED ${host})
  target_include_directories(${op} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(${op} PRIVATE "${CMAKE_BINARY_DIR}/include/device_code")
  target_link_libraries(${op} PRIVATE "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive")
elseif(kernels)
  ascendc_library(${op} SHARED ${kernels})
  set(TORCH_NPU_INCLUDE_DIRS "${KANON_TORCH_NPU_INCLUDE_DIR}")
  ascendc_include_directories(${op} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${TORCH_INCLUDE_DIRS} ${TORCH_NPU_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR}
                             "${KANON_ASCEND_HOME}/include" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
  ascendc_compile_options(${op} PRIVATE -DTORCH_EXTENSION_NAME=${op})
  if(DEFINED KANON_TORCH_CXX11_ABI)
    ascendc_compile_options(${op} PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
  endif()
else()
  add_library(${op} SHARED ${host})
endif()
target_include_directories(${op} PRIVATE "${KANON_TORCH_NPU_INCLUDE_DIR}" "${KANON_ASCEND_HOME}/include" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
target_link_directories(${op} PRIVATE "${KANON_TORCH_NPU_LIB_DIR}" "${KANON_ASCEND_HOME}/lib64" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
if(DEFINED KANON_TORCH_CXX11_ABI)
  target_compile_definitions(${op} PRIVATE _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
endif()
target_link_libraries(${op} PRIVATE torch_npu ascendcl)
''' + _LINK
CUDA_CMAKELISTS_TEMPLATE = '''cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX CUDA)
''' + _BINDINGS + '''
set(CMAKE_CUDA_STANDARD 17)
file(GLOB_RECURSE kernels CONFIGURE_DEPENDS "*.cu")
add_library(${op} SHARED ${host} ${kernels})
''' + _LINK


def render_ascendc_build_recipe(target_name: str = 'kanon_op') -> str:
    """Show the default split build and a minimal asynchronous launch skeleton."""
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', target_name):
        raise ValueError('invalid build target')
    commands = ('ascendc_library(device_code ', 'add_library(${op} SHARED ${host})',
                'target_compile_definitions(${op} PRIVATE ', 'target_link_libraries(${op} PRIVATE torch_npu ')
    excerpt = '\n'.join(dict.fromkeys(line.strip() for line in ASCENDC_CMAKELISTS_TEMPLATE.splitlines()
                                      if line.strip().startswith(commands)))
    return f'''# AscendC extension for `{target_name}`

Omit CMakeLists.txt to use the default template. Put both C++ files together in solution/ or solution/native/.
A .cpp with `#include "kernel_operator.h"` or `__aicore__` is device code. Other .cpp files build the host pybind11 module.
The default template sets TORCH_EXTENSION_NAME to `{target_name}`, matches _GLIBCXX_USE_CXX11_ABI and links torch_npu and ascendcl.
```cmake
{excerpt}
```

Adapt this skeleton to the declared entrypoint and implement the device computation before submission.
Use `#include "aclrtlaunch_<kernel_fn>.h"` with the exact exported kernel name.
Call `ACLRT_LAUNCH_KERNEL(<kernel_fn>)(blockDim, stream, args...)` inside `at_npu::native::OpCommand::RunOpApiV2(...)`.
Never launch on a bare aclrtStream outside OpCommand. Capture owning tensors by value and propagate errors.
Pass scalar launch arguments directly. For a fallback needing a small int64 metadata array on device, use `at::tensor(at::ArrayRef<int64_t>(meta), x.options().dtype(at::kLong))` once. Never use `aclrtMemcpy`, `tensor.copy_` or `tensor.to`.

### kernel.py
```python
import {target_name}
candidate = {target_name}.run
```

### host.cpp
```cpp
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_op_kernel.h"
at::Tensor run(at::Tensor x) {{
    c10::DeviceGuard guard(x.device());
    auto y = at::empty_like(x);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) TORCH_CHECK(aclrtUseStreamResInCurrentThread(stream) == ACL_SUCCESS);
    at_npu::native::OpCommand::RunOpApiV2("op_kernel", [x, y, stream]() -> int {{
        if (c10_npu::check_dequeue_need_use(stream))
            if (auto err = aclrtUseStreamResInCurrentThread(stream)) return err;
        return ACLRT_LAUNCH_KERNEL(op_kernel)(1, stream, x.data_ptr(), y.data_ptr(), x.numel());
    }});
    return y;
}}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{ m.def("run", &run); }}
```

### op_kernel.cpp
```cpp
#include "kernel_operator.h"
extern "C" __global__ __aicore__ void op_kernel(GM_ADDR x, GM_ADDR y, int64_t n) {{
    // TODO: load each input tile, compute the operation and store all n outputs.
}}
```
Use TPipe to initialize each TQue. Pair AllocTensor, EnQue, DeQue and FreeTensor for every tile.
Use DataCopy for contiguous 32-byte aligned transfers. Use DataCopyPad for unaligned tails with exact byte counts.
Micro-kernels (`< 20 us`): check O(1) fast-path predicates before heavy setup and prefer single-launch `TBuf` kernels when a single tile fits UB.
Keep complex generic fallback kernels in a separate `.cpp` file when helpful so fast-path edits remain isolated.

In the CPU sandbox, NEVER run `import torch_npu` or recursive grep over /usr/local/Ascend.
Validate and compile locally with `python3 -B -m kanon_build_kit prepare solution/`. Keep build products outside solution/.
'''


def native_source_dir(candidate: Path) -> Path | None:
    """A top-level CMake project owns the tree, including any native subdirectory."""
    if (candidate / 'CMakeLists.txt').is_file():
        return candidate
    for root in (candidate / 'native', candidate):
        if root.is_dir() and any((p.name == 'CMakeLists.txt' or
                                  p.suffix.lower() in ('.cpp', '.cc', '.cxx', '.cu', '.asc', '.cce'))
                                 and p.is_file() for p in root.rglob('*')):
            return root
    return None


def _native_files(source_dir, dest=None):
    files = {}
    def visit(fd, rel):
        for name in sorted(os.listdir(fd)):
            path = rel / name
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if name in ('.git', '__pycache__') or stat.S_ISLNK(info.st_mode):
                raise ValueError('unsafe native source tree')
            if stat.S_ISDIR(info.st_mode):
                sub = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    visit(sub, path)
                finally:
                    os.close(sub)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('expected regular source')
            if name != 'CMakeLists.txt' and path.suffix.lower() in ('.py', '.md', '.json', '.txt', '.log'):
                continue
            data, stable = _regular_bytes(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd))
            execute = bool(stable.st_mode & 0o111)
            files[path.as_posix()] = [execute, hashlib.sha256(data).hexdigest()]
            if dest is not None:
                target = dest / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                target.chmod(0o555 if execute else 0o444)
    fd = open_directory(source_dir)
    try:
        visit(fd, Path())
    finally:
        os.close(fd)
    return files


def _source_key(files, backend, soc_version, sdk_version, python_ext_suffix, cxx11_abi):
    return sha256_json([files, backend, soc_version, sdk_version, python_ext_suffix, cxx11_abi])


def native_source_key(source_dir: Path, *, backend: str, soc_version: str, sdk_version: str,
                      python_ext_suffix: str, cxx11_abi: int) -> str:
    return _source_key(_native_files(source_dir), backend, soc_version, sdk_version, python_ext_suffix, cxx11_abi)


# Ask the selected interpreter, not the controller's site-packages. This probe runs
# in isolated Python mode, outside the candidate tree, before any custom CMake.
def _parse_probe_stdout(stdout: str) -> dict:
    lines = stdout.splitlines()
    for line in reversed(lines):
        line = line.strip()
        if _PROBE_PREFIX in line:
            # CANN can write an unterminated diagnostic on either side of the payload.
            payload, _ = json.JSONDecoder().raw_decode(line.partition(_PROBE_PREFIX)[2])
            if not isinstance(payload, dict):
                raise ValueError('invalid builder probe payload')
            return payload

    for line in reversed(lines):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload

    raise ValueError('builder probe returned no JSON payload')


_PROBE_PREFIX = 'KANON_BUILDER_PROBE='
_PROBE = '''import ctypes, json, sys, sysconfig
from importlib import metadata, util
from pathlib import Path
p = dict(prefix=sys.prefix, suffix=sysconfig.get_config_var('EXT_SUFFIX'), include=sysconfig.get_path('include'), abi=0)
if sys.argv[1] in ('cpu', 'ascend_host'):
    p['version'] = list(sys.version_info[:2])
for name in (() if sys.argv[1] == 'cpu' else ('torch', 'torch_npu', 'pybind11')):
    spec = util.find_spec(name)
    if spec and spec.origin:
        p[name] = str(Path(spec.origin).parent)
        p[name + '_version'] = metadata.version(name)
if 'torch' in p:
    import torch
    p['abi'] = int(torch.compiled_with_cxx11_abi())
if sys.argv[1] == 'ascend':
    p['soc'] = ''
    for library in ('libascendcl.so', str(Path(sys.argv[2]) / 'lib64/libascendcl.so')):
        try:
            get_soc = ctypes.CDLL(library).aclrtGetSocName
            get_soc.argtypes = []
            get_soc.restype = ctypes.c_char_p
            p['soc'] = (get_soc() or b'').decode('ascii')
        except (OSError, AttributeError, UnicodeDecodeError):
            continue
        if p['soc']:
            break
print('\\nKANON_BUILDER_PROBE=' + json.dumps(p), flush=True)'''


def _probe_ascend_soc(sdk: str) -> str:
    try:
        acl = ctypes.CDLL(str(Path(sdk) / 'lib64/libascendcl.so'))
    except OSError:
        library = ctypes.util.find_library('ascendcl')
        if not library:
            return ''
        try:
            acl = ctypes.CDLL(library)
        except OSError:
            return ''
    try:
        get_soc = acl.aclrtGetSocName
        get_soc.argtypes = []
        get_soc.restype = ctypes.c_char_p
        return (get_soc() or b'').decode('ascii')
    except (AttributeError, UnicodeDecodeError):
        return ''


def ascend_sdk_root(configured=None) -> Path:
    selected = configured or os.getenv('ASCEND_HOME_PATH') or os.getenv('ASCEND_TOOLKIT_HOME')
    if selected:
        return Path(selected)
    base = Path('/usr/local/Ascend')
    for root in sorted(base.glob('cann*'), reverse=True):
        if root.is_dir():
            latest = root / 'latest'
            return latest if latest.is_dir() else root
    return base / 'ascend-toolkit/latest'


def _fallback_ascend_soc(home, env, timeout):
    platforms = set()
    for path in (home / 'compiler/data/platform_config').glob('*.ini'):
        match = re.fullmatch(r'(?:ascend)?(\d{3}[a-z0-9_]*)', path.stem, re.IGNORECASE)
        if match and path.is_file():
            platforms.add(path.stem if path.stem.startswith('Ascend') else 'Ascend' + match[1].upper())
    try:
        info = subprocess.run(['npu-smi', 'info'], cwd='/', env=env, capture_output=True, text=True,
                              errors='replace', check=True, timeout=min(5, timeout)).stdout
    except (OSError, subprocess.SubprocessError):
        info = ''
    chips = set(re.findall(r'(?im)^\s*(?:\|\s*\d+\s+|(?:chip\s+)?name\s*:\s*)(?:ascend\s*)?(\d{3}[a-z0-9_]*)\b', info))
    if len(chips) == 1:
        chip = 'Ascend' + next(iter(chips)).upper()
        matching = {name for name in platforms if name.casefold().startswith(chip.casefold())}
        for name in matching:
            if name.casefold() == chip.casefold():
                return name
        if not matching:
            return chip
        platforms = matching
    if len(chips) <= 1 and len(platforms) == 1:
        return next(iter(platforms))
    if home.is_dir() or chips:
        raise ValueError('cannot determine a unique Ascend SoC; set SOC_VERSION or pass soc_version')
    return ''


def native_build_cache_dir(cache_root=None) -> Path:
    return Path(cache_root or os.getenv('KANON_BENCH_CACHE') or os.getenv('KANON_BUILD_CACHE') or Path.home() / '.cache/kanon-bench/build-cache').absolute()


def _prepare_build_cache(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = open_directory(path)
    try:
        info = os.fstat(fd)
        if info.st_uid == os.geteuid() and info.st_mode & 0o022:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    sandbox._private_cache(path)


def _settings(values: Mapping[str, str]):
    lines = []
    for key, value in values.items():
        eq = '='
        while ']' + eq + ']' in value + ']':
            eq += '='
        lines.append(f'set({key} [{eq}[\n{value}]{eq}] CACHE INTERNAL "Kanon build input" FORCE)\n')
    return ''.join(lines)


def _source_root_paths(source_root):
    root = Path(source_root)
    return str(root), str(root.resolve())


_DIAGNOSTIC_MAX_CHARS = 3500
_DIAGNOSTIC_TAIL_CHARS = 600


def _diagnostic(text, source_root=None):
    paths = []
    marker = '@'
    if source_root is not None and not isinstance(source_root, tuple):
        source_root = _source_root_paths(source_root)
    if source_root:
        # A candidate filename can itself contain a credential value.
        text = sandbox._redact_env_values(text, os.environ)
        while marker in text:
            marker = f'@{os.urandom(16).hex()}@'

        def protect_path(match):
            quote, quoted_path, plain_path = match.groups()
            relative = quoted_path or plain_path or ''
            if (relative.startswith('/') or '..' in relative or not relative.isprintable()
                    or sandbox._SENSITIVE.search(relative)):
                return match[0]
            # A quoted diagnostic can contain another path or an include flag.
            if quote and re.search(r'''[\s:'"<>][^\s:'"<>]*/''', relative):
                return match[0]
            token = f'{marker}{len(paths)}!'
            paths.append(f'solution/{relative}' if relative else 'solution')
            return f'{quote}{token}{quote}' if quote else token

        roots = sorted(set(source_root), key=len, reverse=True)
        root = '(?:' + '|'.join(map(re.escape, roots)) + ')'
        quoted = rf'''(["']){root}(?:/([^\n]*?))?\1'''
        plain = rf'''(?<![\w./'"-]){root}(?:/([^\s:'"<>]*)|(?=[\s:'"]|$))'''
        text = re.sub(quoted + '|' + plain, protect_path, text)
    diagnostic = sandbox._scrub(text, os.environ)
    if paths:
        diagnostic = re.sub(re.escape(marker) + r'(\d+)!', lambda match: paths[int(match[1])], diagnostic)
    diagnostic = diagnostic.replace('\n', ' ')
    m = re.search(r'(?im)\berror:', diagnostic)
    start = max(0, m.start() - 200) if m else 0
    excerpt = diagnostic[start:]
    if len(excerpt) <= _DIAGNOSTIC_MAX_CHARS:
        return excerpt
    sep = ' ... [truncated] ... '
    head = excerpt[:_DIAGNOSTIC_MAX_CHARS - len(sep) - _DIAGNOSTIC_TAIL_CHARS].rstrip()
    tail = excerpt[-_DIAGNOSTIC_TAIL_CHARS:].lstrip()
    return head + sep + tail


_SYSTEM_CXX = Path('/usr/include/c++')


def _cxx_target(inc, arch, triplet=None):
    if not (inc / 'cstdint').is_file():
        return None
    targets = [inc / arch, *sorted(inc.glob(f'{arch}-*'))]
    if triplet:
        targets.insert(0, inc / triplet)
    if inc.parent == _SYSTEM_CXX:
        targets.extend(_SYSTEM_CXX.parent.glob(f'{arch}-*/c++/{inc.name}'))
    return next((p for p in targets if (p / 'bits/c++config.h').is_file()), None)


def _ascend_cxx_candidates(env, home, python, abi, arch):
    def version(path):
        return tuple(map(int, re.findall(r'\d+', path.name)))

    compiler = shutil.which(env.get('CXX') or 'g++', path=env.get('PATH'))
    prefixes = [Path(compiler).resolve().parent.parent] if compiler else []
    prefixes.extend((Path(abi['prefix']).resolve(), Path(shutil.which(python) or python).resolve().parent.parent))
    for prefix in dict.fromkeys(prefixes):
        roots = prefix.glob(f'lib/gcc/{arch}-*/[0-9]*')
        for gcc in sorted(roots, key=version, reverse=True):
            yield gcc / 'include/c++', gcc.parent.name, gcc, prefix / 'lib'

    hcc = home.resolve() / 'tools/hcc'
    headers = hcc.glob('*-linux-gnu/include/c++/[0-9]*')
    # Prefer the newest compatible HCC headers before trying newer GCC releases.
    for inc in sorted(headers, key=lambda p: (version(p)[0] <= 14, version(p)), reverse=True):
        prefix = inc.parents[2]
        if prefix.name.startswith(arch + '-'):
            yield inc, prefix.name, hcc / 'lib/gcc' / prefix.name / inc.name, prefix / 'lib'


def _has_libstdcxx(directory):
    return (directory / 'libstdc++.so').is_file() or any(p.is_file() for p in directory.glob('libstdc++.so.*'))


def _resolve_ascend_cxx_toolchain(env, home, python, abi):
    arch = platform.machine()
    if env.get('CPLUS_INCLUDE_PATH') or any(_cxx_target(inc, arch) for inc in _SYSTEM_CXX.glob('*')):
        return
    for inc, triplet, gcc, lib in _ascend_cxx_candidates(env, home, python, abi, arch):
        target = _cxx_target(inc, arch, triplet)
        if target is None:
            continue
        env['CPLUS_INCLUDE_PATH'] = os.pathsep.join(str(p) for p in (inc, target, inc / 'backward') if p.is_dir())
        if env.get('LIBRARY_PATH'):
            return
        libraries = [str(p) for p in (gcc, lib) if not (p / 'specs').is_file()
                     and ((p / 'libgcc.a').is_file() or _has_libstdcxx(p))]
        if libraries:
            env['LIBRARY_PATH'] = os.pathsep.join(libraries)
        current = env.get('LD_LIBRARY_PATH', '')
        if _has_libstdcxx(lib) and str(lib) not in current.split(os.pathsep):
            env['LD_LIBRARY_PATH'] = str(lib) + (os.pathsep + current if current else '')
        return


def _ascend_cxx_binds(env, sources, build):
    """Revalidate explicit and discovered search paths after resolving symlinks."""
    arch = platform.machine()
    excluded = (sources.resolve(), build.resolve())
    paths = []

    def recognized(path, key):
        if key == 'LIBRARY_PATH':
            layout = path.name in ('lib', 'lib64') or path.match(f'lib/gcc/{arch}-*/[0-9]*')
            return layout and ((path / 'libgcc.a').is_file() or _has_libstdcxx(path))
        target = path.name == arch or path.name.startswith(arch + '-')
        inc = path.parent if target or path.name == 'backward' else path
        if inc.match('include/c++') or inc.match('include/c++/[0-9]*'):
            return (path / 'bits/c++config.h').is_file() if target else (inc / 'cstdint').is_file()
        return path.match(f'include/{arch}-*/c++/[0-9]*') and (path / 'bits/c++config.h').is_file()

    for key in ('CPLUS_INCLUDE_PATH', 'LIBRARY_PATH'):
        for entry in env.get(key, '').split(os.pathsep):
            candidate = Path(entry)
            if not candidate.is_absolute():
                continue
            try:
                path = candidate.resolve(strict=True)
                if not path.is_dir() or path.parent == Path('/'):
                    continue
                if any(path.is_relative_to(p) or p.is_relative_to(path) for p in excluded):
                    continue
                if recognized(path, key) and path not in paths:
                    paths.append(path)
            except (OSError, RuntimeError):
                continue
    return paths


def _compiler_inputs(backend, cann_root, python, timeout, *, host_only=False):
    env = {k: v for k, v in os.environ.items() if k in sandbox._ENV and k not in ('PYTHONPATH', 'HOME', 'TMPDIR')}
    if backend == 'ascend':
        home = ascend_sdk_root(cann_root)
        sdk = str(home)
        if home.is_dir():
            resolved = home.resolve()
            sdk = str(resolved)
            for key in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME'):
                if not env.get(key) or Path(env[key]).resolve() == resolved:
                    env[key] = sdk
            if os.getenv('ASCEND_OPP_PATH'):
                env['ASCEND_OPP_PATH'] = os.environ['ASCEND_OPP_PATH']
            elif (resolved / 'opp').is_dir():
                env['ASCEND_OPP_PATH'] = str(resolved / 'opp')
            arch = resolved / (platform.machine() + '-linux')
            driver = Path('/usr/local/Ascend/driver/lib64')
            for key, directories in (
                ('PATH', (resolved / 'bin', arch / 'ccec_compiler/bin', resolved / 'compiler/ccec_compiler/bin',
                          resolved / 'tools/ccec_compiler/bin')),
                ('LD_LIBRARY_PATH', (resolved / 'lib64', arch / 'lib64', driver, driver / 'driver', driver / 'common')),
            ):
                entries = [str(p) for p in directories if p.is_dir()]
                if entries:
                    existing = env.get(key, os.defpath if key == 'PATH' else '')
                    if existing:
                        entries.extend(existing.split(os.pathsep))
                    env[key] = os.pathsep.join(dict.fromkeys(entries))
    elif backend == 'cpu':
        sdk = ''
        home = None
    else:
        sdk = env.get('CUDA_HOME', '/usr/local/cuda')
        home = Path(sdk)
    mode = backend
    if host_only:
        env, _ = sandbox.narrow_visible_devices('cpu', 0, env)
        if backend == 'ascend':
            mode = 'ascend_host'
    probe = subprocess.run([python, '-I', '-B', '-c', _PROBE, mode, sdk], cwd='/',
                           env={**env, 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'}, capture_output=True,
                           check=True, text=True, errors='replace', timeout=timeout)
    if _PROBE_PREFIX not in probe.stdout:
        raise ValueError('interpreter probe did not report its ABI')
    abi = _parse_probe_stdout(probe.stdout)
    if (not isinstance(abi.get('suffix'), str) or not re.fullmatch(r'\.[\w.-]*so', abi['suffix'])
            or any(not isinstance(abi.get(k), str) or not Path(abi[k]).is_absolute() for k in ('prefix', 'include'))
            or abi.get('abi') not in (0, 1)):
        raise ValueError('invalid interpreter ABI')
    if backend == 'ascend':
        _resolve_ascend_cxx_toolchain(env, home, python, abi)
    return home, sdk, env, abi


def _cmake_inputs(backend, sdk, python, abi, soc, target_name):
    suffix = abi['suffix']
    rules = next((str(p) for base in (platform.machine() + '-linux', 'compiler', 'tools')
                  if (p := Path(sdk) / base / 'tikcpp/ascendc_kernel_cmake/ascendc.cmake').is_file()), '')

    def sub(pkg, rel):
        return str(Path(abi[pkg]) / rel) if pkg in abi else ''

    values = dict(Python3_EXECUTABLE=python, KANON_PYTHON_EXECUTABLE=python, KANON_PYTHON_INCLUDE_DIR=abi['include'],
                  KANON_PYTHON_EXT_SUFFIX=suffix, KANON_TARGET_NAME=target_name, KANON_BACKEND=backend,
                  KANON_SOC_VERSION=soc, SOC_VERSION=soc, KANON_SDK_ROOT=sdk, CMAKE_BUILD_TYPE='Release',
                  CXX11_ABI=str(abi['abi']), KANON_TORCH_CXX11_ABI=str(abi['abi']),
                  KANON_TORCH_CMAKE_PREFIX_PATH=sub('torch', 'share/cmake'), KANON_TORCH_LIB_DIR=sub('torch', 'lib'),
                  KANON_TORCH_INCLUDE_DIRS=';'.join(filter(None, (sub('torch', 'include'), sub('torch', 'include/torch/csrc/api/include')))),
                  KANON_TORCH_NPU_INCLUDE_DIR=sub('torch_npu', 'include'), KANON_TORCH_NPU_LIB_DIR=sub('torch_npu', 'lib'),
                  KANON_PYBIND11_INCLUDE_DIR=sub('pybind11', 'include'))
    if backend == 'ascend':
        values.update(KANON_ASCEND_HOME=sdk, ASCEND_HOME_PATH=sdk, ASCEND_CANN_PACKAGE_PATH=sdk,
                      ASCEND_PYTHON_EXECUTABLE=python, RUN_MODE='npu',
                      KANON_ASCENDC_CMAKE=rules, KANON_ASCENDC_RULES=rules)
    elif soc:
        values['CMAKE_CUDA_ARCHITECTURES'] = soc.removeprefix('sm_')
    return values


class _CMakeError(ValueError):
    def __init__(self, stage, diagnostic):
        self.stage = stage
        super().__init__(diagnostic)


def _cmake_target(sources, config, build, values, home, env, abi, start, timeout, *, isolated, wrapper=None):
    python = values['Python3_EXECUTABLE']
    backend = values['KANON_BACKEND']
    target_name = values['KANON_TARGET_NAME']
    suffix = abi['suffix']
    paths = [sources, config, Path(abi['prefix']), *(Path(abi[n]) for n in ('torch', 'torch_npu', 'pybind11') if n in abi)]
    if wrapper:
        paths.append(config.parent / 'kanon_ascendc.cmake')
    if home.is_dir():
        paths.extend(dict.fromkeys((home, home.resolve())))
    driver_root = Path('/usr/local/Ascend/driver')
    if backend == 'ascend' and driver_root.is_dir():
        paths.append(driver_root)
    if backend == 'ascend' and isolated:
        paths.extend(p for p in _ascend_cxx_binds(env, sources, build) if p not in paths)
    python_root = Path(shutil.which(python) or python).resolve().parent.parent
    if python_root != Path(abi['prefix']):
        paths.append(python_root)
    parallel = os.getenv('CMAKE_BUILD_PARALLEL_LEVEL') or '1'
    env.update(HOME=str(build), TMPDIR=str(build), CMAKE_BUILD_PARALLEL_LEVEL=parallel)
    cmake = shutil.which('cmake', path=env.get('PATH')) or shutil.which('cmake') or 'cmake'
    cmake_bin = Path(cmake)
    if cmake_bin.is_file():
        cmake = str(cmake_bin.resolve())
        cmake_root = Path(cmake).parent.parent
        if cmake_root != Path('/') and cmake_root not in paths:
            paths.append(cmake_root)
    commands = ([cmake, '-S', str(sources), '-B', str(build), '-C', str(config)],
                [cmake, '--build', str(build), '--target', target_name, '--parallel', parallel])
    for stage, command in zip(('configure', 'build'), commands):
        remain = timeout - (time.monotonic() - start)
        if remain <= 0:
            raise TimeoutError('native build timed out')
        if isolated:
            done = sandbox.run_isolated_subprocess(command, cwd=build, env=env, ro_binds=paths,
                                                   rw_binds=[build], allow_network=False, timeout=remain)
        else:
            done = subprocess.run(command, cwd=build, env=env, capture_output=True, text=True,
                                  errors='replace', timeout=remain)
        if done.returncode:
            raise _CMakeError(stage, (done.stderr + '\n' + done.stdout).strip() or 'CMake failed')
    matches = [p.relative_to(build) for p in build.rglob('*.so') if p.name in
               (target_name + suffix, target_name + '.so', 'lib' + target_name + '.so')]
    if len(matches) != 1:
        raise ValueError('expected one target library')
    fd = open_directory(build)
    try:
        data = read_regular_at(fd, matches[0].as_posix(), max_bytes=1 << 30)
    finally:
        os.close(fd)
    return data, done.isolation_mode if isolated else None


class BuildCheckError(ValueError):
    """Public preflight errors must not contain compiler logs or absolute paths."""

    def __init__(self, code, hint):
        self.code = code
        super().__init__(hint)


def evaluator_python(command):
    """Only the built-in evaluator entry points have the Python launcher contract."""
    args = command[2:] if command[1:2] and command[1] == '-B' else command[1:]
    if len(args) >= 2 and args[0] == '-m' and args[1] in (
            'kanon_bench.eval.dispatcher', 'kanon_bench.eval.suites.aten_bench.suite'):
        return command[0]
    return None


def check_triton_ascend(python_executable=None, *, timeout=30.0):
    """Inspect the evaluator's driver registry without initializing a device."""
    script = """try:
    from triton.backends import backends
except ModuleNotFoundError as exc:
    raise SystemExit(42 if exc.name in ('triton', 'triton.backends') else 43)
except (ImportError, RuntimeError, OSError):
    raise SystemExit(43)
backend = backends.get('ascend')
if backend is None or not backend.driver or not backend.compiler:
    raise SystemExit(42)
print('KANON_TRITON_ASCEND_OK', flush=True)
"""
    env = {key: val for key, val in os.environ.items() if key in sandbox._ENV and key != 'PYTHONPATH'}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            env.update(TMPDIR=tmp, HOME=tmp, TRITON_CACHE_DIR=tmp)
            result = subprocess.run([str(python_executable or sys.executable), '-B', '-s', '-c', script],
                                    cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        raise BuildCheckError('triton_ascend_probe_failed', 'Check the evaluator Python launcher.') from None
    if result.returncode == 43:
        raise BuildCheckError('triton_ascend_import_failed',
                              'Check the driver package dependencies and shared libraries in the evaluator Python.')
    if result.returncode == 42:
        raise BuildCheckError('triton_ascend_backend_unavailable',
                              'Select an evaluator Python with a registered Ascend Triton compiler and driver.')
    if result.returncode or b'KANON_TRITON_ASCEND_OK' not in result.stdout:
        raise BuildCheckError('triton_ascend_probe_failed', 'Check the evaluator Python launcher.')


def check_native_build(*, backend='cpu', python_executable=None, cann_root=None, timeout=60.0) -> str:
    """Compile a public host DSO without loading it, querying a device or populating the candidate cache.

    CPU checks the C toolchain typical of JIT launchers. Ascend uses the native
    CMake template's host branch. A separate cold device build verifies kernel generation.
    """
    if backend not in ('cpu', 'ascend') or timeout <= 0:
        raise ValueError('expected cpu or ascend and a positive build timeout')
    start = time.monotonic()
    python = str(python_executable or sys.executable)
    try:
        home, sdk, env, abi = _compiler_inputs(backend, cann_root, python, timeout, host_only=True)
        major, minor = abi['version']
        if type(major) is not int or type(minor) is not int:
            raise ValueError('invalid Python version')
    except subprocess.TimeoutExpired:
        raise BuildCheckError('build_probe_timeout', 'The selected Python failed to report its ABI in time.') from None
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        raise BuildCheckError('build_probe_failed', 'Check the selected Python and its runtime libraries.') from None
    header = Path(abi['include'])
    if not (header / 'Python.h').is_file():
        raise BuildCheckError('build_python_headers_missing', 'Install development headers for the selected Python.')
    code = f'''#include <Python.h>
#if PY_MAJOR_VERSION != {major} || PY_MINOR_VERSION != {minor}
#error mismatched Python headers
#endif
int probe(void) {{ return PY_VERSION_HEX; }}
'''
    try:
        with tempfile.TemporaryDirectory(dir='/tmp', prefix='kanon-build-check-') as tmp:
            work = Path(tmp)
            work.chmod(0o711)
            build, sources = work / 'build', work / 'src'
            build.mkdir(mode=0o700)
            sandbox.prepare_rw_dir(build, 'cpu')
            sources.mkdir()
            sources.chmod(0o755)
            if backend == 'cpu':
                compiler = shlex.split(env.get('CC', ''))
                if not compiler:
                    compiler = [cc for cc in ('gcc', 'cc', 'clang') if shutil.which(cc)][:1]
                if not compiler or not shutil.which(compiler[0]):
                    raise BuildCheckError('build_compiler_missing', 'Check CC and the host C compiler.')
                probe = sources / 'probe.c'
                probe.write_text(code)
                probe.chmod(0o444)
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError
                done = sandbox.run_isolated_subprocess(
                    [*compiler, '-I', str(header), '-fPIC', '-shared', str(probe), '-o', 'probe.so'],
                    cwd=build, env=dict(env, HOME=str(build), TMPDIR=str(build)), ro_binds=[sources, header],
                    rw_binds=[build], timeout=remaining)
                output = build / 'probe.so'
                if done.returncode or output.is_symlink() or not output.is_file():
                    raise BuildCheckError('build_host_link_failed', 'Check the build account, C headers and linker.')
                elf_device_evidence(output)
                return done.isolation_mode

            if not shutil.which('cmake', path=env.get('PATH')):
                raise BuildCheckError('build_cmake_missing', 'Install CMake or fix the compiler environment.')
            values = _cmake_inputs(backend, sdk, python, abi, '', 'kanon_host_probe')
            if not values['KANON_ASCENDC_CMAKE']:
                raise BuildCheckError('build_ascend_rules_missing', 'Check CANN and its AscendC CMake rules.')
            if 'torch' not in abi or 'torch_npu' not in abi:
                raise BuildCheckError('build_torch_missing', 'Check torch and torch_npu in the selected Python.')
            config = work / 'kanon_toolchain.cmake'
            config.write_text(_settings(values))
            project = sources / 'CMakeLists.txt'
            project.write_text(ASCENDC_CMAKELISTS_TEMPLATE + '''
file(READ "${KANON_ASCENDC_CMAKE}" rules LIMIT 1)
target_link_options(${op} PRIVATE "-Wl,-z,defs")
''')
            source = sources / 'probe.cpp'
            source.write_text(code + f'''
#include <c10/util/Exception.h>
#include <acl/acl.h>
static_assert(_GLIBCXX_USE_CXX11_ABI == {abi['abi']});
void host_probe() {{ TORCH_CHECK(Py_IsInitialized(), std::string("host probe")); }}
''')
            for path in (config, project, source):
                path.chmod(0o444)
            data, mode = _cmake_target(sources, config, build, values, home, env, abi, start, timeout, isolated=True)
            _elf(data)
            return mode
    except BuildCheckError:
        raise
    except (TimeoutError, subprocess.TimeoutExpired):
        raise BuildCheckError('build_timeout', 'The isolated native build exceeded its time limit.') from None
    except (OSError, RuntimeError, subprocess.SubprocessError):
        raise BuildCheckError('build_isolation_unavailable', 'Check the compiler account and sandbox.') from None
    except _CMakeError as exc:
        if exc.stage == 'configure':
            raise BuildCheckError('build_configure_failed', 'Check CMake, C++, Python and Torch development files.') from None
        raise BuildCheckError('build_host_link_failed', 'Check CANN headers, the Torch C++ ABI and linker.') from None
    except ValueError:
        raise BuildCheckError('build_host_link_failed', 'Check CMake, the compiler and runtime development libraries.') from None


def build_native_extension(source_dir: Path, *, backend: str, target_name: str = 'kanon_op',
                           cache_root: Path | None = None, trust_custom_cmake: bool = True,
                           cann_root: Path | None = None, soc_version: str | None = None,
                           python_executable: str | None = None, timeout: float = 600.0,
                           isolated: bool = True) -> dict[str, Any]:
    """Build a native extension. Only an already-isolated worker should pass isolated=False."""
    start = time.monotonic()
    source_root = None
    result = dict(ok=False, so_path=None, so_sha256=None, cache_key=None, soc_version=None, cache_hit=False, custom_cmake=False,
                  has_ascend_kernel=False, has_cuda_kernel=False, elf_evidence=None, compiler_diagnostic='')
    try:
        if backend not in ('ascend', 'cuda') or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', target_name):
            raise ValueError('invalid build target')
        root = native_build_cache_dir(cache_root)
        if root.resolve().is_relative_to(source_dir.resolve()):
            raise ValueError('build cache overlaps source')
        _prepare_build_cache(root)
        python = python_executable or sys.executable
        home, sdk, env, abi = _compiler_inputs(backend, cann_root, python, timeout,
                                               host_only=backend == 'ascend' and bool(soc_version))
        suffix = abi['suffix']
        if backend == 'ascend':
            soc = (soc_version or abi.get('soc') or _probe_ascend_soc(sdk) or os.getenv('SOC_VERSION')
                   or _fallback_ascend_soc(home, env, timeout))
        else:
            soc = soc_version or os.getenv('CUDAARCHS', '')
        result['soc_version'] = soc
        sdk_ver = detect_cann_version(sdk) if backend == 'ascend' else None
        version_file = Path(sdk) / 'version.json'
        sdk_ver = sdk_ver or (sha256_file(version_file) if version_file.is_file() else 'unknown')
        values = _cmake_inputs(backend, sdk, python, abi, soc, target_name)
        rules = values.get('KANON_ASCENDC_RULES')
        template = ASCENDC_CMAKELISTS_TEMPLATE if backend == 'ascend' else CUDA_CMAKELISTS_TEMPLATE
        with ExitStack() as stack:
            workspace = tempfile.TemporaryDirectory(dir='/tmp' if isolated else root,
                                                    prefix='kanon-build-' if isolated else 'source-')
            work = Path(stack.enter_context(workspace))
            sources = work / 'src'
            sources.mkdir()
            # The exception handler runs after the temporary tree is removed.
            source_root = _source_root_paths(sources)
            files = _native_files(source_dir, sources)
            custom = result['custom_cmake'] = 'CMakeLists.txt' in files
            if not trust_custom_cmake and any(Path(n).name.lower() == 'cmakelists.txt' or n.lower().endswith('.cmake') for n in files):
                raise ValueError('custom CMake not permitted')
            digest = _source_key(files, backend, soc, sdk_ver, suffix, abi['abi'])
            settings = _settings(values)
            tools = {}
            for tool in ('cmake', env.get('CXX', 'c++'), 'nvcc' if backend == 'cuda' else 'bisheng'):
                path = shutil.which(tool, path=env.get('PATH'))
                if path:
                    info = os.stat(path)
                    tools[path] = [info.st_size, info.st_mtime_ns]
            build_env = {k: env[k] for k in ('CC', 'CXX', 'CUDACXX', 'CMAKE_PREFIX_PATH', 'CPATH',
                         'CPLUS_INCLUDE_PATH', 'LIBRARY_PATH', 'ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME',
                         'ASCEND_OPP_PATH', 'CUDA_HOME', 'CUDA_PATH') if k in env}
            wrapper = ('include("${KANON_ASCENDC_RULES}")\n' + _ASCEND_ABI
                       if custom and backend == 'ascend' and rules else None)
            key = sha256_json([digest, settings, abi, tools, build_env, platform.machine(), wrapper if custom else template])
            result['cache_key'] = key
            cache = root / key
            _prepare_build_cache(cache)
            lock = stack.enter_context((cache / 'build.lock').open('ab'))
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remain = timeout - (time.monotonic() - start)
                    if remain <= 0:
                        raise TimeoutError('native build timed out waiting for cache lock')
                    time.sleep(min(0.05, remain))
            out = cache / (target_name + suffix)
            if out.exists():
                evidence = elf_device_evidence(out)
                result['cache_hit'] = True
            else:
                if not custom:
                    # The isolated compiler runs under a different UID, even when
                    # the controller creates private files with umask 077.
                    project = sources / 'CMakeLists.txt'
                    project.write_text(template)
                    project.chmod(0o444)
                config = work / 'kanon_toolchain.cmake'
                if wrapper:
                    include = work / 'kanon_ascendc.cmake'
                    include.write_text(wrapper)
                    include.chmod(0o444)
                    settings = _settings({**values, 'KANON_ASCENDC_CMAKE': str(include)})
                config.write_text(settings)
                config.chmod(0o444)
                work.chmod(0o711)
                for path in (sources, *sources.rglob('*')):
                    if path.is_dir():
                        path.chmod(0o755)
                if isolated:
                    build = work / 'build'
                    build.mkdir(mode=0o700)
                    sandbox.prepare_rw_dir(build, 'cpu')
                else:
                    build = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=cache, prefix='build-')))
                data, _ = _cmake_target(sources, config, build, values, home, env, abi, start, timeout,
                                        isolated=isolated, wrapper=wrapper)
                evidence = _elf(data)
                if not evidence[f'has_{backend}_kernel']:
                    raise ValueError('target has no device ELF evidence')
                atomic_write_bytes(out, data, mode=0o555)
            if not evidence[f'has_{backend}_kernel']:
                raise ValueError('cached target has no device ELF evidence')
            result.update(ok=True, so_path=str(out), so_sha256=sha256_file(out), elf_evidence=evidence,
                          has_ascend_kernel=evidence['has_ascend_kernel'], has_cuda_kernel=evidence['has_cuda_kernel'])
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result['compiler_diagnostic'] = _diagnostic(str(exc), source_root=source_root)
    return {**result, 'compile_ms': (time.monotonic() - start) * 1000}
