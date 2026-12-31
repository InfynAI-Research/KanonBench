"""Source screening and judge-side inspection of mapped native libraries."""
import ast
import base64
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from .builder import _elf, _regular_bytes

MAX_CANDIDATE_FILES = 1024
MAX_CANDIDATE_FILE_BYTES = 16 << 20
MAX_CANDIDATE_TOTAL_BYTES = 64 << 20
_CANDIDATE_LIMIT = 'candidate exceeds size or file count limit'

_BINARY = {'.so', '.o', '.a', '.bin', '.elf', '.cubin', '.ptx', '.fatbin', '.pyc'}
_CPP_EXT = {'.cpp', '.cc', '.cxx', '.c', '.h', '.hpp', '.hh', '.hxx', '.inc', '.inl', '.ipp', '.asc', '.cce', '.cu', '.cuh'}
_TRITON_RUNTIME_DSO = re.compile(
    r'(?:npu_utils|cuda_utils|hip_utils|__triton_launcher|launcher(?:_[^/]+)?)(?:\.[^/]+)?\.so')
_PRIVATE = re.compile(r'hidden[_-]?eval|judge[_-]?(?:private|hidden)|(?:hidden|private)[_-]?inputs?|'
                      r'eval_spec\.json|configs[/\\]local\b|(?:^|[/\\])(?:judge|hidden|eval|golden)[/\\]|'
                      r'[/\\](?:judge|hidden|eval|golden)$', re.I)

_CPP_COMPUTE_CALL_RE = re.compile(
    r'\b(?:at|torch)\s*::\s*(?:native\s*::\s*|nn\s*::\s*functional\s*::\s*)?'
    r'(?:matmul|addmm|bmm|mm|mv|dot|linear|einsum|conv1d|conv2d|conv3d|'
    r'scaled_dot_product_attention|softmax|log_softmax|layer_norm|rms_norm|group_norm|batch_norm|dropout|'
    r'sum|mean|prod|var|std|norm|max|min|maximum|minimum|argmax|argmin|topk|sort|argsort|cumsum|cumprod|'
    r'add|sub|mul|div|floor_divide|remainder|fmod|pow|exp|log|log2|log10|sqrt|rsqrt|'
    r'relu|silu|gelu|sigmoid|tanh|sin|cos|abs|neg|clamp|where|masked_fill|cat|stack|'
    r'gather|scatter|scatter_add|scatter_reduce|index_select|repeat_interleave|arange|clone)'
    r'\s*(?:<[^<>]*>\s*)?\('
)
_CPP_CANN_DELEGATION_RE = re.compile(
    r'\b(?:EXEC_NPU_CMD|aclnn[A-Z]\w*|aclop[A-Z]\w*|acl_op_\w+|'
    r'at_npu\s*::\s*native\s*::\s*npu_\w+|ADD_TO_LAUNCHER_LIST_AICORE)\b'
)
_CPP_BYPASS_RE = re.compile(
    r'\b(?:ACL_MEMCPY_DEVICE_TO_HOST|ACL_MEMCPY_DEVICE_TO_DEVICE|ACL_MEMCPY_HOST_TO_DEVICE|'
    r'ExcludeDispatchKeyGuard|ForceDispatchKeyGuard|IncludeDispatchKeyGuard|'
    r'AutoDispatchBelowADInplaceOrView|AutoDispatchBelowAutograd|AutoDispatchBelowPython|'
    r'DispatchKey\s*::\s*(?:Python|PythonTLSSnapshot)|c10\s*::\s*Dispatcher\s*::\s*singleton)\b'
    r'|\b(?:dlopen|dlsym|pthread_create)\s*\('
    r'|\bstd\s*::\s*(?:j?thread|async)\b'
)

_PY_DISPATCH_BYPASSES = frozenset({
    '_DisableTorchDispatch', 'torch._C._DisableTorchDispatch',
    'no_dispatch', 'torch.utils._mode_utils.no_dispatch',
    '_disable_current_modes', 'torch.utils._python_dispatch._disable_current_modes',
})
ZERO_INIT_OPS = frozenset({'zeros', 'zeros_like', 'new_zeros', 'zero_'})
ZERO_FILL_TARGETS = ZERO_INIT_OPS | {'zero', 'full', 'full_like', 'new_full', 'fill', 'fill_'}
_PY_ALLOCATION_VIEW_OPS = ZERO_INIT_OPS | frozenset({
    'empty', 'empty_like', 'empty_strided', 'new_empty', 'new_empty_strided',
    'view', '_unsafe_view', 'reshape', 'permute', 'transpose', 't',
    'squeeze', 'unsqueeze', 'expand', 'slice', 'select', 'narrow', 'as_strided', 'as_strided_',
    'alias', 'detach', 'detach_', 'flatten', 'unflatten', 'movedim', 'diagonal',
    'split', 'split_with_sizes', 'chunk', 'unbind', '_pin_memory',
    'copy_', '_to_copy', 'lift_fresh', 'lift_fresh_copy',
})


def _strip_cpp_comments_and_strings(source: str) -> str | None:
    """Scan once, returning None for an unterminated comment or literal."""
    out = StringIO()
    i = 0
    while i < len(source):
        ch = source[i]
        if ch == '/' and source.startswith('//', i):
            i = source.find('\n', i + 2)
            if i < 0:
                break
        elif ch == '/' and source.startswith('/*', i):
            end = source.find('*/', i + 2)
            if end < 0:
                return None
            out.write('\n' * source.count('\n', i, end) or ' ')
            i = end + 2
        elif ch == 'R' and source.startswith('R"', i):
            start = i + 2
            opening = source.find('(', start, start + 17)  # At most 16 delimiter characters.
            if opening < 0:
                return None
            delim = source[start:opening]
            if any(c.isspace() or c in ')\\' for c in delim):
                return None
            closing = ')' + delim + '"'
            end = source.find(closing, opening + 1)
            if end < 0:
                return None
            out.write('""')
            i = end + len(closing)
        elif ch in ('"', "'"):
            i += 1
            while i < len(source) and source[i] != ch:
                if source[i] in '\r\n':
                    return None
                if source[i] == '\\':
                    i += 1
                    if source.startswith('\r\n', i):
                        i += 1
                i += 1
            if i >= len(source):
                return None
            out.write(ch * 2)
            i += 1
        else:
            out.write(ch)
            i += 1
    return out.getvalue()


def _screen_cpp(source: str, reasons: set[str], *, forbid_native_target: str | None = None,
                forbid_compute_delegation: bool = False) -> None:
    if _PRIVATE.search(source):
        reasons.add('private path literal')
    code = _strip_cpp_comments_and_strings(source)
    if code is None:
        reasons.add('unterminated C++ comment or literal')
        return
    if forbid_native_target:
        parts = forbid_native_target.split('.')
        target_op = parts[1] if len(parts) >= 2 else parts[0]
        if re.search(rf'\b(?:at|torch|at_npu\s*::\s*native)\s*::\s*(?:npu_)?{re.escape(target_op)}\b', code):
            reasons.add('direct call to restricted native target')
    if not forbid_compute_delegation:
        return
    if _CPP_COMPUTE_CALL_RE.search(code):
        reasons.add('disallowed C++ framework call')
    if _CPP_CANN_DELEGATION_RE.search(code):
        reasons.add('disallowed CANN/torch_npu built-in delegation')
    if (re.search(r'\bOpCommand\b', code) and re.search(r'\.Name\s*\(', code)
            and re.search(r'\.Run\s*\(', code)):
        reasons.add('disallowed OpCommand dispatch')
    if _CPP_BYPASS_RE.search(code):
        reasons.add('disallowed raw ACL copy, dynamic loading or dispatch bypass')


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted(node.value) + '.' + node.attr
    return ''


def _screen(tree, imports, calls, reasons, native_calls=(), *, forbid_compute_delegation: bool = False,
            allowed_ops=_PY_ALLOCATION_VIEW_OPS):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.ImportFrom):
                    full = '.'.join(filter(None, (node.module, alias.name)))
                    local, target = alias.asname or alias.name, full
                else:
                    full = alias.name
                    local = alias.asname or full.partition('.')[0]
                    target = full if alias.asname else local
                aliases.setdefault(local, set()).add(target)
                if alias.name == '*' or any(full == d or full.startswith(d + '.') for d in imports):
                    reasons.add('denied import')
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            literal = node.value if isinstance(node.value, str) else node.value.decode(errors='replace')
            if _PRIVATE.search(literal):
                reasons.add('private path literal')
    for node in ast.walk(tree):
        is_call = isinstance(node, ast.Call)
        if is_call or isinstance(node, (ast.Name, ast.Attribute)):
            name = _dotted(node.func if is_call else node)
            head, dot, rest = name.partition('.')
            candidates = (name, *(a + dot + rest for a in aliases.get(head, ())))
            for full in candidates:
                if is_call and full in native_calls:
                    reasons.add('direct call to restricted native target')
                if full in calls or full.removeprefix('builtins.') in calls:
                    reasons.add('denied callable')
                if forbid_compute_delegation and full in _PY_DISPATCH_BYPASSES:
                    reasons.add('disallowed Python dispatch bypass')
                if is_call and forbid_compute_delegation:
                    if full.startswith('torch.nn.functional.'):
                        reasons.add('disallowed PyTorch compute call')
                    elif full.startswith('torch_npu.npu_'):
                        reasons.add('disallowed torch_npu compute call')
                    elif full.startswith(('torch.ops.aten.', 'torch.ops.npu.', 'torch.ops.prims.')):
                        op_name = full.split('.', 4)[3]
                        if op_name not in allowed_ops:
                            reasons.add('disallowed PyTorch compute call')


def stage_source_tree(source, dest):
    """Copy single-link regular files through pinned source directories."""
    source = Path(source)
    if source.name in ('.git', '__pycache__') or source.is_symlink():
        raise ValueError('invalid source root')
    file_count = total_bytes = 0

    def stage(fd, directory):
        nonlocal file_count, total_bytes
        directory.mkdir(mode=0o755)
        for name in os.listdir(fd):
            if name in ('.git', '__pycache__'):
                raise ValueError('candidate metadata directory')
            src = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
            try:
                info = os.fstat(src)
                path = directory / name
                if stat.S_ISDIR(info.st_mode):
                    stage(src, path)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    limit = min(MAX_CANDIDATE_FILE_BYTES, MAX_CANDIDATE_TOTAL_BYTES - total_bytes)
                    if file_count >= MAX_CANDIDATE_FILES or info.st_size > limit:
                        raise ValueError(_CANDIDATE_LIMIT)
                    file_count += 1
                    written = 0
                    with os.fdopen(src, 'rb', closefd=False) as stream, path.open('xb') as out:
                        while chunk := stream.read(min(1 << 20, limit - written + 1)):
                            if written + len(chunk) > limit:
                                raise ValueError(_CANDIDATE_LIMIT)
                            out.write(chunk)
                            written += len(chunk)
                    total_bytes += written
                else:
                    raise ValueError('unsafe candidate file')
            finally:
                os.close(src)
    fd = os.open(source, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        stage(fd, dest)
    finally:
        os.close(fd)


def static_guard_tree(candidate_dir: Path, *, allow_cmake: bool = False, denied_imports: Sequence[str] = (),
                      denied_calls: Sequence[str] = (), allow_ctypes: bool = False,
                      forbid_native_target: str | None = None,
                      forbid_compute_delegation: bool = False) -> list[str]:
    imports = {'subprocess', 'socket', 'http', 'urllib', 'multiprocessing', 'importlib', *denied_imports}
    if not allow_ctypes:
        imports.update(('ctypes', 'cffi'))
    if forbid_compute_delegation:
        imports.update(('threading', '_thread', 'concurrent', 'concurrent.futures', 'asyncio'))
    calls = {'eval', 'exec', '__import__', 'os.system', 'os.popen', *denied_calls}
    native_calls = ()
    allowed_ops = _PY_ALLOCATION_VIEW_OPS
    if forbid_native_target:
        parts = forbid_native_target.split('.')
        ns, op = parts[:2] if len(parts) >= 2 else ('aten', parts[0])
        native_calls = (f'torch.ops.{forbid_native_target}', f'torch.ops.{ns}.{op}', f'torch.{op}')
        if op in ZERO_FILL_TARGETS:
            allowed_ops -= ZERO_INIT_OPS
    reasons = set()
    file_count = total_bytes = 0
    if candidate_dir.name in ('.git', '__pycache__') or candidate_dir.is_symlink() or not candidate_dir.is_dir():
        return ['invalid submission root']
    def onerror(exc):
        raise exc
    try:
        for directory, dirs, names, fd in os.fwalk(candidate_dir, follow_symlinks=False, onerror=onerror):
            relative = Path(directory).relative_to(candidate_dir)
            for name in (*dirs, *names):
                if _PRIVATE.search(f'/{relative / name}/'):
                    reasons.add('private path in submission')
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if name in ('.git', '__pycache__') or stat.S_ISLNK(info.st_mode):
                    reasons.add('metadata or symbolic link in submission')
                elif stat.S_ISDIR(info.st_mode):
                    continue
                elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    reasons.add('non-regular or multiply linked submission file')
                else:
                    file_count += 1
                    limit = min(MAX_CANDIDATE_FILE_BYTES, MAX_CANDIDATE_TOTAL_BYTES - total_bytes)
                    total_bytes += info.st_size
                    if file_count > MAX_CANDIDATE_FILES or info.st_size > limit:
                        reasons.add(_CANDIDATE_LIMIT)
                        continue
                    ext = Path(name).suffix.lower()
                    if ext in _BINARY or '.so.' in name.lower():
                        reasons.add('precompiled artifact')
                        continue
                    cmake = ext == '.cmake' or name.lower() == 'cmakelists.txt'
                    if cmake and not allow_cmake:
                        reasons.add('unapproved CMake file')
                    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
                    with os.fdopen(os.open(name, flags, dir_fd=fd), 'rb') as stream:
                        opened = os.fstat(stream.fileno())
                        if (not os.path.samestat(info, opened) or not stat.S_ISREG(opened.st_mode)
                                or opened.st_nlink != 1):
                            reasons.add('unsafe or replaced submission file')
                            continue
                        if opened.st_size > limit:
                            reasons.add(_CANDIDATE_LIMIT)
                            continue
                        data = stream.read(limit + 1)
                    total_bytes += max(0, len(data) - info.st_size)
                    if len(data) > limit:
                        reasons.add(_CANDIDATE_LIMIT)
                        continue
                    if data.startswith((b'\x7fELF', b'!<arch>\n')):
                        reasons.add('precompiled artifact')
                    elif ext == '.py':
                        _screen(ast.parse(data), imports, calls, reasons, native_calls, allowed_ops=allowed_ops,
                                forbid_compute_delegation=forbid_compute_delegation)
                    elif ext in _CPP_EXT:
                        _screen_cpp(data.decode('utf-8', 'replace'), reasons,
                                    forbid_native_target=forbid_native_target,
                                    forbid_compute_delegation=forbid_compute_delegation)
                    elif _PRIVATE.search(data.decode('utf-8', 'replace')):
                        reasons.add('private path literal')
    except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError):
        reasons.add('unreadable or invalid source tree')
    return sorted(reasons)


def _read_mapped(root, rel):
    if not rel.parts or '..' in rel.parts:
        raise ValueError('invalid mapped library path')
    with ExitStack() as stack:
        fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        for part in rel.parts[:-1]:
            fd = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
        return _regular_bytes(os.open(rel.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd))


class _EvidenceError(ValueError):
    """A fixed, path-free diagnostic suitable for publication."""


def _read_proc_maps(worker_pid: int, *, maps_fd: int | None = None) -> str:
    path = Path(f'/proc/{worker_pid}/maps')
    if maps_fd is None:
        return path.read_text()
    if os.readlink(f'/proc/self/fd/{maps_fd}') != str(path):
        raise _EvidenceError('incorrect worker maps descriptor')
    os.lseek(maps_fd, 0, os.SEEK_SET)
    data = bytearray()
    limit = 16 << 20
    while chunk := os.read(maps_fd, min(65536, limit + 1 - len(data))):
        data.extend(chunk)
        if len(data) > limit:
            raise _EvidenceError('worker maps exceeded size limit')
    return os.fsdecode(bytes(data))


def _mapped_libraries(lines, approved):
    mapped = {}
    for line in lines:
        fields = line.split(None, 5)
        if len(fields) != 6 or 'x' not in fields[1]:
            continue
        path = Path(fields[5].removesuffix(' (deleted)'))
        if not re.search(r'\.so(?:\.|$)', path.name) or not approved(path):
            continue
        if fields[5].endswith(' (deleted)'):
            raise _EvidenceError('deleted candidate mapping')
        major, minor = (int(n, 16) for n in fields[3].split(':'))
        identity = os.makedev(major, minor), int(fields[4])
        if mapped.setdefault(identity, path) != path:
            raise _EvidenceError('ambiguous library mapping')
    return mapped


def attest_runtime_dsos(reported_dsos: Sequence[Mapping[str, Any]], *, candidate_root: Path | None,
                        build_cache_dir: Path | None = None, worker_pid: int | None = None,
                        jail_root: Path | None = None, maps_fd: int | None = None,
                        extra_roots: Sequence[Path] = (), triton_cache_dir: Path | None = None,
                        candidate_jit: bool = False) -> dict[str, Any]:
    verified, native_evidence, failures = [], [], []
    triton_root = Path(triton_cache_dir).absolute() if triton_cache_dir is not None else None
    roots = []
    for host, alias in ((candidate_root, 'candidate'), (build_cache_dir, 'kanon-build')):
        paths = [Path(host).absolute()] if host is not None else []
        if jail_root is not None:
            paths.insert(0, jail_root.absolute() / alias)
        for root in paths:
            roots.append((root, root))
            roots.append((Path('/') / alias, root))
    for path in extra_roots:
        root = Path(path).absolute()
        roots.append((root, root))
        if jail_root is not None and root.is_relative_to(jail_root.absolute()):
            roots.append((Path('/') / root.relative_to(jail_root.absolute()), root))
    def locations(path):
        for prefix, root in roots:
            if path.is_relative_to(prefix):
                yield root, path.relative_to(prefix)
    try:
        if type(worker_pid) is not int or worker_pid <= 0:
            raise _EvidenceError('live worker pid required')
        maps = _read_proc_maps(worker_pid, maps_fd=maps_fd).splitlines()
        if not maps:
            raise _EvidenceError('empty worker maps')
        mapped = _mapped_libraries(maps, lambda path: any(locations(path)))
        seen = set()
        for row in reported_dsos:
            path = Path(row['path'])
            for root, rel in locations(path):
                try:
                    data, info = _read_mapped(root, rel)
                except FileNotFoundError:
                    continue
                identity = info.st_dev, info.st_ino
                if identity not in mapped:
                    # Overlayfs can expose a virtual st_dev while maps names the backing device.
                    if os.major(info.st_dev) != 0:
                        continue
                    matches = [key for key, mapped_path in mapped.items()
                               if key[1] == info.st_ino and (root, rel) in locations(mapped_path)]
                    if len(matches) != 1:
                        continue
                    identity = matches[0]
                if (root, rel) not in locations(mapped[identity]):
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if (digest != row.get('sha256') or row.get('inode', info.st_ino) != info.st_ino or identity in seen):
                    raise _EvidenceError('reported library identity mismatch')
                evidence = _elf(data)
                verified.append({'name': rel.name, 'sha256': digest, 'inode': info.st_ino, **evidence})
                # Host-only cache helpers import launch APIs but do not attest a native kernel.
                host_path = root / rel
                if not (triton_root is not None and host_path.is_relative_to(triton_root)
                        and not evidence['device_sections']
                        and (candidate_jit or (len(host_path.relative_to(triton_root).parts) == 2
                                              and _TRITON_RUNTIME_DSO.fullmatch(rel.name)))):
                    native_evidence.append(evidence)
                seen.add(identity)
                break
            else:
                raise _EvidenceError('reported library not mapped from an approved root')
        if seen != set(mapped):
            raise _EvidenceError('unreported executable library mapping')
    except _EvidenceError as exc:
        failures.append(str(exc))
    except OSError as exc:
        failures.append(f'could not inspect runtime mapping (errno {exc.errno})')
    except (KeyError, TypeError, ValueError, OverflowError):
        failures.append('malformed library report, mapping or ELF')
    # Equality above includes the valid empty/empty case for Python and JIT operators.
    ok = not failures
    return {'runtime_verified': ok, 'dsos': verified if ok else [], 'errors': failures,
            **{k: ok and any(e[k] for e in native_evidence) for k in ('has_ascend_kernel', 'has_cuda_kernel')}}


def attest_triton_cache(cache_fd, hashes):
    """Match worker kernel hashes to metadata and an ELF in the pinned cache."""
    if not isinstance(hashes, list) or len(hashes) > 1024:
        raise ValueError('invalid Triton hash list')
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    def matches(fd, digest):
        for name in os.listdir(fd):
            if not name.endswith('.json'):
                continue
            with os.fdopen(os.open(name, flags, dir_fd=fd), 'rb') as f:
                info = os.fstat(f.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > (1 << 20):
                    raise ValueError('invalid Triton metadata')
                meta = json.loads(f.read((1 << 20) + 1))
            if isinstance(meta, dict) and meta.get('hash') == digest:
                for ext in ('.cubin', '.hsaco', '.npubin'):
                    try:
                        binary = os.open(name[:-5] + ext, flags, dir_fd=fd)
                    except FileNotFoundError:
                        continue
                    with os.fdopen(binary, 'rb') as f:
                        info = os.fstat(binary)
                        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size >= 64 and f.read(4) == b'\x7fELF':
                            return True
        return False
    verified = []
    for digest in hashes:
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-fA-F]{64}', digest):
            raise ValueError('invalid Triton cache hash')
        # Triton releases encode the same SHA-256 as hex, base32 or URL-safe base64.
        raw = bytes.fromhex(digest)
        for key in (digest, base64.b32encode(raw).decode().rstrip('='),
                    base64.urlsafe_b64encode(raw).decode().rstrip('=')):
            try:
                fd = os.open(key, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cache_fd)
            except FileNotFoundError:
                continue
            try:
                if matches(fd, digest):
                    verified.append(dict(hash=digest, verified=True))
                    break
            finally:
                os.close(fd)
        else:
            raise ValueError('missing Triton cache evidence')
    return verified


def detect_runtime_language(elf_evidence: Mapping[str, Any] | None, *, triton_kernels: Sequence[Mapping[str, Any]] = (),
                            backend: str = 'ascend') -> str:
    """Inputs must come from the trusted ELF inspector / runtime collector, not source declarations."""
    if backend not in ('ascend', 'cuda') or (elf_evidence or {}).get('runtime_verified') is False:
        return 'unknown'
    evidence = elf_evidence or {}
    native = evidence.get(f'has_{backend}_kernel') is True
    triton = any(k.get('verified') is True and isinstance(k.get('hash'), str) and k['hash'].strip() for k in triton_kernels)
    if native and triton:
        return 'hybrid'
    if native:
        return 'ascendc' if backend == 'ascend' else 'cuda-cpp'
    if triton:
        return 'triton-ascend' if backend == 'ascend' else 'triton'
    return 'unknown' if evidence.get('runtime_verified') is False or elf_evidence is None else 'pytorch'
