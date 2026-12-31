"""Judge-clocked eager calls and graph replays in persistent, counterbalanced isolated workers."""
from array import array
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext, suppress
import ctypes
from functools import wraps
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types

from kanon_bench.common import ascend_sampling
from kanon_bench.common.io import check_tolerance, require_finite_number, sha256_file
from . import ascend_timing, attestation, sandbox
from .builder import elf_device_evidence

_CHUNK = 1 << 20
_HEADER = 1 << 20
_MAX_ERROR = 4096
_MAX_KERNEL_CSV = 64 << 20
_DIGEST_CHUNK_BYTES = 32 << 20
# Renew the device/host clock alignment between calls after slow input transfers
# or full-output checks. Never extend a judge window to admit a late kernel.
_BATCH_SPAN_NS = 250_000_000
_CONTINUOUS_GAP_NS = 500_000
_MAX_PROFILER_CLOCK_OFFSET_NS = 500_000


def _signal_name(returncode):
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return f'SIG{-returncode}'


_DEVICE_CODE = re.compile(r'\b(?:507015|507035|EZ[0-9]{4}|E[0-9]{5})\b')
_DEVICE_ERROR = re.compile(r'\b(?:EZ[0-9]{4}|aicore exception|CUDA error)\b', re.I)
_ACCELERATOR = re.compile(r'\b(?:aclrt\w*|HCCL)\b', re.I)
_EXCEPTION = re.compile(r'\b(?:\w*(?:Error|Exception):|c10::Error\b|Traceback \(most recent call last\))')
_NOISE = re.compile(r'FunctionLoader\.cpp|NPUCachingAllocator\.cpp|SetPrecisionMode|frame #(?:[3-9]|\d{2,})\b')
_CANDIDATE_FRAME = re.compile(r'''File ["'](?:\./)?(?:[\w.-]+/)*[\w.-]+\.py["'], line \d+''')


def _extract_diagnostic_summary(error, exit_note, raw_stderr, *, env, max_chars=1500):
    """Rank scrubbed evidence before spending the public diagnostic budget."""
    devices, headlines, candidate_frames, frames, other = [], [], [], [], []
    previous = None
    for source in (error, raw_stderr):
        for line in sandbox._scrub(source, env).splitlines():
            line = line.strip()
            if not line or line == previous:
                continue
            previous = line
            device = _DEVICE_CODE.search(line) or _DEVICE_ERROR.search(line)
            headline = _EXCEPTION.search(line)
            if not (device or headline) and _NOISE.search(line):
                continue
            device = device or _ACCELERATOR.search(line)
            if device or headline:
                # Preserve the marker even after a long driver prefix.
                offset = (device or headline).start()
                if offset > min(300, max_chars // 2):
                    line = '... ' + line[max(0, offset - min(80, max_chars // 4)):]
                (devices if device else headlines).append(line)
            elif _CANDIDATE_FRAME.search(line):
                candidate_frames.append(line)
            elif line.startswith(('File ', 'frame #')):
                frames.append(line)
            else:
                other.append(line)
    parts, remaining = [], max_chars
    notes = [sandbox._scrub(exit_note, env)] if exit_note else []
    for line in notes + devices + headlines + (candidate_frames + frames)[:3] + other:
        if remaining <= 0:
            break
        limit = min(remaining, 600)
        if len(line) > limit:
            line = line[:limit - 3].rstrip() + '...' if limit > 3 else line[:limit]
        parts.append(line)
        remaining -= len(line) + 1
    return '\n'.join(parts)


# Bind class identities before loading a submission. Its __module__ and __name__
# alone cannot establish that a worker exception is a builtin.
_BUILTIN_ERRORS = {cls.__name__: cls for cls in (
    TypeError, RuntimeError, ValueError, MemoryError, KeyError, IndexError, AttributeError,
    NotImplementedError, AssertionError, ZeroDivisionError, OverflowError, OSError, ImportError,
    ModuleNotFoundError, SyntaxError, ArithmeticError, TimeoutError, FileNotFoundError,
    PermissionError, FloatingPointError, NameError, UnboundLocalError, RecursionError,
)}
_CAPTURE_CATEGORIES = frozenset({
    'timing_alignment_ambiguous', 'timing_alignment_unavailable', 'timing_boundary_crossing',
    'timing_candidate_dma', 'timing_collector_unavailable',
    'timing_export_count_mismatch', 'timing_export_failed', 'timing_incomplete_captures',
    'timing_invalid_evidence', 'timing_mismatched_device', 'timing_zero_kernel_duration',
})
_TIMING_SUMMARIES = {
    'timing_candidate_dma': 'candidate triggered unexpected Ascend DMA or D2H transfer under MSPTI timing',
    'timing_zero_kernel_duration': 'candidate executed zero measured device kernels',
    'timing_collector_unavailable': 'Ascend MSPTI timing collector unavailable or dropped records',
    'timing_export_failed': 'Ascend profiler timing export failed',
}
FORMAL_ERROR_CLASSES = _CAPTURE_CATEGORIES.union(_BUILTIN_ERRORS)


class UnsupportedCase(RuntimeError):
    status = 'unsupported'
    unsupported = True


MULTI_SLOT_BYTE_BUDGET = 512 << 20


def validate_timing(timing_mode='eager', graph_replay_steps=16, state_replay_mode=None):
    if timing_mode not in ('eager', 'graph_replay'):
        raise ValueError("timing_mode must be 'eager' or 'graph_replay'")
    if type(graph_replay_steps) is not int or not 1 <= graph_replay_steps <= 64:
        raise ValueError('graph_replay_steps must be an integer between 1 and 64')
    if state_replay_mode not in (None, 'trajectory', 'single_step', 'multi_slot'):
        raise ValueError("state_replay_mode must be None, 'trajectory', 'single_step' or 'multi_slot'")


def plan_multi_slot_steps(steps, writable_bytes, *, budget=MULTI_SLOT_BYTE_BUDGET, paired=True) -> int:
    if type(steps) is not int or steps < 1:
        raise ValueError('steps must be a positive integer')
    if type(writable_bytes) is not int or writable_bytes < 0:
        raise ValueError('writable_bytes must be a nonnegative integer')
    if type(budget) is not int or budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    if not paired or steps <= 1:
        return 1
    if writable_bytes == 0:
        return steps
    return min(steps, max(1, budget // writable_bytes))


def _validate_slot_count(slot_count):
    if type(slot_count) is not int or not 1 <= slot_count <= 64:
        raise ValueError('slot_count must be an integer between 1 and 64')


def timing_diverged(row, limit):
    value = row.get('timing_divergence')
    return type(value) in (int, float) and math.isfinite(value) and value > limit


def _recv(sock, size, deadline=None):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError('worker deadline exceeded')
            sock.settimeout(left)
        n = sock.recv_into(view)
        if not n:
            raise EOFError('worker channel closed')
        view = view[n:]
    return buf


def _json_frame(value):
    data = json.dumps(value, separators=(',', ':')).encode()
    if len(data) > _HEADER:
        raise ValueError('oversized wire header')
    return struct.pack('!I', len(data)) + data


def _send_json(sock, value):
    sock.sendall(_json_frame(value))


def _json(sock, deadline=None):
    size, = struct.unpack('!I', _recv(sock, 4, deadline))
    if size > _HEADER:
        raise ValueError('oversized wire header')
    return json.loads(_recv(sock, size, deadline))


class _WorkerCallError(RuntimeError):
    """Untrusted worker details, separate from judge-observed process metadata."""

    def __init__(self, data, arm_name, isolation_mode, *, command=None):
        self.error_class = data['error_class']
        self.error_module = data.get('error_module', '')
        self.diagnostic = data['message']
        self.capture = (command in (None, b'K', b'F', b'B', b'D', b'Z') and self.error_module == ascend_timing.__name__
                        and self.error_class == 'CaptureError')
        self.category = data['category'] if self.capture else None
        self.arm_name = arm_name
        self.isolation_mode = isolation_mode
        super().__init__(f'{self.error_class}: {self.diagnostic}')


def _error_frame(exc, *, capture=False):
    cls = type(exc)
    name = cls.__name__
    module = 'builtins' if _BUILTIN_ERRORS.get(name) is cls else ''
    message, category = '', None
    if capture and issubclass(cls, ascend_timing.CaptureError):
        name, module = 'CaptureError', ascend_timing.__name__
        category = exc.category
    with suppress(Exception):
        message = str(exc)[:_MAX_ERROR]
    if not module:
        # Keep arbitrary class names in public prose only, never in typed metadata.
        name, message = 'Exception', f'{name[:96]}: {message}'
    data = dict(error_class=name[:96], error_module=module,
                category=category[:96] if isinstance(category, str) else None)
    # Bound the encoded frame, including JSON escapes, without slicing UTF-8 or JSON.
    while True:
        payload = json.dumps(dict(data, message=message), ensure_ascii=False).encode('utf-8', 'replace')
        if len(payload) <= _MAX_ERROR:
            return b'E' + struct.pack('!I', len(payload)) + payload
        message = message[:len(message) // 2]


def _send_captures(sock, capture):
    if capture.method in ascend_sampling.BALANCED_METHODS:
        try:
            with capture.export() as data:
                binary = capture.method == ascend_timing.BALANCED_MSPTI
                sizes = [len(frame) if binary else frame.stat().st_size for frame in data]
                if not all(0 < size <= _MAX_KERNEL_CSV for size in sizes):
                    raise ascend_timing.CaptureError('invalid Ascend trace size', category='timing_invalid_evidence')
                sock.sendall(b'R')
                _send_json(sock, sizes)
                for frame, size in zip(data, sizes, strict=True):
                    if binary:
                        sock.sendall(frame)
                    else:
                        _stream_capture(sock, frame, size)
        except Exception as exc:
            sock.sendall(_error_frame(exc, capture=True))
        return

    with capture.export() as data:
        if capture.method == ascend_timing.MSPTI:
            _send_json(sock, data)
            return
        if capture.method == ascend_timing.ADAPTIVE_MSPTI:
            frame, = data
            _send_json(sock, [len(frame)])
            if not 0 < len(frame) <= _MAX_KERNEL_CSV:
                raise ValueError('invalid MSPTI trace size')
            sock.sendall(frame)
            return
        # Attention can produce tens of thousands of launches per invocation.
        # Keep the JSON header small. Paths never cross the isolation boundary.
        sizes = [p.stat().st_size for p in data]
        _send_json(sock, sizes)
        for path, size in zip(data, sizes, strict=True):
            if not 0 < size <= _MAX_KERNEL_CSV:
                raise ValueError('invalid Ascend trace size')
            _stream_capture(sock, path, size)


def _stream_capture(sock, path, size):
    with path.open('rb') as stream:
        while size:
            chunk = stream.read(min(size, _CHUNK))
            if not chunk:
                raise EOFError('truncated Ascend kernel trace')
            sock.sendall(chunk)
            size -= len(chunk)


def _receive_capture_frames(arm, method, expected_count, deadline, *, frame_sizes=None, continuous=False):
    """Close a balanced session and buffer its evidence before checking the output."""
    try:
        arm.ack(b'D', deadline)
        header = _json(arm.sock, deadline)
        if not isinstance(header, list) or (continuous and expected_count != 1) or (
                not continuous and len(header) != expected_count):
            raise ascend_timing.CaptureError('incomplete paired Ascend captures',
                                             category='timing_incomplete_captures')
        if any(type(n) is not int or not 0 < n <= _MAX_KERNEL_CSV for n in header):
            raise ascend_timing.CaptureError('invalid Ascend trace size', category='timing_invalid_evidence')
        if continuous and len(header) != 1:
            # Leave the stream aligned for the pending output and input checks.
            remaining = sum(header)
            while remaining:
                remaining -= len(_recv(arm.sock, min(remaining, _CHUNK), deadline))
            raise ascend_timing.RecoverableContinuousCaptureError(
                'incomplete paired Ascend captures', category='timing_export_count_mismatch',
                detail={'expected_frames': 1, 'received_frames': len(header), 'window_count': 0})
        if method == ascend_timing.BALANCED_MSPTI:
            frames = [bytes(_recv(arm.sock, n, deadline)) for n in header]
        else:
            frames = [_recv(arm.sock, n, deadline).decode('utf-8-sig') for n in header]
        if frame_sizes is not None:
            frame_sizes.extend(header)
        return frames
    except _WorkerCallError as exc:
        if not exc.capture:
            raise
        raise ascend_timing.CaptureError(exc.diagnostic, category=exc.category or 'timing_export_failed') from exc
    except ascend_timing.CaptureError:
        raise
    except (EOFError, OSError, ValueError) as exc:
        raise ascend_timing.CaptureError('failed to export Ascend device timing evidence',
                                         category='timing_export_failed') from exc


def _score_capture_frames(method, frames, card, windows, *, continuous=False, expected_d2h=None, mutable=False):
    limit = ascend_timing.BALANCED_MAX_CLOCK_OFFSET_NS
    if continuous:
        return ascend_timing.batch_times(
            method, frames[0], card, windows, max_clock_offset_ns=limit,
            expected_d2h_widths=expected_d2h if method == ascend_timing.BALANCED_MSPTI else None,
            post_call_empty_ns=ascend_timing.BALANCED_POST_CALL_EMPTY_NS, allow_inter_pair_work=mutable)
    return ascend_timing.capture_times(method, frames, card, windows, max_clock_offset_ns=limit,
                                       expected_d2h_widths={})


def _request_capture_times(sock, method, card, windows, deadline, *, frame_sizes=None, continuous=None):
    try:
        sock.sendall(b'D')
        header = _json(sock, deadline)
        if method == ascend_timing.MSPTI:
            return ascend_timing.capture_times(method, header, card, windows)
        adaptive = method in ascend_sampling.ADAPTIVE_METHODS
        shared_trace = adaptive if continuous is None else (continuous or method == ascend_timing.ADAPTIVE_MSPTI)
        if not windows or not isinstance(header, list) or len(header) != (1 if shared_trace else len(windows)):
            if shared_trace and method == ascend_timing.ADAPTIVE_PROFILER and isinstance(header, list):
                raise ascend_timing.RecoverableContinuousCaptureError(
                    'incomplete paired Ascend captures', category='timing_export_count_mismatch',
                    detail={'expected_frames': 1, 'received_frames': len(header), 'window_count': len(windows)})
            raise ascend_timing.CaptureError('incomplete paired Ascend captures',
                                             category='timing_incomplete_captures')
        if any(type(n) is not int or not 0 < n <= _MAX_KERNEL_CSV for n in header):
            raise ascend_timing.CaptureError('invalid Ascend trace size', category='timing_invalid_evidence')
        if shared_trace:
            trace = _recv(sock, header[0], deadline)
            if method == ascend_timing.ADAPTIVE_PROFILER:
                trace = trace.decode('utf-8-sig')
            if frame_sizes is not None:
                frame_sizes.append(header[0])
            if len(windows) == 1:
                return ascend_timing.capture_times(method, [trace], card, windows)
            limit = _MAX_PROFILER_CLOCK_OFFSET_NS if method == ascend_timing.ADAPTIVE_PROFILER else 0
            return ascend_timing.batch_times(method, trace, card, windows, max_clock_offset_ns=limit)
        # Independent profiler captures share analysis but retain one trace per call.
        if frame_sizes is not None:
            frame_sizes.extend(header)
        times = []
        for n, window in zip(header, windows, strict=True):
            trace = _recv(sock, n, deadline).decode('utf-8-sig')
            times.extend(ascend_timing.capture_times(method, [trace], card, [window]))
        return times
    except ascend_timing.CaptureError:
        raise
    except (EOFError, OSError, ValueError) as exc:
        raise ascend_timing.CaptureError('failed to export Ascend device timing evidence',
                                         category='timing_export_failed') from exc


def _select_device(rt, device):
    match = re.fullmatch(r'(npu|cuda):[0-9]+', str(device))
    if match:
        backend = getattr(rt, match[1], None)
        if hasattr(backend, 'set_device'):
            backend.set_device(device)


def load_torch_runtime(device='cpu'):
    import torch
    if str(device).startswith('npu'):
        import torch_npu
    _select_device(torch, device)
    return torch


from functools import lru_cache


@lru_cache(maxsize=1)
def _same_dir_triton_cache():
    from triton.runtime.cache import FileCacheManager

    class _SameDirTritonCache(FileCacheManager):
        def put(self, data, filename, binary=True):
            if not self.cache_dir:
                raise RuntimeError('Triton cache directory is not configured')
            dest = self._make_path(filename)
            temp = Path(dest).with_name(f'.tmp.{os.getpid()}.{secrets.token_hex(8)}.{filename}')
            # FileCacheManager stores bytes verbatim and stringifies IR objects.
            binary = isinstance(data, bytes)
            stream = temp.open('xb' if binary else 'x')
            try:
                with stream:
                    stream.write(data if binary else str(data))
                os.replace(temp, dest)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
            return dest

    return _SameDirTritonCache


def __getattr__(name):
    if name == 'SameDirTritonCache':
        return _same_dir_triton_cache()
    raise AttributeError(name)


def _configure_triton_cache():
    """Keep Triton's atomic cache renames within one directory on Landlock ABI 1."""
    if sys.platform != 'linux' or sandbox.detect_landlock_abi() != 1:
        return
    try:
        import triton
    except ModuleNotFoundError as exc:
        if exc.name != 'triton':
            raise
        return

    knobs = getattr(triton, 'knobs', None)
    if knobs is not None:
        if knobs.cache.manager_class is not None:
            return
        knobs.cache.manager_class = _same_dir_triton_cache()
    else:
        os.environ.setdefault('TRITON_CACHE_MANAGER', 'kanon_bench.eval.base.wire:SameDirTritonCache')


def _configure_ascend_triton_dlclose():
    """Release the temporary DSO that Ascend's compiler opens to read kernel metadata."""
    module_name = 'triton.backends.ascend.compiler'
    try:
        compiler = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or module_name.startswith(f'{exc.name}.'):
            return
        raise
    # Some Triton distributions load compiler.py with a private module spec.
    # Use the namespace in which the registered backend actually builds its stages.
    registry = getattr(sys.modules.get('triton.backends'), 'backends', {})
    backend = getattr(registry.get('ascend'), 'compiler', None)
    namespace = getattr(getattr(backend, 'add_stages', None), '__globals__', vars(compiler))
    if namespace.get('_kanon_dlclose_patched'):
        return

    dlclose = ctypes.CDLL(None).dlclose
    dlclose.argtypes = [ctypes.c_void_p]
    dlclose.restype = ctypes.c_int
    scope = threading.local()

    class _MetadataCDLL(ctypes.CDLL):
        def __init__(self, name, *args, **kwargs):
            super().__init__(name, *args, **kwargs)
            handles = getattr(scope, 'handles', None)
            if (handles is not None and isinstance(name, (str, bytes, os.PathLike))
                    and os.path.basename(os.fsdecode(name)) == 'libkernel.so'):
                handles.append(self)

    def close_after(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            parent = getattr(scope, 'handles', None)
            handles = scope.handles = [] if parent is None else parent
            start = len(handles)
            try:
                return fn(*args, **kwargs)
            finally:
                scope.handles = parent
                opened = handles[start:]
                del handles[start:]
                results = []
                for lib in reversed(opened):
                    handle = getattr(lib, '_handle', None)
                    if isinstance(handle, int) and handle:
                        results.append(dlclose(handle))
                        if not results[-1]:
                            lib._handle = None
                if any(results):
                    raise OSError('could not close temporary libkernel.so')
        return call

    proxy = types.ModuleType('ctypes')
    proxy.__getattr__ = ctypes.__getattribute__
    proxy.CDLL = _MetadataCDLL
    namespace['ctypes'] = proxy
    for name in ('linalg_to_bin_enable_npu_compile_A2_A3', 'linalg_to_bin_enable_npu_compile_910_95'):
        fn = namespace.get(name)
        if fn is not None:
            namespace[name] = close_after(fn)
    namespace['_kanon_dlclose_patched'] = True


def _load_entrypoint(entrypoint, root='.', torch=None):
    if isinstance(entrypoint, Path) or (':' not in entrypoint and ':' in str(root)):
        root, entrypoint = entrypoint, root
    module, target = entrypoint.split(':', 1)
    if module == 'native':
        ns, op, overload = target.split('.')
        if ns not in ('aten', 'npu') or not (op.isidentifier() and overload.isidentifier()):
            raise ValueError('invalid native operator')
        torch = torch if torch is not None else load_torch_runtime()
        return getattr(getattr(getattr(torch.ops, ns), op), overload)
    name, bracket, key = target.partition('[')
    if not all(part.isidentifier() for part in (*module.split('.'), name)):
        raise ValueError('invalid candidate entrypoint')
    if bracket and (name != 'CUSTOM_KERNELS' or not re.fullmatch(r'[^\[\]]+\]', key)):
        raise ValueError('invalid candidate registry entrypoint')
    sys.path.insert(0, str(root))
    source = importlib.import_module(module)
    if not Path(source.__file__).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('entrypoint outside staged source')
    obj = getattr(source, name)
    return obj[key[:-1]] if bracket else obj


def _tree(v, leaf, path=(), output=False):
    if isinstance(v, dict):
        if output and not all(isinstance(k, str) for k in v):
            raise ValueError('invalid output key')
        keys = sorted(v) if output else v
        return ['dict', [[k, _tree(v[k], leaf, (*path, k), output)] for k in keys]]
    if isinstance(v, (tuple, list)):
        return ['tuple' if isinstance(v, tuple) else 'list',
                [_tree(x, leaf, (*path, i), output) for i, x in enumerate(v)]]
    if output and v is None:
        return 'none'
    return leaf(v, path)


def _walk(value, fn):
    if isinstance(value, dict):
        return {k: _walk(v, fn) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_walk(v, fn) for v in value)
    if isinstance(value, list):
        return [_walk(v, fn) for v in value]
    return fn(value)


def _snapshot(value, rt):
    return _walk(value, lambda v: v.detach().clone() if isinstance(v, rt.Tensor) else v)


def _copy_view(dest, data):
    # A broadcast dimension has just one physical slice to initialize.
    if any(n > 1 and s == 0 for n, s in zip(dest.shape, dest.stride())):
        index = tuple(slice(1) if s == 0 else slice(None) for s in dest.stride())
        dest, data = dest[index], data[index]
    dest.copy_(data)


def _restore(target, snapshot, rt):
    if isinstance(target, rt.Tensor):
        _copy_view(target.detach(), snapshot)
    elif isinstance(target, dict):
        for key, value in target.items():
            _restore(value, snapshot[key], rt)
    elif isinstance(target, (tuple, list)):
        for value, saved in zip(target, snapshot, strict=True):
            _restore(value, saved, rt)
    return target


def _clone_output(value):
    from torch.utils._pytree import tree_map
    return tree_map(lambda t: None if t is None else t.detach().clone(), value)


def _input_path(path):
    if (not isinstance(path, Sequence) or isinstance(path, (str, bytes, bytearray)) or len(path) < 2
            or path[0] not in ('args', 'kwargs') or (path[0] == 'args' and type(path[1]) is not int)
            or (path[0] == 'kwargs' and not isinstance(path[1], str))
            or any(not (isinstance(k, str) or type(k) is int and k >= 0) for k in path[1:])):
        raise ValueError('invalid writable input path')
    return tuple(path)


def _input_node(layout, path):
    for key in path:
        layout = dict(layout[1])[key] if layout[0] == 'dict' else layout[1][key]
    return layout


def _base_index(layout, path):
    return _input_node(layout, path)[1]


_BASE_NPU_FORMATS = frozenset((0, 2, 3, 4))


def _normalize_input_formats(raw) -> dict[tuple, int]:
    from collections.abc import Mapping
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError('input_formats must be a mapping')
    result, seen = {}, set()
    for key, fmt in raw.items():
        if isinstance(key, str):
            if not key:
                raise ValueError('invalid input format name')
            key = ('kwargs', key)
        elif not isinstance(key, Sequence) or isinstance(key, (bytes, bytearray)):
            raise ValueError('invalid input format path')
        path = _input_path(key)
        if path in seen:
            raise ValueError('duplicate input format path')
        seen.add(path)
        if isinstance(fmt, (list, tuple)):
            if len(fmt) != 1:
                raise ValueError('input format must specify exactly one value')
            fmt = fmt[0]
        if type(fmt) is not int or fmt < 0:
            raise ValueError('invalid input format')
        if fmt not in _BASE_NPU_FORMATS:
            result[path] = fmt
    return result


def _get_npu_format(rt, tensor) -> int | None:
    if getattr(tensor.device, 'type', None) != 'npu':
        return None
    try:
        try:
            import torch_npu
        except ImportError:
            torch_npu = getattr(rt, 'npu', None)
        fmt = torch_npu.get_npu_format(tensor)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return int(fmt) if isinstance(fmt, int) and not isinstance(fmt, bool) else None


def _cast_npu_format(rt, tensor, fmt):
    config = getattr(getattr(rt, 'npu', None), 'config', None)
    if config is not None:
        config.allow_internal_format = True
    import torch_npu
    casted = torch_npu.npu_format_cast(tensor.contiguous(), fmt)
    actual = _get_npu_format(rt, casted)
    if actual != fmt:
        raise ValueError(f'npu_format_cast verification failed: expected {fmt}, got {actual}')
    return casted


def _pack_single(rt, desc, device, *, in_place=False, destination=('args', 0), mutated_paths=(), cpu_paths=(),
                 cache=None, input_formats=None):
    fmt_by_path = _normalize_input_formats(input_formats)
    def input_paths(paths, name):
        if paths is None:
            return ()
        if not isinstance(paths, Sequence) or isinstance(paths, (str, bytes, bytearray)):
            raise ValueError(f'{name} must be a sequence of paths')
        return tuple(_input_path(p) for p in paths)

    mutated_paths = input_paths(mutated_paths, 'mutated_paths')
    cpu_paths = set(input_paths(cpu_paths, 'cpu_paths'))
    writable = set(mutated_paths)
    if len(writable) != len(mutated_paths):
        raise ValueError('duplicate mutated input path')
    destination = _input_path(destination) if in_place else None
    if destination is not None:
        if mutated_paths and destination not in writable:
            raise ValueError('mutated_paths must include the in-place destination')
        writable.add(destination)

    cache = {} if cache is None else cache
    bases, base_devices, indices, tensors = [], [], {}, {}
    base_formats, base_ref_counts = {}, {}

    def encode(v, path):
        if isinstance(v, rt.Tensor):
            placement = 'cpu' if path in cpu_paths else 'target'
            storage = v.untyped_storage()
            key = (v.device, storage._cdata)
            if key not in indices:
                indices[key] = len(bases)
                bases.append(v)
                base_devices.append(placement)
            elif base_devices[indices[key]] != placement:
                raise ValueError('mixed CPU and device storage alias')
            idx = indices[key]
            base_ref_counts[idx] = base_ref_counts.get(idx, 0) + 1
            if path in fmt_by_path:
                if (path in writable or placement == 'cpu' or not v.is_contiguous() or v.storage_offset() != 0
                        or v.is_conj() or v.is_neg() or not v.numel()):
                    raise ValueError('unsupported formatted input tensor')
                base_formats[idx] = fmt_by_path[path]
            elif v.device.type == 'npu':
                actual = _get_npu_format(rt, v)
                if actual is not None and actual not in _BASE_NPU_FORMATS:
                    raise ValueError('internal NPU input requires an explicit format')
            tensors[path] = idx
            return ('tensor', indices[key], v.dtype, tuple(v.shape), v.stride(), v.storage_offset(),
                    v.is_conj(), v.is_neg())
        if isinstance(v, rt.device):
            target = rt.device(device)
            return ('device', str(v), v == target or (v.index is None and v.type == target.type))
        if v is None or type(v) in (int, bool, str, float) or isinstance(v, rt.dtype):
            return ('scalar', v)
        raise ValueError('unsupported operator argument')

    layout = _tree({'args': tuple(desc.get('args', ())), 'kwargs': dict(desc.get('kwargs', {}))}, encode)
    if writable - tensors.keys():
        raise ValueError('writable input path does not resolve to a tensor')
    mutated_base_indices = {tensors[p] for p in writable}
    readonly_base_indices = {i for p, i in tensors.items() if p not in writable}
    if mutated_base_indices & readonly_base_indices:
        raise ValueError('writable input shares storage with read-only input')
    if cpu_paths - tensors.keys():
        raise ValueError('CPU input path does not resolve to a tensor')
    if fmt_by_path.keys() - tensors.keys():
        raise ValueError('formatted input path does not resolve to a tensor')
    if any(base_ref_counts[i] != 1 for i in base_formats):
        raise ValueError('formatted input shares backing storage')
    # Validate all aliases before constructing any raw storage views.
    for key, idx in indices.items():
        v = bases[idx]
        if idx in base_formats:
            if key not in cache:
                cache[key] = v.detach().to('cpu', copy=True).contiguous()
            cached = cache[key]
            if (cached.device.type != 'cpu' or cached.shape != v.shape or cached.dtype != v.dtype
                    or not cached.is_contiguous() or cached.storage_offset() != 0):
                raise ValueError('incompatible cached formatted input')
        elif key not in cache:
            storage = v.untyped_storage()
            n, tail = divmod(storage.nbytes(), v.element_size())
            if tail or v.is_conj() or v.is_neg():
                base = v.new_empty((0,), dtype=rt.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
            else:
                base = v.detach().as_strided((n,), (1,), 0)
            cache[key] = base.to('cpu', copy=True)
        bases[idx] = cache[key]
    packet = dict(layout=layout, bases=bases, destination=destination, mutated_paths=mutated_paths)
    if base_formats:
        packet['base_formats'] = base_formats
    if 'cpu' in base_devices:
        packet['base_devices'] = base_devices
    return packet


@contextmanager
def _bounded_cpu_threads(rt, limit=8):
    get_n = getattr(rt, 'get_num_threads', None)
    set_n = getattr(rt, 'set_num_threads', None)
    if not callable(get_n) or not callable(set_n):
        yield
        return
    previous = get_n()
    if type(previous) is not int or previous <= limit:
        yield
        return
    set_n(limit)
    try:
        yield
    finally:
        set_n(previous)


def _packets(rt, case, device):
    options = dict(in_place=bool(case.get('in_place')), destination=case.get('destination', ('args', 0)),
                   mutated_paths=case.get('mutated_paths') or (), cpu_paths=case.get('cpu_input_paths') or (),
                   input_formats=case.get('input_formats'), cache={})

    def geometry(node):
        tag = node[0]
        if tag == 'dict':
            return tag, {k: geometry(x) for k, x in node[1]}
        if tag in ('list', 'tuple'):
            return tag, [geometry(x) for x in node[1]]
        return node if tag == 'tensor' else tag

    first = _pack_single(rt, case, device, **options)
    second = _pack_single(rt, case['alternate'], device, **options)
    if geometry(first['layout']) != geometry(second['layout']):
        raise ValueError('alternate must preserve input views')
    if first.get('base_formats') != second.get('base_formats'):
        raise ValueError('alternate must preserve input formats')
    mutated_indices = {_base_index(first['layout'], p) for p in first['mutated_paths']}
    if first['destination'] is not None:
        mutated_indices.add(_base_index(first['layout'], first['destination']))
    delta, unchanged = [], True
    with _bounded_cpu_threads(rt):
        for i, (a, b) in enumerate(zip(first['bases'], second['bases'], strict=True)):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError('alternate must preserve storage size')
            values_equal = a is b or rt.equal(a.contiguous().reshape(-1).view(rt.uint8),
                                              b.contiguous().reshape(-1).view(rt.uint8))
            unchanged &= values_equal
            delta.append(None if values_equal and i not in mutated_indices else b)
    unchanged = unchanged and first['layout'] == second['layout']
    if unchanged and case.get('allow_unchanged_alternate') is not True:
        raise ValueError('alternate inputs are unchanged')
    return first, second, dict(second, bases=delta, alternate_inputs_unchanged=unchanged)


def _view(rt, base, dtype, shape, stride, offset):
    if base.dtype != dtype:
        raw = base.view(rt.uint8)
        base = raw[:raw.numel() // dtype.itemsize * dtype.itemsize].view(dtype)
    return base.as_strided(shape, stride, offset)


def _covers_base(view, base):
    return (view.is_contiguous() and view.storage_offset() == 0
            and view.numel() * view.element_size() == base.numel() * base.element_size())


def _has_partial_writable(rt, packet):
    paths = set(packet.get('mutated_paths') or ())
    if packet.get('destination') is not None:
        paths.add(packet['destination'])
    writable, covered = set(), set()
    for path in paths:
        _, index, dtype, shape, stride, offset, _, _ = _input_node(packet['layout'], path)
        base = packet['bases'][index]
        writable.add(index)
        if _covers_base(_view(rt, base, dtype, shape, stride, offset), base):
            covered.add(index)
    return bool(writable - covered)


def _at(value, path):
    for key in path:
        value = value[key]
    return value


def _same_view(a, b):
    return (a.device == b.device and a.dtype == b.dtype and a.untyped_storage()._cdata == b.untyped_storage()._cdata
            and a.storage_offset() == b.storage_offset() and a.shape == b.shape and a.stride() == b.stride()
            and a.is_conj() == b.is_conj() and a.is_neg() == b.is_neg())


def _chunks(t):
    if t.numel() > _CHUNK and not t.is_contiguous():
        dim = next(i for i, n in enumerate(t.shape) if n > 1)
        width = max(1, _CHUNK // (t.numel() // t.shape[dim]))
        for piece in t.split(width, dim):
            yield from _chunks(piece)
    elif t.numel():
        yield from t.contiguous().view(-1).split(_CHUNK)


def _bytes(t):
    host = t.detach().resolve_conj().resolve_neg().cpu().contiguous()
    return ctypes.string_at(host.data_ptr(), host.numel() * host.element_size())


def _sha256_host_tensor(host):
    # The argument keeps the backing storage alive while hashlib releases the GIL.
    buf = (ctypes.c_char * (host.numel() * host.element_size())).from_address(host.data_ptr())
    return hashlib.sha256(buf).digest()


def _chunked_base_digest(base, digest, *, chunk_bytes=_DIGEST_CHUNK_BYTES, max_workers=4, max_in_flight=8):
    pending = deque()
    with ThreadPoolExecutor(max_workers=min(max_workers, os.cpu_count() or 1)) as pool:
        for chunk in base.split(chunk_bytes // base.element_size()):
            # Make space before the next device-to-host copy, even if hashing falls behind.
            if len(pending) >= max_in_flight:
                digest.update(pending.popleft().result())
            host = chunk.detach().resolve_conj().resolve_neg().cpu().contiguous()
            pending.append(pool.submit(_sha256_host_tensor, host))
            del host
        while pending:
            digest.update(pending.popleft().result())


def _logical_digest_tensor(tensor, digest, chunk_bytes=4 << 20):
    if type(chunk_bytes) is not int or chunk_bytes < tensor.element_size():
        raise ValueError('invalid logical digest chunk size')

    def update(piece):
        size = piece.numel() * piece.element_size()
        if not size:
            return
        if size <= chunk_bytes:
            digest.update(_bytes(piece))
            return
        axis = next(i for i, n in enumerate(piece.shape) if n > 1)
        extent = piece.shape[axis]
        width = max(1, chunk_bytes // (size // extent))
        for start in range(0, extent, width):
            update(piece.narrow(axis, start, min(width, extent - start)))

    root = tensor.detach()
    if root.numel() * root.element_size() > chunk_bytes and getattr(root.device, 'type', None) == 'npu':
        fmt = _get_npu_format(None, root)
        if fmt is not None and fmt not in _BASE_NPU_FORMATS:
            # Avoid internal-format views that trigger aclops during host copies.
            if root.is_contiguous():
                import torch_npu
                root = torch_npu.npu_format_cast(root, 2)
            else:
                root = root.resolve_conj().resolve_neg().cpu()
    update(root)


class _CaseState:
    slot_count = 1
    slots = ()

    class _SlotBinding:
        __slots__ = ('bases', 'inputs', 'pins', 'dest', 'mutated_views', 'storage', 'output')

        def __init__(self, bases):
            self.bases = bases
            self.output = None

    def __init__(self, rt, device, packet, chunked_digest: bool = False):
        self.rt, self.device = rt, rt.device(device)
        self.chunked_digest = chunked_digest
        self._events = None
        base_devices = packet.get('base_devices')
        self.base_formats = dict(packet.get('base_formats') or {})
        self.bases = []
        for i, t in enumerate(packet['bases']):
            if i in self.base_formats and self.device.type == 'npu':
                dev_t = t.to(device, copy=True)
                self.bases.append(_cast_npu_format(rt, dev_t, self.base_formats[i]))
            else:
                self.bases.append(t.to('cpu' if base_devices and base_devices[i] == 'cpu' else device, copy=True))
        self.bind(packet)

    def switch(self, packet):
        if dict(packet.get('base_formats') or {}) != self.base_formats:
            raise ValueError('alternate input formats differ')
        for i, (base, src) in enumerate(zip(self.bases, packet['bases'], strict=True)):
            if src is None:
                continue
            if i in self.base_formats and self.device.type == 'npu':
                self.bases[i] = _cast_npu_format(self.rt, src.to(self.device, copy=True), self.base_formats[i])
            else:
                base.copy_(src)
        self.bind(packet)

    def update_bases(self, packet):
        if packet['layout'] != self.layout:
            raise ValueError('graph replay alternate layout differs')
        if any(i in self.base_formats and src is not None for i, src in enumerate(packet['bases'])):
            raise ValueError('cannot overwrite immutable formatted base in graph replay')
        for base, src in zip(self.bases, packet['bases'], strict=True):
            if src is not None:
                base.copy_(src)
        for i, pristine in self.pristine_by_index.items():
            pristine.copy_(self.bases[i])
            for slot in self.slots[1:]:
                slot.bases[i].copy_(pristine)
        self.storage = self.storage_state()
        if self.slot_count > 1:
            self.slots[0].storage = self.storage
            for slot in self.slots[1:]:
                slot.storage = self.storage_state(slot)

    def _decode(self, node, path, slot):
        tag, *p = node
        if tag == 'tensor':
            i, dtype, shape, stride, offset, conj, neg = p
            if i in self.base_formats:
                base = slot.bases[i]
                if (tuple(base.shape) != tuple(shape) or base.dtype != dtype or offset != 0 or conj or neg):
                    raise ValueError('invalid formatted input descriptor')
                t = base.detach()
                slot.pins.append((path, t.detach()))
                return t
            t = _view(self.rt, slot.bases[i], dtype, shape, stride, offset)
            if conj:
                t = t.conj()
            if neg:
                t = t._neg_view()
            slot.pins.append((path, t.detach()))
            return t
        if tag == 'dict':
            return {k: self._decode(v, (*path, k), slot) for k, v in p[0]}
        if tag in ('tuple', 'list'):
            items = [self._decode(v, (*path, i), slot) for i, v in enumerate(p[0])]
            return tuple(items) if tag == 'tuple' else items
        return self.rt.device(self.device if p[1] else p[0]) if tag == 'device' else p[0]

    def bind(self, packet):
        self.slot_count, self.slots = 1, ()
        self.layout = packet['layout']
        self.graph = self.output = None
        self.destination = packet['destination']
        self.mutated_paths = packet.get('mutated_paths') or ()
        self.dest_index = _base_index(self.layout, self.destination) if self.destination is not None else None
        self.mutated_indices = frozenset(_base_index(self.layout, p) for p in self.mutated_paths)
        self.writable_indices = self.mutated_indices | ({self.dest_index} if self.dest_index is not None else set())
        if self.writable_indices & self.base_formats.keys():
            raise ValueError('formatted input must be immutable')
        self.pristine_by_index = {i: self.bases[i].clone() for i in self.writable_indices}
        self._bind_slot(self)

    def _bind_slot(self, slot):
        slot.pins = []
        slot.inputs = self._decode(self.layout, (), slot)
        slot.dest = _at(slot.inputs, self.destination).detach() if self.destination is not None else None
        slot.mutated_views = tuple(_at(slot.inputs, p).detach() for p in self.mutated_paths)
        slot.storage = self.storage_state(slot)

    def _build_slots(self, slot_count):
        first = self._SlotBinding(self.bases)
        first.inputs, first.pins, first.dest = self.inputs, self.pins, self.dest
        first.mutated_views, first.storage = self.mutated_views, self.storage
        slots = [first]
        for _ in range(1, slot_count):
            bases = self.bases.copy()
            for i, pristine in self.pristine_by_index.items():
                bases[i] = pristine.clone()
            slot = self._SlotBinding(bases)
            self._bind_slot(slot)
            slots.append(slot)
        self.slots, self.slot_count = tuple(slots), slot_count

    def storage_state(self, slot=None):
        state = self._base_storage_state(slot)
        if not self.base_formats:
            return state
        bases = self.bases if slot is None else slot.bases
        return tuple((*entry, _get_npu_format(self.rt, base)) if i in self.base_formats else entry
                     for i, (entry, base) in enumerate(zip(state, bases, strict=True)))

    def _base_storage_state(self, slot=None):
        bases = self.bases if slot is None else slot.bases
        return [(b.data_ptr(), b.untyped_storage().nbytes(), None if i in self.writable_indices or b.is_inference() else b._version)
                for i, b in enumerate(bases)]

    def run(self, fn):
        self.output = self._run_inputs(fn, self.inputs)

    @staticmethod
    def _run_inputs(fn, inputs):
        try:
            return fn(*inputs['args'], **inputs['kwargs'])
        except ascend_timing.CaptureError:
            # Even during collection, the candidate cannot report a timer failure.
            raise RuntimeError('candidate raised CaptureError') from None

    def call(self, fn, clock, barrier):
        start = clock()
        self.run(fn)
        barrier()
        return (clock() - start) / 1e3

    def _restore_writable(self):
        for idx, src in self.pristine_by_index.items():
            self.bases[idx].copy_(src)
            for slot in self.slots[1:]:
                slot.bases[idx].copy_(src)

    def capture_graph(self, fn, backend, device, barrier, *, slot_count=1):
        _validate_slot_count(slot_count)
        self.graph = None
        if slot_count > 1:
            self._build_slots(slot_count)
        else:
            self.slot_count, self.slots = 1, ()
        self._restore_writable()
        barrier()
        graph = backend.NPUGraph() if str(device).startswith('npu') else backend.CUDAGraph()
        with backend.graph(graph):
            if slot_count == 1:
                self.run(fn)
            else:
                for slot in self.slots:
                    slot.output = self._run_inputs(fn, slot.inputs)
                self.output = self.slots[-1].output
        self.graph = graph
        self._restore_writable()
        barrier()
        if self._events is None and hasattr(backend, 'Event'):
            with suppress(Exception):
                self._events = backend.Event(enable_timing=True), backend.Event(enable_timing=True)

    def replay_graph(self, steps, clock, barrier):
        if self.graph is None:
            raise ValueError('no captured graph to replay')
        physical = steps
        if self.slot_count > 1:
            if type(steps) is not int or steps != self.slot_count:
                raise ValueError('graph replay steps differ from captured slot count')
            physical = 1
        # Event support is optional. Never suppress a replay or synchronization error.
        events = False
        if self._events is not None:
            begin, end = self._events
            with suppress(Exception):
                begin.record()
                events = True
        start = clock()
        for _ in range(physical):
            self.graph.replay()
        if events:
            try:
                end.record()
            except Exception:
                events = False
        barrier()
        wall = (clock() - start) / 1e3 / steps
        device_us = math.nan
        if events:
            with suppress(Exception):
                device_us = float(begin.elapsed_time(end)) * 1000 / steps
        return wall, device_us

    def observed(self, slot=None):
        if slot is None:
            slot = self.slots[-1] if self.slot_count > 1 else self
        if slot.dest is not None:
            returned = []
            _tree(slot.output, lambda v, _: returned.append(v), output=True)
            if not returned or type(returned[0]) is not self.rt.Tensor or not _same_view(returned[0], slot.dest):
                raise ValueError('missing output or incorrect in-place destination view')
        return (slot.output, slot.mutated_views) if slot.mutated_views else slot.output

    def describe(self, child_device=None):
        return self.describe_slot(self.slots[-1] if self.slot_count > 1 else self, child_device)

    def describe_slot(self, slot, child_device=None):
        leaves, layout, aliases, output_aliases = [], [], {}, {}
        def tensor(v, path):
            if type(v) is not self.rt.Tensor or (v.device != self.device and v.device.type != 'cpu'):
                raise ValueError('unexpected output tensor type or device')
            idx = str(len(leaves))
            aliases[idx] = [i for i, (_, t) in enumerate(slot.pins) if self.rt._C._is_alias_of(t, v)]
            output_aliases[idx] = [j for j, prev in enumerate(leaves) if self.rt._C._is_alias_of(prev, v)]
            device = 'cpu' if v.device.type == 'cpu' else str(child_device or v.device)
            layout.append(dict(path='/' + '/'.join(map(str, path)), dtype=str(v.dtype), shape=list(v.shape),
                               device=device, stride=list(v.stride()),
                               storage_offset=v.storage_offset(), is_contiguous=v.is_contiguous()))
            leaves.append(v.detach())
            return 'tensor'
        observed = self.observed() if slot is self else self.observed(slot)
        tree = _tree(observed, tensor, ('output',), output=True)
        if not leaves:
            raise ValueError('missing output tensor')
        return dict(tree=tree, layout=layout, aliases=aliases, output_aliases=output_aliases), leaves

    def input_digest(self, chunked_digest: bool = False):
        return self._slot_input_digest(self, chunked_digest)

    def _slot_input_digest(self, slot, chunked_digest: bool = False):
        chunked_digest = chunked_digest or self.chunked_digest
        storage = self.storage_state() if slot is self else self.storage_state(slot)
        if slot.storage != storage:
            raise ValueError('changed input storage or read-only input version')
        if any(not _same_view(_at(slot.inputs, path), pin) for path, pin in slot.pins):
            raise ValueError('rebound input view')
        digest = hashlib.sha256()
        writable = slot.mutated_views + ((slot.dest,) if slot.dest is not None else ())
        for i, base in enumerate(slot.bases):
            if i in self.base_formats:
                if chunked_digest:
                    digest.update(b'F' + struct.pack('!I', i))
                _logical_digest_tensor(base, digest)
                continue
            if i in self.writable_indices:
                if chunked_digest:
                    digest.update(b'W' + struct.pack('!I', i))
                views = [d for d in writable if self.rt._C._is_alias_of(d, base)]
                if any(_covers_base(d, base) for d in views):
                    continue
                base = base.to('cpu', copy=True)
                for d in views:
                    _view(self.rt, base, d.dtype, d.shape, d.stride(), d.storage_offset()).zero_()
            elif chunked_digest:
                nbytes = base.numel() * base.element_size()
                if nbytes >= _DIGEST_CHUNK_BYTES:
                    digest.update(b'M' + struct.pack('!IQ', i, nbytes))
                    _chunked_base_digest(base, digest)
                else:
                    digest.update(b'S' + struct.pack('!IQ', i, nbytes))
                    if nbytes:
                        host = base.detach().resolve_conj().resolve_neg().cpu().contiguous()
                        digest.update((ctypes.c_char * nbytes).from_address(host.data_ptr()))
                        del host
                continue
            for chunk in base.split((16 << 20) // base.element_size()):
                digest.update(_bytes(chunk))
        return digest.digest()

    def audit(self, channel, barrier):
        if self.slot_count > 1:
            for slot in self.slots:
                if slot.dest is not None:
                    self.describe_slot(slot)
            digests = [self._slot_input_digest(slot) for slot in self.slots]
            if any(d != digests[0] for d in digests[1:]):
                raise ValueError('protected input modified in multi-slot replay')
            self._restore_writable()
            barrier()
            channel.sendall(digests[0])
            return
        if self.dest is not None:
            self.describe()
        digest = self.input_digest()
        if self.pristine_by_index:
            self._restore_writable()
            barrier()
        channel.sendall(digest)

    def export(self, channel, probe):
        if self.slot_count == 1:
            desc, leaves = self.describe()
            queries = _json(channel) if probe else None
            return self._export_frame(channel, desc, leaves, probe, queries)

        frames = [self.describe_slot(slot) for slot in self.slots]
        readonly = {base.untyped_storage()._cdata for i, base in enumerate(self.bases)
                    if i not in self.writable_indices}
        seen = set()
        for _, leaves in frames:
            storages = {leaf.untyped_storage()._cdata for leaf in leaves} - readonly
            if seen & storages:
                raise ValueError('multi-slot outputs unexpectedly share storage')
            seen.update(storages)
        all_queries = _json(channel) if probe else [None] * self.slot_count
        if not isinstance(all_queries, list) or len(all_queries) != self.slot_count:
            raise ValueError('invalid multi-slot query count')
        for (desc, leaves), queries in zip(frames, all_queries, strict=True):
            if probe and (not isinstance(queries, list) or len(queries) != len(leaves)):
                raise ValueError('invalid multi-slot leaf queries')
            self._export_frame(channel, desc, leaves, probe, queries)

    @staticmethod
    def _export_frame(channel, desc, leaves, probe, queries):
        _send_json(channel, desc)
        for i, leaf in enumerate(leaves):
            if probe:
                for flat in queries[i]:
                    coords = []
                    for size in reversed(leaf.shape):
                        flat, j = divmod(flat, size)
                        coords.append(j)
                    channel.sendall(_bytes(leaf[tuple(reversed(coords))]))
            else:
                for chunk in _chunks(leaf):
                    channel.sendall(_bytes(chunk))

    def trace(self, fn, barrier):
        from torch.utils._python_dispatch import TorchDispatchMode
        rt = self.rt
        seen = set()
        copy_violations = []
        meta_h2d_copies = 0
        to_copy_depth = 0
        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                nonlocal meta_h2d_copies, to_copy_depth
                kw = kwargs or {}
                name = str(func)
                if len(seen) <= 128:
                    seen.add(name)
                if name in ('aten._to_copy.default', 'aten.copy_.default',
                            'aten.lift_fresh.default', 'aten.lift_fresh_copy.default'):
                    if name == 'aten.copy_.default':
                        if to_copy_depth:
                            return func(*args, **kw)
                        dst = args[0] if args else kw.get('self')
                        t = args[1] if len(args) > 1 else kw.get('src')
                        if not isinstance(dst, rt.Tensor) or not isinstance(t, rt.Tensor):
                            return func(*args, **kw)
                        dst_dev, dst_dtype, dst_shape = dst.device.type, dst.dtype, dst.shape
                    else:
                        t = args[0] if args else kw.get('self')
                        if not isinstance(t, rt.Tensor):
                            return func(*args, **kw)
                        device = kw.get('device')
                        dst_dev = rt.device(device).type if device is not None else t.device.type
                        dst_dtype, dst_shape = kw.get('dtype'), None
                    is_int = (isinstance(t, rt.Tensor) and t.dtype != rt.bool
                              and not t.is_floating_point() and not t.is_complex())
                    is_meta_h2d, violation = classify_native_transfer(
                        name, src_dev=t.device.type, dst_dev=dst_dev,
                        src_dtype=t.dtype, dst_dtype=dst_dtype,
                        src_shape=t.shape, dst_shape=dst_shape, src_numel=t.numel(),
                        is_int=is_int, meta_h2d_count=meta_h2d_copies)
                    if is_meta_h2d:
                        meta_h2d_copies += 1
                    if violation is not None:
                        copy_violations.append(violation)
                    if name == 'aten._to_copy.default':
                        to_copy_depth += 1
                        try:
                            return func(*args, **kw)
                        finally:
                            to_copy_depth -= 1
                return func(*args, **kw)
        with Trace():
            self.run(fn)
        barrier()
        return dict(ops=sorted(seen)[:128], overflow=len(seen) > 128,
                    meta_h2d_copies=meta_h2d_copies, copy_violations=sorted(set(copy_violations))[:16])


_ALLOWED_NATIVE_WRAPPER_DISPATCH_OPS = frozenset({
    'aten.empty.memory_format', 'aten.empty_strided.default', 'aten.empty_like.default',
    'aten.new_empty.default', 'aten.new_empty_strided.default', 'aten.empty.out',
    'aten.view.default', 'aten.view.dtype', 'aten._unsafe_view.default', 'aten.reshape.default',
    'aten.as_strided.default', 'aten.as_strided_.default', 'aten.permute.default',
    'aten.transpose.int', 'aten.t.default', 'aten.squeeze.default', 'aten.squeeze.dim',
    'aten.squeeze.dims', 'aten.unsqueeze.default', 'aten.expand.default', 'aten.slice.Tensor',
    'aten.select.int', 'aten.narrow.default', 'aten.alias.default', 'aten.detach.default',
    'aten.detach_.default', 'aten.flatten.using_ints', 'aten.unflatten.int', 'aten.movedim.int',
    'aten.movedim.intlist', 'aten.diagonal.default', 'aten.split.Tensor', 'aten.chunk.default',
    'aten.unbind.int', 'aten.split_with_sizes.default', 'aten._pin_memory.default',
    'aten._to_copy.default', 'aten.copy_.default', 'aten.lift_fresh.default', 'aten.lift_fresh_copy.default',
})
_ZERO_INIT_DISPATCH_OPS = frozenset(f'aten.{op}.default' for op in attestation.ZERO_INIT_OPS)
_FRAMEWORK_NAMESPACES = frozenset({'aten', 'npu', 'prims', 'torch_npu', 'npu_fusion', 'mindspeed', 'torchair'})
_TRANSFER_VIOLATION_REASONS = frozenset({
    'CPU fallback transfer (device-to-host)',
    'device-to-device copy or cast delegation',
    'non-metadata host copy or cast',
    'non-metadata H2D tensor transfer',
    'excessive H2D metadata copies (>1)',
})
_MAX_METADATA_H2D_NUMEL = 4096


def classify_native_transfer(op_name, *, src_dev, dst_dev, src_dtype, dst_dtype,
                             src_shape, dst_shape, src_numel, is_int,
                             meta_h2d_count) -> tuple[bool, str | None]:
    if src_dev != 'cpu':
        if dst_dev == 'cpu':
            return False, 'CPU fallback transfer (device-to-host)'
        return False, 'device-to-device copy or cast delegation'
    is_metadata = (is_int and src_numel <= _MAX_METADATA_H2D_NUMEL
                   and (dst_dtype is None or dst_dtype == src_dtype)
                   and (dst_shape is None or tuple(dst_shape) == tuple(src_shape)))
    if dst_dev == 'cpu':
        if not is_metadata:
            return False, 'non-metadata host copy or cast'
        return False, None
    if not is_metadata:
        return False, 'non-metadata H2D tensor transfer'
    if meta_h2d_count >= 1:
        return False, 'excessive H2D metadata copies (>1)'
    return True, None


def _check_compute_delegation_trace(trace: Mapping, target: str | None, *,
                                    allowed_custom_namespace: str = 'kanon_op') -> None:
    if 'copy_violations' not in trace or 'meta_h2d_copies' not in trace:
        raise ValueError('missing native transfer trace evidence')
    violations = trace['copy_violations']
    if not isinstance(violations, list) or not all(
            isinstance(v, str) and v in _TRANSFER_VIOLATION_REASONS for v in violations):
        raise ValueError('invalid native transfer guard evidence')
    copies = trace['meta_h2d_copies']
    if violations or type(copies) is not int or not 0 <= copies <= 1:
        raise ValueError('candidate violated native transfer guard')
    op_root = target.split('.')[1] if target and '.' in target else (target or '')
    allowed = _ALLOWED_NATIVE_WRAPPER_DISPATCH_OPS
    if op_root not in attestation.ZERO_FILL_TARGETS:
        allowed |= _ZERO_INIT_DISPATCH_OPS
    ops = trace.get('ops')
    if not isinstance(ops, list) or not all(isinstance(op, str) for op in ops):
        raise ValueError('invalid dispatch trace')
    for op in ops:
        name = op.removeprefix('torch.ops.')
        if name in allowed:
            continue
        namespace, _, operation = name.partition('.')
        if not operation or namespace in _FRAMEWORK_NAMESPACES or namespace != allowed_custom_namespace:
            raise ValueError('candidate delegated computation to framework op')


def _install_triton_tracker(active_hashes):
    kernel = getattr(sys.modules.get('triton.compiler.compiler'), 'CompiledKernel', None)
    run = getattr(kernel, 'run', None)
    if not callable(run):
        return False
    if hasattr(run, '_kanon_active_hashes'):
        run._kanon_active_hashes = active_hashes
        return True

    @wraps(run)
    def tracked(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        digest = getattr(self, 'hash', None)
        if isinstance(digest, str) and digest.strip():
            tracked._kanon_active_hashes.add(digest)
        return result

    tracked._kanon_active_hashes = active_hashes
    kernel.run = tracked
    return True


def _inspect_runtime(root, build_cache_dir=None, extra_roots=(), triton_hashes=None):
    roots = tuple(Path(p).absolute() for p in (root, build_cache_dir, *extra_roots) if p)
    with Path('/proc/self/maps').open() as maps:
        mapped = attestation._mapped_libraries(maps.read().splitlines(), lambda p: any(p.is_relative_to(r) for r in roots))
    dsos = [dict(path=str(p), inode=p.stat().st_ino, sha256=sha256_file(p)) for p in sorted(mapped.values())]
    if triton_hashes is None:
        kernel = getattr(sys.modules.get('triton.compiler.compiler'), 'CompiledKernel', None)
        triton_hashes = set()
        for obj in (gc.get_objects() if kernel is not None else ()):
            if type(obj) is kernel and type(digest := getattr(obj, 'hash', None)) is str and digest.strip():
                triton_hashes.add(digest)
    return dict(candidate_dsos=dsos, triton_hashes=sorted(triton_hashes))


def _worker_maps(channel, proc, deadline, stack):
    channel.settimeout(max(1e-6, deadline - time.monotonic()))
    msg, ancillary, flags, _ = channel.recvmsg(1, socket.CMSG_SPACE(array('i').itemsize) + socket.CMSG_SPACE(12),
                                               socket.MSG_CMSG_CLOEXEC)
    fds, sender = [], None
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            for fd in array('i', data):
                stack.callback(os.close, fd)
                fds.append(fd)
        elif level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS:
            sender, _, _ = struct.unpack('=iII', data)
    if not msg:
        raise EOFError('invalid worker maps handshake')
    if msg != b'M' or flags & socket.MSG_CTRUNC or len(fds) != 1 or not sender:
        raise ValueError('invalid worker maps handshake')
    if sender != proc.pid and (proc.isolation_mode != 'bwrap' or os.getpgid(sender) != proc.pid):
        raise ValueError('unexpected maps sender')
    if os.readlink(f'/proc/self/fd/{fds[0]}') != f'/proc/{sender}/maps':
        raise ValueError('incorrect maps descriptor')
    channel.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 0)
    return sender, fds[0]


def _worker_call(channel, op, state, fn, clock, barrier, *, backend, device, capture):
    """Finish the call and its synchronization before committing any reply bytes."""
    if op == b'M':
        steps, = struct.unpack('!I', _recv(channel, 4))
    payload = b''
    collecting = False
    try:
        if op == b'C':
            payload = struct.pack('!d', state.call(fn, clock, barrier))
        elif op == b'M':
            validate_timing('graph_replay', steps)
            payload = struct.pack('!dd', *state.replay_graph(steps, clock, barrier))
        elif op == b'G':
            if backend is None:
                raise ValueError('graph capture requires an accelerator')
            state.capture_graph(fn, backend, device, barrier)
        elif op == b'N':
            slot_count, = struct.unpack('!I', _recv(channel, 4))
            _validate_slot_count(slot_count)
            if backend is None:
                raise ValueError('graph capture requires an accelerator')
            state.capture_graph(fn, backend, device, barrier, slot_count=slot_count)
            payload = struct.pack('!I', state.slot_count)
        elif op == b'K':
            collecting = True
            capture.collect(state, fn, barrier)
            collecting = False
            barrier()
        elif op in (b'F', b'B'):
            collecting = True
            if op == b'F':
                capture.open_continuous(barrier)
            else:
                capture.prepare(barrier, continuous=True)
            collecting = False
            barrier()
        elif op == b'Z':
            if capture is None:
                raise ValueError('DVFS boost requires an Ascend timer')
            collecting = True
            capture.boost_dvfs(barrier)
            collecting = False
        elif op == b'V':
            count, = struct.unpack('!I', _recv(channel, 4))
            if type(count) is not int or not 0 <= count <= 256 or state is None:
                raise ValueError('invalid bulk warmup')
            for _ in range(count):
                state.run(fn)
                if state.pristine_by_index:
                    barrier()
                    state._restore_writable()
                    barrier()
            barrier()
        elif op == b'T':
            payload = _json_frame(state.trace(fn, barrier))
        else:
            raise ValueError('unknown worker call')
    except Exception as exc:
        reply = _error_frame(exc, capture=collecting)
    else:
        reply = b'R' + payload
    channel.sendall(reply)
    return reply.startswith(b'R')


def _load_packet(rt, path):
    try:
        return rt.load(path, map_location='cpu', weights_only=False, mmap=True)
    except TypeError:
        return rt.load(path, map_location='cpu', weights_only=False)


def worker_main():
    fd, root, entrypoint, packet, device, proc_dir, timer, *affinity = sys.argv[1:]
    if affinity:
        with suppress(OSError):
            os.sched_setaffinity(0, set(map(int, affinity[0].split(','))))
    with socket.socket(fileno=int(fd)) as channel:
        sandbox._syscheck(ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0), 'prctl')
        with ExitStack() as stack:
            directory = int(proc_dir) if proc_dir else None
            if directory is not None:
                stack.callback(os.close, directory)
            maps = os.open('self/maps' if proc_dir else '/proc/self/maps', os.O_RDONLY | os.O_CLOEXEC, dir_fd=directory)
            stack.callback(os.close, maps)
            channel.sendmsg([b'M'], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array('i', [maps]))])
        _configure_triton_cache()
        if sys.platform == 'linux' and str(device).startswith('npu'):
            _configure_ascend_triton_dlclose()
        # CANN 9.3 must finish importing torch_npu before the profiler gets its work path.
        rt = load_torch_runtime(device)
        if timer:
            os.environ['ASCEND_WORK_PATH'] = os.environ['TMPDIR']
        try:
            capture = ascend_timing.KernelCapture(timer, rt, device) if timer else None
            backend = None if device == 'cpu' else getattr(rt, rt.device(device).type)
            sync = backend.synchronize if backend is not None else None

            def barrier():
                if sync:
                    sync(device)
        except ascend_timing.CaptureError as exc:
            channel.sendall(_error_frame(exc, capture=True))
            return
        roots = (Path.cwd(), Path(os.environ['TMPDIR']))
        clock = time.perf_counter_ns
        balanced = timer in ascend_sampling.BALANCED_METHODS
        fn = _load_entrypoint(entrypoint, root, rt)
        active_triton_hashes: set[str] = set()
        tracker_installed = False
        case_tracked = False
        state = None
        with rt.no_grad():
            barrier()
            channel.sendall(b'R')
            while True:
                op = _recv(channel, 1)
                if op == b'Q':
                    return
                if op in (b'C', b'M', b'G', b'N', b'K', b'T', b'Z', b'V') or (balanced and op in (b'F', b'B')):
                    if not _worker_call(channel, op, state, fn, clock, barrier, backend=backend,
                                        device=device, capture=capture):
                        return
                    if not tracker_installed and op in (b'C', b'G', b'N', b'T'):
                        tracker_installed = _install_triton_tracker(active_triton_hashes)
                    continue
                if op in (b'L', b'S', b'U'):
                    pkt = _load_packet(rt, packet)
                    if op == b'L':
                        active_triton_hashes.clear()
                        if not tracker_installed:
                            tracker_installed = _install_triton_tracker(active_triton_hashes)
                        case_tracked = tracker_installed
                        state = _CaseState(rt, device, pkt, chunked_digest=balanced)
                    elif op == b'S':
                        state.switch(pkt)
                    else:
                        state.update_bases(pkt)
                    del pkt
                elif op == b'X':
                    state = None
                    active_triton_hashes.clear()
                    gc.collect()
                    if backend is not None:
                        _select_device(rt, device)
                        backend.empty_cache()
                elif op == b'W':
                    state._restore_writable()
                elif op == b'F':
                    if capture is None:
                        raise ValueError('continuous capture requires an Ascend timer')
                    capture.open_continuous(barrier)
                elif op == b'B':
                    capture.prepare(barrier, continuous=True)
                elif op == b'D':
                    _send_captures(channel, capture)
                    continue
                elif op in (b'O', b'P'):
                    state.export(channel, probe=op == b'P')
                    continue
                elif op == b'I':
                    state.audit(channel, barrier)
                    continue
                elif op == b'A':
                    hashes = active_triton_hashes if case_tracked else None
                    _send_json(channel, _inspect_runtime(root, extra_roots=roots, triton_hashes=hashes))
                    continue
                else:
                    raise ValueError('unknown worker command')
                barrier()
                channel.sendall(b'R')


def _verify_layout(actual, expected, strict):
    if actual == expected:
        return
    if (not isinstance(actual, dict) or not isinstance(expected, dict) or actual.keys() != expected.keys()
            or not {'tree', 'layout', 'aliases'} <= expected.keys()
            or actual['tree'] != expected['tree'] or actual['aliases'] != expected['aliases']
            or actual.get('output_aliases') != expected.get('output_aliases')):
        raise ValueError('output structure or aliases differ')
    for i, (got, want) in enumerate(zip(actual['layout'], expected['layout'], strict=True)):
        exact = (strict is True or (strict and want['path'] in strict) or expected['aliases'][str(i)]
                 or expected.get('output_aliases', {}).get(str(i)))
        fields = want if exact else ('dtype', 'shape', 'device', 'path')
        if not isinstance(got, dict) or got.keys() != want.keys() or any(got[k] != want[k] for k in fields):
            raise ValueError('output dtype, shape, device or required view layout differs')


def _sort_input(rt, call):
    from collections.abc import Mapping

    if not isinstance(call, Mapping):
        return None
    args = call.get('args')
    tensor = args[0] if args else (call.get('kwargs') or {}).get('self')
    if isinstance(tensor, rt.Tensor):
        return tensor.detach().resolve_conj().resolve_neg().to('cpu', copy=True)
    return None


def _verify_unstable_sort_indices(runtime, input_tensor, expected_values, actual_indices,
                                  dim) -> tuple[bool, int, int, float, float]:
    import sys

    if input_tensor.ndim == 0:
        flat = actual_indices.reshape(-1)
        ok = bool(runtime.equal(flat, runtime.zeros_like(flat)))
        return ok, (actual_indices.numel() if ok else 0), 0, 0.0, 0.0
    dim %= input_tensor.ndim
    if actual_indices.shape != input_tensor.shape or expected_values.shape != input_tensor.shape:
        return False, 0, 0, 0.0, 0.0
    n = input_tensor.shape[dim]
    if n == 0 or actual_indices.numel() == 0:
        return True, 0, 0, 0.0, 0.0
    in_bounds = (actual_indices >= 0) & (actual_indices < n)
    if not bool(in_bounds.all()):
        return False, int(in_bounds.sum()), 0, float(n), 1.0
    sorted_idx = runtime.sort(actual_indices, dim=dim).values
    arange = runtime.arange(n, dtype=actual_indices.dtype, device=actual_indices.device)
    arange = arange.view([n if d == dim else 1 for d in range(actual_indices.ndim)]).expand_as(actual_indices)
    if not bool(runtime.equal(sorted_idx, arange)):
        matched = int((sorted_idx == arange).sum())
        return False, matched, 0, float(n), 1.0

    gather_idx = actual_indices if actual_indices.dtype == runtime.int64 else actual_indices.to(runtime.int64)
    gathered = runtime.gather(input_tensor, dim, gather_idx)
    if not gathered.is_floating_point() and not gathered.is_complex():
        if runtime.equal(gathered, expected_values):
            return True, actual_indices.numel(), 0, 0.0, 0.0
        matched = int((gathered == expected_values).sum())
        max_abs = (float((gathered.to(runtime.float64) - expected_values.to(runtime.float64)).abs().max())
                   if gathered.dtype != runtime.bool else 1.0)
        return False, matched, 0, max_abs, 1.0

    actual = gathered.to(runtime.float64)
    expected = expected_values.to(runtime.float64)
    same = (actual == expected) | (runtime.isnan(actual) & runtime.isnan(expected))
    finite = runtime.isfinite(actual) & runtime.isfinite(expected)
    unexpected = ~(finite | same)
    nf = int(unexpected.sum())
    max_abs = max_rel = 0.0
    if finite.any():
        diff = (actual[finite] - expected[finite]).abs()
        max_abs = min(float(diff.max()), sys.float_info.max)
        max_rel = min(float((diff / expected[finite].abs().clamp_min(1e-12)).max()), sys.float_info.max)
    return bool(same.all()), int(same.sum()), nf, max_abs, max_rel


def _verify_unstable_sort_probes(runtime, input_tensor, expected_values, actual_indices, shape, dim,
                                 picks) -> tuple[bool, int, int, float, float]:
    import math
    import sys

    if not picks:
        return True, 0, 0, 0.0, 0.0
    if input_tensor.ndim == 0:
        matched = sum(1 for v in actual_indices.tolist() if v == 0)
        return matched == len(picks), matched, 0, 0.0, 0.0

    dim %= input_tensor.ndim
    n = input_tensor.shape[dim]
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    seen_by_slice = {}
    ok = True
    matched = nf = 0
    max_abs = max_rel = 0.0
    for pos, idx, want_t in zip(picks, actual_indices.tolist(), expected_values, strict=True):
        coord = tuple((pos // stride) % size for stride, size in zip(strides, shape, strict=True))
        slice_key = tuple(c for d, c in enumerate(coord) if d != dim)
        bucket = seen_by_slice.setdefault(slice_key, set())
        if not (0 <= idx < n) or idx in bucket:
            ok = False
            max_abs = max(max_abs, float(n))
            max_rel = max(max_rel, 1.0)
            continue
        bucket.add(idx)
        src_coord = tuple(idx if d == dim else c for d, c in enumerate(coord))
        got_t = input_tensor[src_coord]
        if not got_t.is_floating_point() and not got_t.is_complex():
            if got_t.item() == want_t.item():
                matched += 1
            else:
                ok = False
                err = 1.0 if got_t.dtype == runtime.bool else abs(float(got_t.item()) - float(want_t.item()))
                max_abs = max(max_abs, err)
                max_rel = max(max_rel, 1.0)
            continue

        g, w = float(got_t.item()), float(want_t.item())
        if g == w or (math.isnan(g) and math.isnan(w)):
            matched += 1
            continue
        ok = False
        if math.isfinite(g) and math.isfinite(w):
            diff = abs(g - w)
            max_abs = max(max_abs, min(diff, sys.float_info.max))
            max_rel = max(max_rel, min(diff / max(abs(w), 1e-12), sys.float_info.max))
        else:
            nf += 1
    return ok, matched, nf, max_abs, max_rel


def _metrics(runtime, stream, expected, native, tolerance, deadline, *, check_stride=False, bit_exact=False,
             sort_check=None):
    with _bounded_cpu_threads(runtime):
        desc, refs = expected
        _verify_layout(_json(stream, deadline), desc, check_stride)
        overrides = tolerance.get('per_output', {})
        if overrides and overrides.keys() - {str(i) for i in range(len(refs))}:
            raise ValueError('per-output tolerance refers to a missing tensor')
        discrete_match = True
        accuracy_passed = True
        ratio, max_abs, max_rel, nonfinite = 1.0, 0.0, 0.0, 0
        for i, reference in enumerate(refs):
            output_tol = overrides.get(str(i), tolerance)
            atol, rtol = output_tol['max_atol'], output_tol['max_rtol']
            rel_floor = max(atol, 1e-12)
            ref = reference.view(-1)
            low = native[i].view(-1) if native is not None else ref
            width, matches = low.element_size(), 0
            # The wire dtype is low.dtype. Keep tiny scalar tolerances out of float32.
            singles = (runtime.float16, runtime.bfloat16, runtime.float32)
            fast = (not bit_exact and (atol > 0 or rtol > 0)
                    and ref.dtype in singles and low.dtype in singles
                    and all(t == 0 or 1e-35 <= t < 1e30 for t in (atol, rtol)))
            starts = range(0, ref.numel(), _CHUNK)
            if sort_check is not None and i == 1 and len(refs) == 2 and not bit_exact:
                if 'picks' in sort_check:
                    picks = sort_check['picks']
                    if ref.numel():
                        data = _recv(stream, len(picks) * width, deadline)
                        actual_idx = runtime.frombuffer(data, dtype=low.dtype)
                    else:
                        actual_idx = runtime.empty(0, dtype=low.dtype, device='cpu')
                    ok, matched, nf, m_abs, m_rel = _verify_unstable_sort_probes(
                        runtime, sort_check['input'], sort_check['expected_values'], actual_idx,
                        sort_check['shape'], sort_check['dim'], picks)
                else:
                    actual_idx = runtime.empty(reference.shape, dtype=low.dtype, device='cpu')
                    flat = actual_idx.reshape(-1)
                    for start in starts:
                        count = min(_CHUNK, ref.numel() - start)
                        data = _recv(stream, count * width, deadline)
                        flat[start:start + count].copy_(runtime.frombuffer(data, dtype=low.dtype))
                    ok, matched, nf, m_abs, m_rel = _verify_unstable_sort_indices(
                        runtime, sort_check['input'], refs[0], actual_idx, sort_check['dim'])
                discrete_match &= ok
                nonfinite += nf
                matches = matched
                max_abs = max(max_abs, m_abs)
                max_rel = max(max_rel, m_rel)
                starts = ()
            for start in starts:
                piece = ref[start:start + _CHUNK]
                exact = low[start:start + piece.numel()]
                actual = runtime.frombuffer(_recv(stream, piece.numel() * width, deadline), dtype=low.dtype)
                if not actual.is_floating_point() and not actual.is_complex():
                    if bit_exact and actual.dtype == runtime.bool:
                        actual, exact = actual.view(runtime.uint8), exact.view(runtime.uint8)
                    if runtime.equal(actual, exact):
                        matches += actual.numel()
                        continue
                    discrete_match = False
                    diff_mask = actual != exact
                    if width > 1 and not actual.dtype.is_signed:
                        # Gather through a signed view for unsigned dtypes without masked indexing.
                        signed = getattr(runtime, f'int{8 * width}')
                        got = actual.view(signed)[diff_mask].view(actual.dtype).tolist()
                        want = exact.view(signed)[diff_mask].view(exact.dtype).tolist()
                    else:
                        got, want = actual[diff_mask].tolist(), exact[diff_mask].tolist()
                    matches += actual.numel() - len(got)
                    for value, reference_value in zip(got, want, strict=True):
                        error = abs(value - reference_value)
                        max_abs = max(max_abs, error)
                        max_rel = max(max_rel, error / max(abs(reference_value), rel_floor))
                    continue
                if fast:
                    a, b = piece.float(), actual.float()
                    ref_finite = runtime.isfinite(a)
                    finite = ref_finite & runtime.isfinite(b)
                    abs_a = a.abs()
                    diff = (b - a).abs_()
                    margin = atol + rtol * abs_a
                    if native is not None:
                        n = exact.float()
                        n_finite = runtime.isfinite(n)
                        margin += 1.5 * runtime.where(ref_finite & n_finite, (n - a).abs(), 0.)
                        finite &= n_finite
                    # Leave a wide rounding guard and keep relative errors representable.
                    safe = (finite & (abs_a < 1e37) & (diff < min(1e37, 1e38 * rel_floor))
                            & (margin >= 1e-35) & (margin < math.inf) & (diff <= margin * .99))
                    all_safe = bool(safe.all())
                    if all_safe or safe.any():
                        if all_safe:
                            matches += a.numel()
                        else:
                            matches += int(safe.sum())
                            rem = ~safe
                            # Mask both operands so a rejected NaN cannot hide a finite maximum.
                            diff.masked_fill_(rem, 0.)
                            abs_a.masked_fill_(rem, 0.)
                            piece, actual, exact = piece[rem], actual[rem], exact[rem]
                        max_abs = max(max_abs, float(diff.max()))
                        max_rel = max(max_rel, float((diff / abs_a.clamp_min_(rel_floor)).max()))
                        if all_safe:
                            continue
                kind = runtime.complex128 if piece.is_complex() else runtime.float64
                a, b = piece.to(kind), actual.to(kind)
                ref_finite = runtime.isfinite(a)
                finite = ref_finite & runtime.isfinite(b)
                x, y = (runtime.view_as_real(a), runtime.view_as_real(b)) if piece.is_complex() else (a, b)
                expected_nonfinite = (x == y) | (runtime.isnan(x) & runtime.isnan(y))
                if piece.is_complex():
                    expected_nonfinite = expected_nonfinite.all(dim=-1)
                n = exact.to(kind) if native is not None else None
                if n is not None:
                    native_overflow = ref_finite & runtime.isinf(n)
                    expected_nonfinite |= native_overflow & (n == b)
                unexpected = ~(finite | expected_nonfinite)
                nonfinite += int(unexpected.sum())
                diff = runtime.where(finite, (b - a).abs(), 0.0)
                denom = runtime.where(ref_finite, a.abs(), 0.0)
                if finite.any():
                    max_abs = max(max_abs, float(diff[finite].max()))
                    max_rel = max(max_rel, float((diff[finite] / denom[finite].clamp_min(rel_floor)).max()))
                if bit_exact:
                    equal = (exact.view(runtime.uint8).reshape(-1, width) == actual.view(runtime.uint8).reshape(-1, width)).all(1)
                elif atol == 0 and rtol == 0:
                    equal = expected_nonfinite
                else:
                    margin = atol + rtol * denom
                    if n is not None:
                        margin += 1.5 * runtime.where(ref_finite & runtime.isfinite(n), (n - a).abs(), 0.0)
                    equal = (finite & (diff <= margin)) | (~finite & expected_nonfinite)
                matches += int((equal & ~unexpected).sum())
            if ref.numel():
                matched = matches / ref.numel()
                ratio = min(ratio, matched)
                accuracy_passed &= matched >= output_tol['required_match_ratio']
        return dict(max_abs_diff=max_abs, max_rel_diff=min(max_rel, sys.float_info.max), match_ratio=ratio,
                    nonfinite_count=nonfinite, passed=discrete_match and not nonfinite and accuracy_passed)


class _PacketStage:
    """Serialize each judge-owned packet once for all blocks and any retry."""

    def __init__(self, rt, work_dir):
        self.rt, self.work_dir = rt, work_dir
        self.paths = {}

    def __enter__(self):
        self.staged = Path(tempfile.mkdtemp(prefix='staged-', dir=self.work_dir))
        self.staged.chmod(0o700)
        return self

    def path_for(self, key, payload):
        if key not in self.paths:
            path = self.staged / f'{key}.pt'
            with path.open('xb') as stream:
                self.rt.save(payload, stream)
            path.chmod(0o444)
            self.paths[key] = path
        return self.paths[key]

    def __exit__(self, *exc):
        shutil.rmtree(self.staged, ignore_errors=True)


class _IsolatedArm:
    def __init__(self, name='candidate'):
        self.name = name
        self.stack, self.logs = ExitStack(), ()
        self.proc = self.packet = None

    def ack(self, command, deadline):
        if command:
            self.sock.sendall(command)
        tag = _recv(self.sock, 1, deadline)
        if tag == b'R':
            return
        if tag != b'E':
            raise ValueError('invalid worker status')
        size, = struct.unpack('!I', _recv(self.sock, 4, deadline))
        if not 0 < size <= _MAX_ERROR:
            raise ValueError('invalid worker error size')
        try:
            data = json.loads(_recv(self.sock, size, deadline).decode('utf-8'))
        except (ValueError, RecursionError) as exc:
            raise ValueError('invalid worker error JSON') from exc
        if (not isinstance(data, dict) or not isinstance(data.get('error_class'), str)
                or not isinstance(data.get('error_module', ''), str) or not isinstance(data.get('message'), str)
                or 'category' not in data or data['category'] is not None and not isinstance(data['category'], str)):
            raise ValueError('invalid worker error fields')
        raise _WorkerCallError(data, self.name, getattr(self.proc, 'isolation_mode', 'not_started'), command=command)

    def select(self, rt, command, payload, deadline):
        self.packet.unlink(missing_ok=True)
        with self.packet.open('xb') as stream:
            rt.save(payload, stream)
        self.packet.chmod(0o444)
        self.ack(command, deadline)

    def select_staged(self, staged_path, command, deadline):
        self.packet.unlink(missing_ok=True)
        try:
            try:
                os.link(staged_path, self.packet)
            except OSError:
                with self.packet.open('xb') as dst, staged_path.open('rb') as src:
                    shutil.copyfileobj(src, dst)
                self.packet.chmod(0o444)
            self.ack(command, deadline)
        finally:
            self.packet.unlink(missing_ok=True)

    def call(self, deadline):
        return self._timed_call(b'C', 1, deadline)

    def capture_multi_slot(self, slot_count, deadline):
        _validate_slot_count(slot_count)
        self.ack(b'N' + struct.pack('!I', slot_count), deadline)
        accepted, = struct.unpack('!I', _recv(self.sock, 4, deadline))
        if accepted != slot_count:
            raise ValueError('unexpected multi-slot capture count')
        return accepted

    def replay_call(self, steps, deadline):
        return self._timed_call(b'M' + struct.pack('!I', steps), steps, deadline)

    def _timed_call(self, command, steps, deadline):
        fmt = '!dd' if command.startswith(b'M') else '!d'
        size = struct.calcsize(fmt)
        start = time.perf_counter_ns()
        self.ack(command, deadline)
        frame = _recv(self.sock, size, deadline)
        elapsed = (time.perf_counter_ns() - start) / 1e3 / steps
        if elapsed <= 0:
            raise ValueError('missing judge timing interval')
        worker, *device = struct.unpack(fmt, frame)
        return elapsed, worker if 0 < worker <= elapsed else None, *device

    def close(self, graceful):
        try:
            if self.proc is not None and self.proc.poll() is None:
                if graceful:
                    with suppress(Exception):
                        self.sock.sendall(b'Q')
                        self.proc.wait(timeout=2)
                if self.proc.poll() is None:
                    sandbox._kill(self.proc.pid)
        finally:
            self.stack.close()


def _local_numa_cpus():
    """Choose one allowed node, preferring the CPU currently running the judge."""
    with suppress(AttributeError, OSError, ValueError):
        paths = sorted(Path('/sys/devices/system/node').glob('node[0-9]*/cpulist'))
        if len(paths) < 2:
            return None
        allowed = os.sched_getaffinity(0)
        current = -1
        with suppress(AttributeError, OSError):
            current = ctypes.CDLL(None).sched_getcpu()
        fallback = None
        for path in paths:
            cpus = set()
            for part in filter(None, path.read_text().strip().split(',')):
                lo, _, hi = part.partition('-')
                cpus.update(range(int(lo), int(hi or lo) + 1))
            cpus &= allowed
            if cpus:
                choice = int(path.parent.name[4:]), cpus
                if current in cpus:
                    return choice
                fallback = fallback or choice
        return fallback


class _PairedWorkerPool:
    def __init__(self, work, targets, device, child, timeout, cases, timer=None):
        self.work, self.targets, self.device, self.child = work, targets, device, child
        self.timer = timer
        self.env, self.arms = dict(os.environ), {}
        self.lifetime = max(timeout * (cases + 1), 1200.)
        self.cpu_affinity_node = self.original_affinity = self.cpus = None
        if choice := _local_numa_cpus():
            node, cpus = choice
            with suppress(OSError):
                original = os.sched_getaffinity(0)
                os.sched_setaffinity(0, cpus)
                self.original_affinity, self.cpu_affinity_node, self.cpus = original, node, cpus

    def start(self, arm, name, deadline):
        # The unbound entry point also accepts a standalone launch configuration.
        if not hasattr(self, '_launch_worker'):
            _PairedWorkerPool._launch_worker(self, arm, name)
            return _PairedWorkerPool._finish_start(self, arm, deadline)
        self._launch_worker(arm, name)
        self._finish_start(arm, deadline)

    def _launch_worker(self, arm, name):
        root, entry = self.targets[name]
        kind, ordinal = sandbox.parse_device(self.device)
        _, card = sandbox.narrow_visible_devices(kind, ordinal, self.env)
        arm.card = card
        scratch = Path(tempfile.mkdtemp(prefix=name + '-', dir=self.work))
        cache = scratch / 'triton_cache'
        cache.mkdir()
        cache.chmod(0o1777)
        sandbox.prepare_rw_dir(scratch, kind, card)
        packets = Path(tempfile.mkdtemp(prefix='packets-', dir=self.work))
        packets.chmod(0o711)
        arm.packet, arm.scratch = packets / 'inputs.pt', scratch
        engine = self.work / 'engine'
        env = dict(self.env, HOME=str(scratch), TMPDIR=str(scratch), TRITON_CACHE_DIR=str(cache), PYTHONPATH=str(engine))
        if kind == 'npu' or self.timer in ascend_timing.MSPTI_METHODS:
            paths = [engine]
            sdk = env.get('ASCEND_HOME_PATH') or env.get('ASCEND_TOOLKIT_HOME')
            opp = env.get('ASCEND_OPP_PATH')
            if sdk:
                paths.append(Path(sdk) / 'python/site-packages')
            if opp or sdk:
                tbe = (Path(opp) if opp else Path(sdk) / 'opp') / 'built-in/op_impl/ai_core/tbe'
                if tbe.is_dir():
                    paths.append(tbe)
            env['PYTHONPATH'] = os.pathsep.join(map(str, dict.fromkeys(paths)))
        ro = [engine, root, packets]
        for key in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME', 'ASCEND_OPP_PATH', 'ASCEND_AICPU_PATH', 'TOOLCHAIN_HOME', 'CUDA_HOME'):
            if env.get(key):
                ro.append(Path(env[key]))
        driver = Path('/usr/local/Ascend/driver')
        if driver.is_dir():
            ro.append(driver)
        sock, child = socket.socketpair()
        arm.sock = arm.stack.enter_context(sock)
        arm.stack.enter_context(child)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        arm.cache = os.open(cache, os.O_DIRECTORY | os.O_NOFOLLOW)
        arm.stack.callback(os.close, arm.cache)
        fds = [child.fileno()]
        if sandbox.uses_bwrap(kind):
            fds.append(os.open('/proc', os.O_DIRECTORY | os.O_PATH))
            arm.stack.callback(os.close, fds[-1])
        cmd = [sys.executable, '-B', '-m', 'kanon_bench.eval.base.wire', str(fds[0]), str(root), entry,
               str(arm.packet), str(self.child), str(fds[1]) if len(fds) == 2 else '', self.timer or '']
        if self.cpus:
            cmd.append(','.join(map(str, sorted(self.cpus))))
        arm.proc, _, arm.logs = arm.stack.enter_context(sandbox._session(
            cmd, cwd=scratch, env=env, ro_binds=ro, rw_binds=[scratch], device=self.device,
            timeout=self.lifetime, pass_fds=tuple(fds)))
        child.close()

    def _finish_start(self, arm, deadline):
        arm.pid, arm.maps = _worker_maps(arm.sock, arm.proc, deadline, arm.stack)
        arm.ack(None, deadline)

    def _get_arm(self, name):
        arm = self.arms.get(name)
        if arm is not None and arm.proc is not None and arm.proc.poll() is not None:
            self.discard(name)
            arm = None
        if arm is None:
            arm = self.arms[name] = _IsolatedArm(name)
        return arm

    def _record_failure(self, exc, arm, deadline):
        # EOF can precede waitpid, especially through bwrap. Never attribute
        # the teardown signal to the worker or reuse a failed device context.
        exc.arm_name = arm.name
        exc.isolation_mode = getattr(arm.proc, 'isolation_mode', 'not_started')
        closed = (EOFError, ConnectionError)
        if arm.proc is not None:
            grace = .5 if isinstance(exc, closed) or isinstance(exc.__cause__, closed) else .05
            with suppress(OSError, subprocess.TimeoutExpired):
                arm.proc.wait(timeout=max(0., min(grace, deadline - time.monotonic())))
        exc.worker_returncode = arm.proc.poll() if arm.proc is not None else None
        if exc.worker_returncode is not None:
            for log in arm.logs:
                log.join(timeout=.1)
        if arm.logs:
            exc.worker_stdout, exc.worker_stderr = (sandbox._log_text(log, self.env) for log in arm.logs)

    def prestart_all(self, names, deadline):
        # PR_SET_PDEATHSIG follows the launching thread. Overlap initialization
        # by deferring both handshakes, keeping both launches on the judge thread.
        split = type(self).start is _PairedWorkerPool.start and 'start' not in self.__dict__
        pending = []
        arm = None
        try:
            for name in names:
                arm = self._get_arm(name)
                if arm.proc is not None:
                    continue
                if split:
                    self._launch_worker(arm, name)
                    pending.append(arm)
                else:
                    self.start(arm, name, deadline)
            for arm in pending:
                self._finish_start(arm, deadline)
        except BaseException as exc:
            try:
                if arm is not None:
                    self._record_failure(exc, arm, deadline)
            finally:
                self.retire_arms()
            raise

    @contextmanager
    def arm(self, name, deadline):
        arm = self._get_arm(name)
        try:
            if arm.proc is None:
                self.start(arm, name, deadline)
            yield arm
            arm.ack(b'X', deadline)
        except Exception as exc:
            try:
                self._record_failure(exc, arm, deadline)
            finally:
                self.discard(name)
            raise
        finally:
            if arm.packet is not None:
                arm.packet.unlink(missing_ok=True)

    def discard(self, name):
        if (arm := self.arms.pop(name, None)) is not None:
            with suppress(Exception):
                arm.close(False)

    def retire_arms(self, *, graceful=False):
        while self.arms:
            with suppress(Exception):
                self.arms.popitem()[1].close(graceful)

    def close(self):
        # On controller cancellation the worker may be stuck inside a kernel.
        # Tear down both process groups before the outer judge's kill deadline.
        graceful = not isinstance(sys.exc_info()[1], (SystemExit, KeyboardInterrupt))
        try:
            self.retire_arms(graceful=graceful)
        finally:
            if self.original_affinity is not None:
                with suppress(OSError):
                    os.sched_setaffinity(0, self.original_affinity)
                self.original_affinity = None


def _expected_trajectory_steps(rt, packet, fn, device, child, steps, *, oracle=False, chunked_digest: bool = False):
    state = _CaseState(rt, device, dict(packet, destination=None) if oracle else packet)
    sync = None if device == 'cpu' else getattr(rt, child.type).synchronize
    snapshots = []
    with rt.no_grad():
        if sync:
            sync(device)
        for _ in range(steps):
            start = time.perf_counter_ns()
            state.run(fn)
            if sync:
                sync(device)
            us = (time.perf_counter_ns() - start) / 1e3
            desc, leaves = state.describe(child)
            values = [t.resolve_conj().resolve_neg().to('cpu', copy=True, memory_format=rt.contiguous_format)
                      for t in leaves]
            snapshots.append((desc, values, us))
        digest = None
        if not oracle:
            digest = state.input_digest(chunked_digest=True) if chunked_digest else state.input_digest()
    return [(desc, values, digest, us) for desc, values, us in snapshots]


def _expected_isolated(rt, pool, packet, deadline, *, steps=1, chunked_digest: bool = False):
    # The native worker chooses its audit format at startup, just like the candidate.
    if chunked_digest and pool.timer not in ascend_sampling.BALANCED_METHODS:
        raise ValueError('chunked input audit requires a balanced worker')
    snapshots = []
    with pool.arm('native', deadline) as arm:
        arm.select(rt, b'L', packet, deadline)
        for _ in range(steps):
            elapsed = arm.call(deadline)[0]
            arm.sock.sendall(b'O')
            desc = _json(arm.sock, deadline)
            values = []
            for meta in desc['layout']:
                shape = tuple(meta['shape'])
                dtype = getattr(rt, meta['dtype'].removeprefix('torch.'))
                value = rt.empty(shape, dtype=dtype, device='cpu')
                flat = value.reshape(-1)
                width = value.element_size()
                for start in range(0, flat.numel(), _CHUNK):
                    count = min(_CHUNK, flat.numel() - start)
                    data = bytearray(_recv(arm.sock, count * width, deadline))
                    flat[start:start + count].copy_(rt.frombuffer(data, dtype=dtype).clone())
                values.append(value)
            snapshots.append((desc, values, elapsed))
        # I restores writable inputs, so audit only after the final snapshot.
        arm.sock.sendall(b'I')
        digest = _recv(arm.sock, 32, deadline)
    return [(desc, values, digest, us) for desc, values, us in snapshots]


def _slot_probe_info(slot):
    desc, refs, low, _ = slot
    widths = [(low[i] if low is not None else ref).element_size() if meta.get('device') != 'cpu' else None
              for i, (meta, ref) in enumerate(zip(desc['layout'], refs, strict=True))]
    return all(width is None or width <= 16 for width in widths), widths


def _check(arm, rt, expected, tolerance, strict, deadline, probe, *, d2h_counts=None, sort_check=None):
    return _check_frames(arm, rt, expected, 1, tolerance, strict, deadline, probe,
                         d2h_counts=d2h_counts, sort_check=sort_check)[0]


def _check_multi_slot(arm, rt, expected, slot_count, tolerance, strict, deadline, probe, *, sort_check=None):
    checks = _check_frames(arm, rt, expected, slot_count, tolerance, strict, deadline, probe,
                           sort_check=sort_check)
    return dict(passed=all(c['passed'] for c in checks),
                match_ratio=min(c['match_ratio'] for c in checks),
                max_abs_diff=max(c['max_abs_diff'] for c in checks),
                max_rel_diff=max(c['max_rel_diff'] for c in checks),
                nonfinite_count=sum(c['nonfinite_count'] for c in checks))


def _check_frames(arm, rt, expected, slot_count, tolerance, strict, deadline, probe, *, d2h_counts=None,
                  sort_check=None):
    probe = probe and tolerance['required_match_ratio'] == 1.0
    arm.sock.sendall(b'P' if probe else b'O')
    queries = [None] * slot_count
    if probe:
        rng = secrets.SystemRandom()
        queries = [[rng.sample(range(t.numel()), min(3, t.numel())) for t in expected[1]]
                   for _ in range(slot_count)]
        if d2h_counts is not None:
            _, widths = _slot_probe_info(expected)
            for picks in queries:
                for width, indices in zip(widths, picks, strict=True):
                    if width is not None and indices:
                        d2h_counts[width] += len(indices)
        _send_json(arm.sock, queries[0] if slot_count == 1 else queries)
    return [_check_frame(arm, rt, expected, tolerance, strict, deadline, picks, sort_check=sort_check)
            for picks in queries]


def _check_frame(arm, rt, expected, tolerance, strict, deadline, picks, *, sort_check=None):
    desc, refs, low, _ = expected
    frame_sort = sort_check
    if picks is not None:
        if sort_check is not None and len(refs) == 2:
            idx_picks = picks[1]
            val_raw = refs[0].view(-1).view(rt.uint8).reshape(-1, refs[0].element_size())
            expected_at_picks = val_raw[idx_picks].reshape(-1).view(refs[0].dtype)
            frame_sort = dict(sort_check, shape=refs[0].shape, picks=idx_picks,
                              expected_values=expected_at_picks)

        def gather(tensors):
            samples = []
            for t, idx in zip(tensors, picks, strict=True):
                raw = t.view(-1).view(rt.uint8).reshape(-1, t.element_size())
                samples.append(raw[idx].reshape(-1).view(t.dtype))
            return samples
        refs, low = gather(refs), None if low is None else gather(low)
    return _metrics(rt, arm.sock, (desc, refs), low, tolerance, deadline, check_stride=strict,
                    bit_exact=tolerance.get('bit_exact') is True,
                    sort_check=frame_sort)


def _sleep_gap(gap_ns):
    target = time.monotonic_ns() + gap_ns
    while (remaining := target - time.monotonic_ns()) > 0:
        time.sleep(remaining / 1_000_000_000)


def _eval_case(rt, case, pool, reference, oracle, timeout, target, expected_so_sha256=None, *,
               isolated_reference=False, overall_deadline=None, forbid_compute_delegation=False,
               allowed_custom_namespace='kanon_op'):
    timer = pool.timer
    adaptive = timer in ascend_sampling.ADAPTIVE_METHODS
    balanced = timer in ascend_sampling.BALANCED_METHODS
    dynamic = adaptive or balanced
    case_deadline = overall_deadline
    if case_deadline is None and dynamic:
        case_deadline = time.monotonic() + timeout
    if case_deadline is not None and time.monotonic() >= case_deadline:
        raise TimeoutError('worker deadline exceeded')
    if callable(case.get('materialize')):
        case.update(case['materialize']())
    if dynamic and any(k in case for k in ('warmup', 'iters', 'replicates', 'max_cv')):
        raise ValueError('explicit iteration counts require a fixed Ascend timer')
    if not dynamic:
        warmup, iters, replicates = (case[k] for k in ('warmup', 'iters', 'replicates'))
        if not (type(warmup) is int and warmup >= 0 and type(iters) is int and iters >= 1
                and type(replicates) is int and 1 <= replicates <= 10):
            raise ValueError('invalid iteration count')
    timing_mode = case.get('timing_mode', 'eager')
    steps = case.get('graph_replay_steps', 16)
    state_mode = case.get('state_replay_mode')
    validate_timing(timing_mode, steps, state_mode)
    if pool.child.type not in ('npu', 'cuda'):
        timing_mode = 'eager'
    mutable = bool(case.get('in_place') or case.get('mutated_paths'))
    if timer == ascend_timing.BALANCED_MSPTI and mutable:
        raise UnsupportedCase('balanced MSPTI does not support mutable inputs; use ascend_profiler_balanced_median')
    state_mode = (state_mode or 'trajectory') if mutable else 'independent'
    effective_steps = steps if timing_mode == 'graph_replay' and state_mode not in ('single_step', 'multi_slot') else 1
    cache = 'conditioned_384m' if balanced else ('conditioned_192m' if timer else 'eager_unconditioned')
    timing = dict(timing_mode=timing_mode, graph_replay_steps=steps, effective_graph_replay_steps=effective_steps,
                  state_replay_mode=state_mode, cache_policy='hot_graph_replay' if timing_mode == 'graph_replay' else cache)
    if (node := getattr(pool, 'cpu_affinity_node', None)) is not None:
        timing['cpu_affinity_node'] = node
    if 'timing_diagnostics' in case:
        case['timing_diagnostics'].update(timing)
    primary, alternate, delta = _packets(rt, case, pool.device)
    paired = pool.targets['native'][1] is not None and 'baseline_us' not in case
    if balanced and (not paired or timing_mode != 'eager' or pool.child.type != 'npu'):
        raise ValueError('Ascend kernel timing requires paired eager NPU calls')
    if timing_mode == 'graph_replay' and state_mode == 'multi_slot':
        writable = {_base_index(primary['layout'], p) for p in primary.get('mutated_paths') or ()}
        if primary['destination'] is not None:
            writable.add(_base_index(primary['layout'], primary['destination']))
        writable_bytes = sum(primary['bases'][i].untyped_storage().nbytes() for i in writable)
        effective_steps = plan_multi_slot_steps(steps, writable_bytes, paired=paired)
        timing['effective_graph_replay_steps'] = effective_steps
        if 'timing_diagnostics' in case:
            case['timing_diagnostics']['effective_graph_replay_steps'] = effective_steps
    tol = check_tolerance({'max_atol': 1e-5, 'max_rtol': 1e-5, 'required_match_ratio': 1.,
                           **case.get('tolerance', {})}, require_ratio=True)
    tol = dict(tol, bit_exact=case.get('bit_exact') is True)
    if case.get('per_output_tolerance'):
        tol['per_output'] = {index: check_tolerance(value, require_ratio=True)
                             for index, value in case['per_output_tolerance'].items()}
    probe_allowed = (tol['required_match_ratio'] == 1.0
                     and all(v['required_match_ratio'] == 1.0 for v in tol.get('per_output', {}).values()))
    primary_sort = alternate_sort = None
    if case.get('unstable_sort'):
        sort_dim = int(case.get('unstable_sort_dim', -1))
        primary_input = _sort_input(rt, case)
        alternate_input = _sort_input(rt, case.get('alternate'))
        if primary_input is not None:
            primary_sort = dict(input=primary_input, dim=sort_dim)
        if alternate_input is not None:
            alternate_sort = dict(input=alternate_input, dim=sort_dim)
    for key in ('args', 'kwargs', 'alternate'):
        case.pop(key, None)
    oracle = case.get('oracle', oracle)
    if isolated_reference and pool.targets['native'][1] is None:
        raise ValueError('isolated reference requires reference_entrypoint')

    trajectory = timing_mode == 'graph_replay' and state_mode == 'trajectory' and steps > 1

    def expectations(packet):
        count = steps if trajectory else 1
        if isolated_reference:
            deadline = case_deadline or time.monotonic() + timeout
            native = _expected_isolated(rt, pool, packet, deadline, steps=count, chunked_digest=balanced)
        else:
            native = _expected_trajectory_steps(rt, packet, reference, pool.device, pool.child, count,
                                                chunked_digest=balanced)
        high = (_expected_trajectory_steps(rt, packet, oracle, pool.device, pool.child, count, oracle=True,
                                          chunked_digest=balanced)
                if oracle is not None else native)
        slots = []
        for (desc, low, digest, _), (other, values, _, _) in zip(native, high, strict=True):
            if oracle is not None and (other['tree'] != desc['tree'] or [v.shape for v in values] != [v.shape for v in low]):
                raise ValueError('oracle and native output structures disagree')
            slots.append((desc, values, low if oracle is not None else None, digest))
        return slots, native[0][3]

    try:
        primary_steps, baseline = expectations(primary)
        alternate_steps, _ = expectations(alternate)
    except Exception as exc:
        exc.arm_name = 'native'
        raise
    first, second = primary_steps[0], alternate_steps[0]
    del alternate
    if pool.child.type != 'cpu':
        _select_device(rt, pool.device)
        getattr(rt, pool.child.type).empty_cache()
    if timer and (not paired or timing_mode != 'eager' or pool.child.type != 'npu'):
        raise ValueError('Ascend kernel timing requires paired eager NPU calls')
    if 'baseline_us' in case:
        baseline = require_finite_number(case['baseline_us'], 'baseline_us')
        if baseline <= 0:
            raise ValueError('invalid baseline latency')
    explicit_stride = case.get('check_stride')
    strict = (bool(case.get('in_place')) or case.get('output_layout') == 'exact'
              or (bool(explicit_stride) if explicit_stride is not None
                  else (pool.targets['native'][1] == 'native:aten.contiguous.default' or target == 'aten.contiguous.default'))
              or {v['path'] for v in case.get('out_tensors', ()) if v.get('check_stride')})
    times, local = {'native': [], 'candidate': []}, {'native': [], 'candidate': []}
    device_times = {'native': [], 'candidate': []}
    checks, traces = [], {}
    accepted_slots = {}
    full_export_failed = False
    deadline = case_deadline or time.monotonic() + timeout

    def record(name, wall, worker, device_us=math.nan):
        times[name].append(wall)
        if worker is not None:
            local[name].append(worker)
        if math.isfinite(device_us) and 0 < device_us <= wall * 1.15 + 5:
            device_times[name].append(device_us)

    def check_output(arm, name, slot, probe, *, slot_count=1, d2h_counts=None):
        if balanced and not probe_allowed:
            probe = False
        sort_ctx = primary_sort if slot is first else alternate_sort if slot is second else None
        extra = {}
        if sort_ctx is not None:
            extra['sort_check'] = sort_ctx
        if slot_count > 1:
            check = _check_multi_slot(arm, rt, slot, slot_count, tol, strict, deadline, probe, **extra)
        else:
            if d2h_counts is not None:
                extra['d2h_counts'] = d2h_counts
            check = _check(arm, rt, slot, tol, strict, deadline, probe, **extra)
        if name == 'candidate':
            checks.append(check)
        elif not check['passed']:
            raise ValueError('native worker differs from reference')
        return check

    def audit(arm, slot):
        arm.sock.sendall(b'I')
        if _recv(arm.sock, 32, deadline) != slot[3]:
            raise ValueError('input post-state differs from native')

    def measure_graph(arm, name):
        multi_slot = timing_mode == 'graph_replay' and state_mode == 'multi_slot' and effective_steps > 1

        def verify(slot, *, probe=False, slot_count=1):
            nonlocal full_export_failed
            full_export_failed = not check_output(arm, name, slot, probe, slot_count=slot_count)['passed']
            return not full_export_failed

        for command, payload, slot in ((b'L', primary, first), (b'S', delta, second)):
            arm.select(rt, command, payload, deadline)
            arm.call(deadline)
            if not verify(slot):
                return
            audit(arm, slot)

        arm.select(rt, b'L', primary, deadline)
        for _ in range(max(1, warmup)):
            arm.call(deadline)
            if mutable:
                audit(arm, first)
        if multi_slot:
            accepted = arm.capture_multi_slot(effective_steps, deadline)
            if type(accepted) is not int or accepted != effective_steps:
                raise ValueError('unexpected multi-slot capture count')
            accepted_slots[name] = accepted
            for slot, next_packet in ((first, delta), (second, primary)):
                arm.replay_call(effective_steps, deadline)
                if not verify(slot, slot_count=accepted):
                    return
                audit(arm, slot)
                arm.select(rt, b'U', next_packet, deadline)
            for index in range(iters):
                record(name, *arm.replay_call(effective_steps, deadline))
                if not verify(first, probe=index + 1 < iters, slot_count=accepted):
                    return
                audit(arm, first)
            return

        arm.ack(b'G', deadline)
        arm.replay_call(1, deadline)
        if not verify(first, probe=True):
            return
        audit(arm, first)
        arm.select(rt, b'U', delta, deadline)
        arm.replay_call(1, deadline)
        if not verify(second, probe=True):
            return
        audit(arm, second)
        arm.select(rt, b'U', primary, deadline)

        timed_slot = primary_steps[-1]
        if trajectory:
            for slots, next_packet in ((primary_steps, delta), (alternate_steps, primary)):
                for slot in slots:
                    arm.replay_call(1, deadline)
                    if not verify(slot):
                        return
                audit(arm, slots[-1])
                arm.select(rt, b'U', next_packet, deadline)

        for index in range(iters):
            record(name, *arm.replay_call(effective_steps, deadline))
            if not verify(timed_slot, probe=index + 1 < iters):
                return
            if mutable or index + 1 == iters:
                audit(arm, timed_slot)

    def capture_call(arm, windows, *, continuous=False):
        if continuous and not windows:
            arm.ack(b'F', deadline)
        for command in ((b'B', b'K') if continuous else (b'K',)):
            if continuous and windows:
                earliest = windows[-1][1] + _CONTINUOUS_GAP_NS
                while (remaining := earliest - time.time_ns()) > 0:
                    time.sleep(remaining / 1_000_000_000)
            start = time.time_ns()
            arm.ack(command, deadline)
            windows.append((start, time.time_ns()))

    trusted_native = (timing_mode == 'eager' and not isolated_reference
                      and str(pool.targets['native'][1]).startswith('native:'))
    pilots, frame_sizes, continuous = {}, [], False
    if adaptive:
        # Run cold initialization before the device pilot. Count the pilot as a
        # warmup, never as a formal sample. Both arms use the same schedule.
        for name in ('native', 'candidate'):
            with pool.arm(name, deadline) as arm:
                arm.select(rt, b'L', primary, deadline)
                windows = []
                for pilot in (False, True):
                    if pilot:
                        capture_call(arm, windows)
                        pilots[name], = _request_capture_times(arm.sock, timer, arm.card, windows, deadline,
                                                               frame_sizes=frame_sizes)
                    else:
                        arm.call(deadline)
                    check = check_output(arm, name, first, probe=pilot or (name == 'native' and trusted_native))
                    audit(arm, first)
                    if not check['passed']:
                        return dict(check, stage='accuracy', speedup=None, runtime_verified=False,
                                    detected_language='unknown', isolation_mode=arm.proc.isolation_mode,
                                    timing_method=timer, diagnostic='candidate failed before adaptive sampling', **timing)
        warmup, iters = ascend_sampling.schedule(pilots['native'], pilots['candidate'])
        # Long attention calls can each generate tens of MiB. Split exports
        # between complete calls and retain headroom for probes and input swaps.
        calls_per_export = max(1, (_MAX_KERNEL_CSV * 3 // 4) // max(frame_sizes))
        # MSPTI activities can drift past the sync acknowledgement even in
        # short batches. Stop its monitor on every call. Only short Profiler
        # calls share a trace, with identical capture rules on both sides.
        continuous = (timer == ascend_timing.ADAPTIVE_PROFILER and calls_per_export > 1
                      and max(pilots.values()) * 1000 < _BATCH_SPAN_NS)

    def batches():
        if not adaptive:
            for index in range(replicates):
                yield index, 1 + warmup, iters
            return
        yield 0, warmup - 1, iters
        extra = ascend_sampling.extension(times['native'], times['candidate'])
        if extra:
            yield 1, 0, extra

    backend = 'ascend' if pool.child.type == 'npu' else pool.child.type

    def check_trace(arm, name):
        arm.ack(b'T', deadline)
        trace = _json(arm.sock, deadline)
        ops = trace.get('ops') if isinstance(trace, dict) else None
        if (not isinstance(ops, list) or len(ops) > 128 or trace.get('overflow') is not False
                or not all(isinstance(s, str) and re.fullmatch(r'[\w.:]{1,128}', s) for s in ops)):
            raise ValueError('invalid or overflowing dispatch trace')
        if name == 'candidate' and target and target in ops:
            raise ValueError('candidate dispatched the restricted native target')
        if name == 'candidate' and forbid_compute_delegation:
            _check_compute_delegation_trace(
                trace, target, allowed_custom_namespace=allowed_custom_namespace)
        traces[name] = list(dict.fromkeys(traces.get(name, []) + ops))
        if len(traces[name]) > 128:
            raise ValueError('overflowing paired dispatch trace')

    def inspect_candidate(arm):
        arm.sock.sendall(b'A')
        report = _json(arm.sock, deadline)
        if not isinstance(report['candidate_dsos'], list) or not all(isinstance(r, dict) for r in report['candidate_dsos']):
            raise ValueError('invalid runtime inspection frame')
        triton = attestation.attest_triton_cache(arm.cache, report['triton_hashes'])
        elf = attestation.attest_runtime_dsos(report['candidate_dsos'], candidate_root=pool.targets['candidate'][0],
                                             extra_roots=(arm.scratch,), worker_pid=arm.pid, maps_fd=arm.maps,
                                             triton_cache_dir=arm.scratch / 'triton_cache', candidate_jit=bool(triton))
        if forbid_compute_delegation:
            bad = sorted({s for d in elf['dsos'] for s in (d.get('forbidden_symbols') or ())})
            if bad:
                elf['errors'].append('candidate links forbidden built-in CANN or ATen operator symbol: '
                                     + ', '.join(bad[:8]))
                elf['runtime_verified'] = False
            op_root = target.split('.', 2)[1] if target and '.' in target else target
            zero = sorted({s for d in elf['dsos'] for s in (d.get('zero_init_symbols') or ())})
            if op_root in attestation.ZERO_FILL_TARGETS and zero:
                elf['errors'].append('candidate links ATen zero-initialization symbol for a zero-fill target: '
                                     + ', '.join(zero[:4]))
                elf['runtime_verified'] = False
        mode = arm.proc.isolation_mode
        built_artifact_loaded = expected_so_sha256 is not None and any(
            d['sha256'] == expected_so_sha256 for d in elf['dsos'])
        if expected_so_sha256 is not None and elf.get(f'has_{backend}_kernel') and not built_artifact_loaded:
            elf['errors'].append('native kernel evidence is missing the mapped build artifact')
            elf['runtime_verified'] = False
        return elf, triton, mode, built_artifact_loaded

    def _measure_formal(continuous_mode):
        nonlocal full_export_failed
        restarted = continuous and not continuous_mode

        def export_due(windows):
            if continuous_mode:
                return len(windows) >= 2 * calls_per_export or time.time_ns() - windows[0][1] >= _BATCH_SPAN_NS
            return timer == ascend_timing.ADAPTIVE_MSPTI or len(windows) >= calls_per_export

        for rep, first_warmed, batch_size in batches():
            stop = first_warmed + batch_size
            if timing_mode == 'eager':
                switch = first_warmed + (1 + secrets.randbelow(batch_size - 1) if batch_size > 1 else 0)
            order = ('native', 'candidate') if paired else ('candidate',)
            for name in (order[::-1] if rep % 2 else order):
                with pool.arm(name, deadline) as arm:
                    if timing_mode == 'graph_replay':
                        measure_graph(arm, name)
                    else:
                        arm.select(rt, b'L', primary, deadline)
                        windows = []
                        for index in range(stop):
                            if index == switch:
                                arm.select(rt, b'S', delta, deadline)
                            slot = second if index >= switch else first
                            if timer and index >= first_warmed:
                                if adaptive and windows and export_due(windows):
                                    times[name].extend(_request_capture_times(
                                        arm.sock, timer, arm.card, windows, deadline, continuous=continuous_mode))
                                    windows.clear()
                                capture_call(arm, windows, continuous=continuous_mode)
                            else:
                                wall, worker = arm.call(deadline)
                                if index >= first_warmed:
                                    record(name, wall, worker)
                            full = index in (0, switch)
                            probe = index >= first_warmed
                            if name == 'native' and trusted_native:
                                probe, full = probe or full, False
                            elif adaptive and name == 'candidate':
                                # The pilot checked first in this worker unless both arms restarted.
                                # Check second after the last call, before draining its capture.
                                full = rep == 0 and (index == stop - 1 or
                                                     index == 0 and (first_warmed == 0 or restarted))
                                probe = probe and not full
                            if full:
                                check = check_output(arm, name, slot, probe=False)
                                if name == 'candidate' and not check['passed']:
                                    audit(arm, slot)
                                    full_export_failed = True
                                    break
                            if probe:
                                check_output(arm, name, slot, probe=True)
                            if index + 1 in (switch, stop):
                                audit(arm, slot)
                            elif mutable:
                                arm.ack(b'W', deadline)
                        if windows:
                            times[name].extend(_request_capture_times(
                                arm.sock, timer, arm.card, windows, deadline, continuous=continuous_mode))
                    if (rep == 0 or adaptive) and not full_export_failed:
                        check_trace(arm, name)
                    if (rep == 0 or adaptive) and name == 'candidate':
                        elf, triton, mode, built_artifact_loaded = inspect_candidate(arm)
                        if adaptive and not elf['runtime_verified']:
                            full_export_failed = True
                if full_export_failed:
                    break
            if full_export_failed:
                break
        return rep, elf, triton, mode, built_artifact_loaded

    def reset_formal(pilot_checks):
        nonlocal full_export_failed
        pool.retire_arms()
        for samples in (times, local, device_times):
            for values in samples.values():
                values.clear()
        traces.clear()
        del checks[pilot_checks:]
        full_export_failed = False

    def _run_balanced(stage):
        nonlocal block_order
        names = ('native', 'candidate')
        mspti = timer == ascend_timing.BALANCED_MSPTI

        def select(arm, command):
            key, payload = ('primary', primary) if command == b'L' else ('delta', delta)
            if stage is None:
                arm.select(rt, command, payload, deadline)
            else:
                arm.select_staged(stage.path_for(key, payload), command, deadline)

        def window(arm, command):
            start = time.time_ns()
            arm.ack(command, deadline)
            return start, time.time_ns()

        def accuracy_failure(check, mode):
            return dict(check, passed=False, stage='accuracy', speedup=None, runtime_verified=False,
                        detected_language='unknown', isolation_mode=mode, timing_method=timer,
                        diagnostic='candidate failed during balanced sampling', **timing)

        pool.prestart_all(names, deadline)
        for name in names:
            with pool.arm(name, deadline) as arm:
                select(arm, b'L')
                arm.call(deadline)
                check = check_output(arm, name, first, probe=name == 'native' and trusted_native)
                audit(arm, first)
                if not check['passed']:
                    return accuracy_failure(check, arm.proc.isolation_mode)

                windows = [window(arm, b'K')]
                frames = _receive_capture_frames(arm, timer, 1, deadline, frame_sizes=frame_sizes)
                check = check_output(arm, name, first, probe=True)
                audit(arm, first)
                if not check['passed']:
                    return accuracy_failure(check, arm.proc.isolation_mode)
                pilots[name], = _score_capture_frames(timer, frames, arm.card, windows)
                del frames

        pilot_checks = len(checks)
        warmups, samples = ascend_sampling.balanced_schedule(pilots['native'], pilots['candidate'])
        calls_per_export = max(1, (_MAX_KERNEL_CSV * 3 // 4) // max(frame_sizes))
        continuous = (calls_per_export > 1 and max(pilots.values()) * 1000 < ascend_timing.BALANCED_BATCH_SPAN_NS
                      and probe_allowed and (not mspti or all(_slot_probe_info(s)[0] for s in (first, second))))
        block_order = secrets.choice(ascend_sampling.BALANCED_BLOCK_ORDERS)
        switches = tuple(1 + secrets.randbelow(samples - 1) for _ in range(2))
        has_partial_writable = mutable and _has_partial_writable(rt, primary)

        def independent_segment(arm, name, slot, count, full_end):
            windows = []
            for index in range(count):
                last = index + 1 == count
                # Independent K stops collection before acknowledging the call.
                windows.append(window(arm, b'K'))
                check = check_output(arm, name, slot, probe=probe_allowed and not (last and full_end))
                if last or not check['passed']:
                    audit(arm, slot)
                elif mutable:
                    arm.ack(b'W', deadline)
                if not check['passed']:
                    return False
                if mspti or last or len(windows) >= calls_per_export:
                    frames = _receive_capture_frames(arm, timer, len(windows), deadline)
                    times[name].extend(_score_capture_frames(timer, frames, arm.card, windows))
                    del frames
                    windows.clear()
            return True

        def continuous_segment(arm, name, slot, count, full_end):
            windows = []
            for index in range(count):
                last = index + 1 == count
                if not windows:
                    arm.ack(b'F', deadline)
                    batch_start = time.monotonic_ns()
                    expected_d2h = Counter() if mspti else None
                else:
                    _sleep_gap(ascend_timing.BALANCED_GAP_NS)
                windows.append(window(arm, b'B'))
                _sleep_gap(ascend_timing.BALANCED_GAP_NS)
                windows.append(window(arm, b'K'))
                _sleep_gap(ascend_timing.BALANCED_GAP_NS)

                # Only scalar probes may run in a live session. A failed probe
                # ends this batch early, so its input audit also follows D.
                passed = True
                if not (last and full_end):
                    passed = check_output(arm, name, slot, probe=True, d2h_counts=expected_d2h)['passed']
                if not last and passed:
                    if mutable:
                        arm.ack(b'W', deadline)
                    if (len(windows) < 2 * calls_per_export
                            and time.monotonic_ns() - batch_start < ascend_timing.BALANCED_BATCH_SPAN_NS):
                        continue

                # Even a count mismatch must not discard a pending full check.
                drain_error = None
                try:
                    frames = _receive_capture_frames(arm, timer, 1, deadline, continuous=True)
                except ascend_timing.RecoverableContinuousCaptureError as exc:
                    if exc.detail is not None:
                        exc.detail['window_count'] = len(windows)
                    drain_error = exc
                if last and full_end:
                    passed = check_output(arm, name, slot, probe=False)['passed']
                if last or not passed or drain_error:
                    audit(arm, slot)
                if not passed:
                    return False
                if drain_error:
                    raise drain_error
                try:
                    times[name].extend(_score_capture_frames(timer, frames, arm.card, windows, continuous=True,
                                                             expected_d2h=expected_d2h, mutable=mutable))
                except ascend_timing.RecoverableContinuousCaptureError:
                    if not last:
                        # A retry retires this worker before its usual segment-end audit.
                        audit(arm, slot)
                    raise
                del frames
                windows.clear()
            return True

        def _measure_balanced(continuous_mode):
            nonlocal full_export_failed, inspection
            restarted = continuous and not continuous_mode
            segment = continuous_segment if continuous_mode else independent_segment
            seen = Counter()
            for block, symbol in enumerate(block_order):
                name = 'native' if symbol == 'A' else 'candidate'
                switch = switches[block // 2]
                first_candidate = name == 'candidate' and not seen[name]
                verify_native = name == 'native' and not trusted_native
                with pool.arm(name, deadline) as arm:
                    select(arm, b'L')
                    arm.ack(b'Z', deadline)
                    if has_partial_writable:
                        for _ in range(warmups):
                            arm.call(deadline)
                            audit(arm, first)
                    elif warmups:
                        arm.ack(b'V' + struct.pack('!I', warmups), deadline)

                    for index, (slot, count) in enumerate(((first, switch), (second, samples - switch))):
                        if index:
                            select(arm, b'S')
                        full_end = verify_native or (first_candidate and (index == 1 or restarted))
                        if not segment(arm, name, slot, count, full_end):
                            full_export_failed = True
                            return accuracy_failure(checks[-1], arm.proc.isolation_mode)
                    check_trace(arm, name)
                    if name == 'candidate':
                        inspection = inspect_candidate(arm)
                        if not inspection[0]['runtime_verified']:
                            full_export_failed = True
                            return
                seen[name] += 1

        try:
            return _measure_balanced(continuous)
        except ascend_timing.RecoverableContinuousCaptureError as exc:
            if not continuous:
                raise
            failed = next((c for c in checks if not c['passed']), None)
            if full_export_failed or failed is not None:
                return accuracy_failure(failed or {}, getattr(exc, 'isolation_mode', 'not_started'))
            reset_formal(pilot_checks)
            pool.prestart_all(names, deadline)
            return _measure_balanced(False)

    if balanced:
        block_order = inspection = None
        work = getattr(pool, 'work', None)
        with _PacketStage(rt, work) if isinstance(work, Path) and work.is_dir() else nullcontext() as stage:
            failure = _run_balanced(stage)
        if failure is not None:
            return failure
        elf, triton, mode, built_artifact_loaded = inspection
    else:
        pilot_checks = len(checks)
        try:
            rep, elf, triton, mode, built_artifact_loaded = _measure_formal(continuous)
        except ascend_timing.RecoverableContinuousCaptureError as exc:
            if not continuous:
                raise
            # A failed output check takes precedence over a recoverable trace failure.
            failed = next((c for c in checks if not c.get('passed', True)), None)
            if full_export_failed or failed is not None:
                return dict(failed or {}, passed=False, stage='accuracy', speedup=None, runtime_verified=False,
                            detected_language='unknown', isolation_mode=getattr(exc, 'isolation_mode', 'not_started'),
                            timing_method=timer, diagnostic='candidate failed during adaptive sampling', **timing)

            # The throwing arm has been closed by pool.arm. Restart its peer too,
            # retaining the pilot schedule, inputs and original case deadline.
            reset_formal(pilot_checks)
            rep, elf, triton, mode, built_artifact_loaded = _measure_formal(False)

    cand = statistics.median(times['candidate']) if times['candidate'] else None
    if paired:
        baseline = statistics.median(times['native']) if times['native'] else baseline
    passed = elf['runtime_verified'] and all(c['passed'] for c in checks)
    if timing_mode == 'graph_replay' and paired and state_mode == 'multi_slot':
        if passed and effective_steps > 1 and any(accepted_slots.get(name) != effective_steps
                                                  for name in ('native', 'candidate')):
            raise ValueError('missing or mismatched paired multi-slot capture')
        timing['native_effective_graph_replay_steps'] = accepted_slots.get('native', effective_steps)
    row = dict(passed=passed, isolation_mode=mode, candidate_us=cand,
               baseline_us=baseline, speedup=baseline / cand if passed else None, count=1, replicates=1 if dynamic else rep + 1,
               timing_method='isolated_paired_synchronized_calls' if paired else 'isolated_single_arm',
               timing_scope='synchronized_callable_before_export', dispatch_trace=traces, runtime_verified=elf['runtime_verified'],
               detected_language=attestation.detect_runtime_language(elf, triton_kernels=triton, backend=backend),
               match_ratio=min(c['match_ratio'] for c in checks), nonfinite_count=sum(c['nonfinite_count'] for c in checks),
               max_abs_diff=max(c['max_abs_diff'] for c in checks), max_rel_diff=max(c['max_rel_diff'] for c in checks))
    if timer:
        if balanced and passed:
            row['sampling'] = ascend_sampling.balanced_evidence(
                pilots['native'], pilots['candidate'], times['native'], times['candidate'], block_order=block_order)
        elif adaptive and passed:
            row['sampling'] = ascend_sampling.evidence(pilots['native'], pilots['candidate'],
                                                       times['native'], times['candidate'])
        elif passed and any(len(samples) != iters * replicates for samples in times.values()):
            raise ascend_timing.CaptureError('incomplete paired Ascend captures',
                                             category='timing_incomplete_captures')
        row.update(timing_method=timer, timing_scope='sum_device_kernels_per_invocation',
                   baseline_samples_us=times['native'], candidate_samples_us=times['candidate'])
    else:
        row.update(judge_wall_us=cand, judge_dispatch_to_sync_ack_us=cand,
                   worker_candidate_us=statistics.median(local['candidate']) if local['candidate'] else None)
    if expected_so_sha256 is not None:
        row['built_artifact_loaded'] = built_artifact_loaded
    for name, prefix in (('native', 'baseline'), ('candidate', 'candidate')):
        samples = times[name]
        if len(samples) >= 2:
            timing[prefix + '_rmad'] = ascend_sampling.relative_mad(samples)
        if 'max_cv' in case and passed and (paired or name == 'candidate'):
            if len(samples) != replicates * iters or replicates < 2:
                raise ValueError('timing stability requires repeated paired measurements')
            medians = [statistics.median(samples[i:i + iters]) for i in range(0, len(samples), iters)]
            timing[prefix + '_cv'] = statistics.pstdev(medians) / statistics.fmean(medians)
            row[name + '_replicate_us'] = medians
    if timing_mode == 'graph_replay':
        row.update(timing_method='isolated_paired_graph_replay' if paired else 'isolated_single_arm_graph_replay',
                   timing_scope='captured_graph_replay_before_export')
        full_events = (len(device_times['candidate']) == len(times['candidate']) > 0
                       and (not paired or len(device_times['native']) == len(times['native']) > 0))
        device = statistics.median(device_times['candidate']) if full_events else None
        native = statistics.median(device_times['native']) if full_events and paired else None
        worker = row['worker_candidate_us']
        event_speedup = native / device if native and device else None
        if event_speedup is not None and not math.isfinite(event_speedup):
            event_speedup = None
        divergence = None
        if passed and cand and baseline and event_speedup:
            wall_speedup = row['speedup']
            divergence = max(wall_speedup / event_speedup, event_speedup / wall_speedup) - 1.0
        timing.update(device_event_complete=full_events, device_event_us=device, native_device_event_us=native,
                      device_event_speedup=event_speedup, timing_divergence=divergence,
                      judge_ipc_overhead_us=cand - worker if worker is not None else None)
    if delta['alternate_inputs_unchanged']:
        row['alternate_inputs_unchanged'] = True
    if local['candidate']:
        timing['worker_median_us'] = row.setdefault('worker_candidate_us', statistics.median(local['candidate']))
    if local['native']:
        timing['native_worker_median_us'] = row['worker_baseline_us'] = statistics.median(local['native'])
    row.update(timing)
    if 'timing_diagnostics' in case:
        case['timing_diagnostics'].update(timing)
    if elf['errors']:
        summary = '; '.join(elf['errors'])[:1500]
        row['diagnostic'] = summary
        row.setdefault('formal_error_summary', summary)
    return row


def _stage_worker_engine(engine):
    package = engine / 'kanon_bench/eval/base'
    package.mkdir(parents=True)
    for init in (package, package.parent, package.parent.parent):
        (init / '__init__.py').touch()
    for name in ('wire.py', 'builder.py', 'sandbox.py', 'attestation.py', 'ascend_timing.py'):
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    shutil.copytree(Path(__file__).resolve().parents[2] / 'common', engine / 'kanon_bench/common',
                    ignore=shutil.ignore_patterns('__pycache__'))


def _failure_result(exc, env, timing_method, *, public_mode=None):
    mode = getattr(exc, 'isolation_mode', 'not_started')
    reference = getattr(exc, 'arm_name', None) in ('native', 'reference')
    rc = getattr(exc, 'worker_returncode', None)
    unsupported = isinstance(exc, UnsupportedCase)
    worker = isinstance(exc, _WorkerCallError)
    timing = isinstance(exc, ascend_timing.CaptureError) or (worker and exc.capture)
    error_class = None
    evidence = []
    if timing:
        if exc.category in _CAPTURE_CATEGORIES:
            error_class = exc.category
            if not reference and error_class in _TIMING_SUMMARIES:
                evidence.append(_TIMING_SUMMARIES[error_class])
    elif not reference and worker and exc.error_module == 'builtins' and exc.error_class in _BUILTIN_ERRORS:
        error_class = exc.error_class
        evidence.append(error_class)

    # Only the judge's process observation is independent of worker output.
    exit_note = ''
    if rc:
        signame = _signal_name(rc) if rc < 0 else None
        if 128 < rc <= 192 and mode.startswith('bwrap'):
            with suppress(ValueError):
                signame = signal.Signals(rc - 128).name
        if signame:
            exit_note = f'worker terminated by signal {signame} (status {rc})'
        else:
            exit_note = f'worker exited with status {rc}'
        evidence.append(signame or f'nonzero exit (code {rc})')
    formal = 'reference execution failed' if reference else ' / '.join(evidence)
    result = dict(passed=False, status='unsupported' if unsupported else 'failed', speedup=None,
                  stage='worker' if hasattr(exc, 'isolation_mode') else 'setup',
                  formal_error_summary=formal,
                  isolation_mode=mode, detected_language='unknown', runtime_verified=False)
    if public_mode or not worker:
        error = str(exc) or type(exc).__name__
        result['error'] = sandbox._scrub(error, env)[:1500]
        if public_mode:
            logs = getattr(exc, 'worker_stderr', '') + '\n' + getattr(exc, 'worker_stdout', '')
            result['diagnostic'] = _extract_diagnostic_summary(error, exit_note, logs, env=env)
    if timing:
        result.update(stage='timing', timing_method=timing_method)
    if error_class:
        result['error_class'] = error_class
    return result


def run_isolated_cases(cases: Sequence[Mapping], *, runtime=None, candidate_dir: Path, entrypoint: str, reference,
                       device='cpu', oracle=None, timeout=300., build_artifact=None, reference_dir=None,
                       reference_entrypoint=None, forbid_native_target=None, forbid_compute_delegation=False,
                       warmup=None, iters=None, replicates=None,
                       timing_mode='eager', graph_replay_steps=16, state_replay_mode=None, timing_method=None,
                       overall_deadline=None, public_mode=None):
    """Run each case with its alternate inputs. Case schedule settings override call defaults.

    A case may supply a timing_diagnostics dict to retain timing details across report projections.
    """
    if reference is None and not reference_entrypoint:
        raise ValueError('isolated reference requires reference_entrypoint')
    if device == 'auto':
        device = sandbox._auto_device(os.environ)
    kind, _ = sandbox.parse_device(device)
    if timing_method is not None and (timing_method not in ascend_timing.METHODS or kind != 'npu'):
        raise ValueError('invalid NPU kernel timer')
    validate_timing(state_replay_mode=state_replay_mode)
    defaults = dict(timing_mode=timing_mode, graph_replay_steps=graph_replay_steps, state_replay_mode=state_replay_mode)
    if timing_method in ascend_sampling.DYNAMIC_METHODS:
        if any(value is not None for value in (warmup, iters, replicates)):
            raise ValueError('explicit iteration counts require a fixed Ascend timer')
    else:
        defaults.update(warmup=3 if warmup is None else warmup,
                        iters=(ascend_sampling.FIXED_ITERS if timing_method else 10) if iters is None else iters,
                        replicates=(ascend_sampling.FIXED_REPLICATES if timing_method else 2) if replicates is None else replicates)
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='kanon-wire-') as tmp:
        work = Path(tmp)
        root, ref, engine = work / 'candidate', work / 'reference', work / 'engine'
        attestation.stage_source_tree(candidate_dir, root)
        reserved = ('mspti', 'torch_npu.profiler', 'torch.profiler', 'kanon_bench.eval.base.ascend_timing') if timing_method else ()
        reasons = attestation.static_guard_tree(root, allow_cmake=build_artifact is not None,
                                                forbid_native_target=forbid_native_target,
                                                forbid_compute_delegation=forbid_compute_delegation,
                                                denied_imports=reserved, denied_calls=reserved)
        if reasons:
            return [dict(case_name=c.get('case_name'), passed=False, stage='static', diagnostic='; '.join(reasons),
                         isolation_mode='not_started', detected_language='unknown', runtime_verified=False) for c in cases]
        rt = runtime if runtime is not None else load_torch_runtime(device)
        expected_so_sha256 = None
        allowed_custom_namespace = 'kanon_op'
        if build_artifact is not None:
            build_artifact = Path(build_artifact)
            allowed_custom_namespace = build_artifact.name.partition('.')[0]
            expected_so_sha256 = sha256_file(build_artifact)
            elf_device_evidence(build_artifact)
            with build_artifact.open('rb') as src, (root / build_artifact.name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
            (root / build_artifact.name).chmod(0o555)
        if reference_entrypoint and not reference_entrypoint.startswith('native:'):
            if reference_dir is None or Path(reference_dir).is_symlink():
                raise ValueError('reference_dir required for reference entrypoint')
            source = Path(reference_dir)
            if source.is_file():
                ref.mkdir()
                shutil.copyfile(source, ref / source.name)
            else:
                attestation.stage_source_tree(source, ref)
        else:
            ref.mkdir()
        _stage_worker_engine(engine)
        for directory in (root, ref, engine):
            for path in (directory, *directory.rglob('*')):
                path.chmod(0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644)
        work.chmod(0o711)
        child = rt.device('cpu' if kind == 'cpu' else kind + ':0')
        pool = _PairedWorkerPool(work, {'candidate': (root, entrypoint), 'native': (ref, reference_entrypoint)},
                                 device, child, timeout, len(cases) if hasattr(cases, '__len__') else 3, timer=timing_method)
        rows = []
        with closing(pool):
            for case in cases:
                try:
                    result = _eval_case(rt, {**defaults, **case}, pool, reference, oracle, timeout, forbid_native_target,
                                        expected_so_sha256=expected_so_sha256, isolated_reference=reference is None,
                                        allowed_custom_namespace=allowed_custom_namespace,
                                        overall_deadline=overall_deadline,
                                        forbid_compute_delegation=forbid_compute_delegation)
                except Exception as exc:
                    result = _failure_result(exc, pool.env, timing_method, public_mode=public_mode)
                if not result['passed']:
                    pool.discard('candidate')
                rows.append({'case_name': case.get('case_name'), **result})
        return rows


def run_isolated_case(case=None, **options):
    """Forward timing and iteration defaults just as in the batch API; case settings take precedence."""
    fields = ('case_name', 'args', 'kwargs', 'alternate', 'materialize', 'baseline_us', 'in_place',
              'destination', 'mutated_paths', 'cpu_input_paths', 'tolerance', 'check_stride', 'out_tensors', 'output_layout',
              'allow_unchanged_alternate', 'bit_exact')
    values = {k: options.pop(k) for k in fields if k in options}
    return run_isolated_cases([{**(case or {}), **values}], **options)[0]


if __name__ == '__main__':
    worker_main()
