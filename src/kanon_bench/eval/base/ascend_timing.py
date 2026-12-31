"""Capture synchronized Ascend calls and score each call's device records in the judge."""
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import ctypes
from ctypes import (CFUNCTYPE, POINTER, byref, c_char_p, c_int, c_size_t, c_uint8, c_uint32,
                    c_uint64, c_void_p)
from decimal import Decimal, DecimalException
import io
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from threading import Lock
import time

from kanon_bench.common.ascend_sampling import ADAPTIVE_METHODS, BALANCED_METHODS, DYNAMIC_METHODS, fixed_count, sample_summary
from kanon_bench.common.schemas import (ASCEND_ADAPTIVE_MSPTI as ADAPTIVE_MSPTI, ASCEND_ADAPTIVE_PROFILER as ADAPTIVE_PROFILER,
                            ASCEND_BALANCED_MSPTI as BALANCED_MSPTI, ASCEND_BALANCED_PROFILER as BALANCED_PROFILER,
                            ASCEND_KERNEL_METRICS, ASCEND_MSPTI as MSPTI, ASCEND_PROFILER as PROFILER, is_public_case)

MSPTI_METHODS = (MSPTI, ADAPTIVE_MSPTI, BALANCED_MSPTI)
PROFILER_METHODS = (PROFILER, ADAPTIVE_PROFILER, BALANCED_PROFILER)
_INTRINSIC_DMA_OPS = frozenset(('aten._grouped_mm.default', 'aten.index.Tensor',
                                'aten.masked_fill.Scalar', 'aten.to.device'))
KMS2_MAGIC = b'KMS2'
KMS2_HEADER = struct.Struct('!4sIQQQ')
ACTIVITY = struct.Struct('!IQQ')
DMA_RECORD = struct.Struct('!IBBQ')
_MAX_FRAME_BYTES = 64 << 20

# Keep the post-call guard longer than the full range of clock shifts.
BALANCED_MAX_CLOCK_OFFSET_NS = 400_000
BALANCED_POST_CALL_EMPTY_NS = 900_000
BALANCED_GAP_NS = 1_000_000
BALANCED_BATCH_SPAN_NS = 250_000_000

METHODS = tuple(ASCEND_KERNEL_METRICS)
OBJECTIVE = ('Compare the median of complete per-call NPU kernel duration sums, including repeated '
             'launches, casts and copies. Host dispatch and judge communication are excluded.')


def default_balanced_method(device, operator, *, mutable=False):
    """Select the collector once, when building a new task."""
    if (not str(device).startswith('npu:') or mutable or operator in _INTRINSIC_DMA_OPS
            or not supports_balanced_mspti()):
        return BALANCED_PROFILER
    return BALANCED_MSPTI


def task_settings(method, device):
    """Freeze the collector in the task and manifest. No runtime fallback between clocks."""
    if method not in METHODS:
        raise ValueError('unknown Ascend kernel timing method')
    if not str(device).startswith('npu:'):
        return {}
    return {'timing_method': method}


def metric(spec, default):
    # Promotion and cross-stage replay use the metric to reject incomparable scores.
    if 'timing_method' not in spec:
        return default
    return ASCEND_KERNEL_METRICS[spec['timing_method']]


def samples(row, case=None, *, schedule=None):
    method = row.get('timing_method')
    if row.get('passed') is not True or method not in METHODS:
        return {}
    if not is_public_case(row.get('case_name'), row) or not is_public_case(row.get('case_name'), case):
        if case is not None:
            sample_summary(row, method, row.get('baseline_us'), row.get('candidate_us'), row.get('speedup'),
                           None if method in DYNAMIC_METHODS else fixed_count(schedule or {}))
        return {}
    result = {key: row[key] for key in ('baseline_samples_us', 'candidate_samples_us')}
    if row['timing_method'] in DYNAMIC_METHODS:
        result['sampling'] = row['sampling']
    return result


_DMA_TYPES = frozenset({
    'MEMCPY_ASYNC', 'MEMCPY', 'MEMCPYASYNC', 'MEMCOPYASYNC', 'SDMA',
    'SDMA_SQE', 'PCIE_DMA_SQE', 'UBDMA', 'ASYNCDMA',
})
_BALANCED_DMA_TYPES = _DMA_TYPES | frozenset({'MEMSET', 'MEMSET_ASYNC', 'MEMSETASYNC'})
_SUMMARY_HEADER = ('Device_id', 'Op Name', 'OP Type', 'Task Start Time(us)', 'Task Duration(us)')


def _export_parts(output, stem):
    """Return [] for an absent export and None for an ambiguous or incomplete one."""
    paths = [p for p in output.glob(f'{stem}*.csv')
             if stem == 'task_time' or re.match(r'op_summary_(?:slice_|\d)', p.name)]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        return None
    if not paths:
        return []
    if len(paths) == 1 and re.fullmatch(rf'{stem}_\d.*\.csv', paths[0].name):
        return paths

    # Combining an aggregate with its slices could count launches twice.
    slices = {}
    suffixes = set()
    for path in paths:
        match = re.fullmatch(rf'{stem}_slice_(\d+)(?:_(\d+))?\.csv', path.name)
        if not match:
            return None
        index = int(match.group(1))
        if index in slices:
            return None
        slices[index] = path
        suffixes.add(match.group(2))
    indices = sorted(slices)
    if len(suffixes) != 1 or (indices != list(range(len(paths)))
                             and indices != list(range(1, len(paths) + 1))):
        return None
    paths = [slices[index] for index in indices]
    if len(paths) > 1:
        header = None
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as source:
                fields = next(csv.reader(source, strict=True), None)
            if not fields or (header is not None and fields != header):
                label = stem.replace('_', ' ')
                raise CaptureError(f'inconsistent Ascend {label} headers', category='timing_invalid_evidence')
            header = fields
    return paths


def _dma_rows(paths, *, dma_types=_DMA_TYPES, validate_bounds=False):
    required = {'Device_id', 'kernel_name', 'kernel_type', 'stream_id', 'task_id',
                'task_time(us)', 'task_start(us)', 'task_stop(us)'}
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or '' in fields or not required.issubset(fields):
                raise ValueError('invalid Ascend task time header')
            for row in reader:
                if None in row or None in row.values() or not row['kernel_type'].strip():
                    raise ValueError('incomplete Ascend task time')
                device, stream, task = (int(row[key]) for key in ('Device_id', 'stream_id', 'task_id'))
                start = Decimal(row['task_start(us)']) * 1000
                stop = Decimal(row['task_stop(us)']) * 1000
                duration = Decimal(row['task_time(us)']) * 1000
                if (not all(map(math.isfinite, (start, stop, duration)))
                        or start < 0 or stop < start or duration < 0):
                    raise ValueError('invalid Ascend task timestamp')
                if (validate_bounds
                        and abs((stop - start) - duration) > max(Decimal('1000'), duration * Decimal('0.001'))):
                    raise ValueError('inconsistent Ascend task duration')
                kind = row['kernel_type'].strip()
                if kind.upper() in dma_types:
                    name = row['kernel_name'].strip()
                    key = device, stream, task, round(start), float(duration)
                    yield key, (device, kind if name in ('', 'N/A') else name, kind,
                                row['task_start(us)'].strip(), row['task_time(us)'].strip())


def _merge_summary(output, *, require_task_time=False, dma_types=_DMA_TYPES):
    paths = _export_parts(output, 'op_summary')
    if paths is None:
        if require_task_time:
            raise CaptureError('ambiguous Ascend op summary export', category='timing_invalid_evidence')
        return None
    tasks = _export_parts(output, 'task_time')
    if require_task_time and not tasks:
        raise CaptureError('missing Ascend task time export', category='timing_invalid_evidence')
    if tasks is None:
        return None

    dma = list(_dma_rows(tasks, dma_types=dma_types, validate_bounds=require_task_time))
    ops = []
    if dma and paths:
        # Task IDs can wrap. Each summary row covers at most one matching launch.
        pending = {}
        for index, (key, _) in enumerate(dma):
            pending.setdefault(key, []).append(index)
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as source:
                reader = csv.DictReader(source, strict=True)
                columns = _profiler_columns(reader.fieldnames or [])
                name_col, type_col, start_col, duration_col = columns
                for row in reader:
                    stream = (row.get('Stream ID') or '').strip()
                    task = (row.get('Task ID') or '').strip()
                    identified = stream.isdecimal() and task.isdecimal()
                    if require_task_time and not identified:
                        raise CaptureError('ambiguous Ascend DMA deduplication', category='timing_invalid_evidence')
                    device, start, duration = _profiler_record(row, columns)
                    if identified:
                        matches = pending.get((device, int(stream), int(task), start, duration))
                        if matches:
                            dma[matches.pop()] = None
                    name = row.get(name_col) or row.get(type_col)
                    kind = (row.get(type_col) or '').strip() or name
                    ops.append((device, name, kind, row[start_col], row[duration_col]))
        dma = [entry for entry in dma if entry is not None]

    if not dma and len(paths) < 2:
        return paths[0] if paths else None
    merged = output / 'merged_op_summary.csv'
    with merged.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        if dma:
            writer.writerow(_SUMMARY_HEADER)
            writer.writerows(ops)
            writer.writerows(record for _, record in dma)
        else:
            # Preserve all original columns when only joining summary slices.
            header = None
            for path in paths:
                with path.open(encoding='utf-8-sig', newline='') as source:
                    rows = csv.reader(source, strict=True)
                    fields = next(rows, None)
                    if not fields or (header is not None and fields != header):
                        raise CaptureError('inconsistent Ascend op summary headers', category='timing_invalid_evidence')
                    if header is None:
                        header = fields
                        writer.writerow(header)
                    writer.writerows(rows)
    return merged


MSPTI_SUCCESS = 0
MSPTI_ERROR_MAX_LIMIT_REACHED = 3
MSPTI_ACTIVITY_KIND_KERNEL = 2
MSPTI_ACTIVITY_KIND_MEMSET = 6
MSPTI_ACTIVITY_KIND_MEMCPY = 7
MSPTI_MEMCPY_KIND_UNKNOWN = 0
MSPTI_MEMCPY_KIND_HTOH = 1
MSPTI_MEMCPY_KIND_HTOD = 2
MSPTI_MEMCPY_KIND_DTOH = 3
MSPTI_MEMCPY_KIND_DTOD = 4
MSPTI_MEMCPY_KIND_DEFAULT = 5
MSPTI_ACTIVITY_ATTR_CHANNEL_BUFFER_SIZE = 0


class _MsptiActivityHeader(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('kind', c_int)]


class _MsptiActivityKernel(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('kind', c_int), ('start', c_uint64), ('end', c_uint64), ('device_id', c_uint32),
                ('stream_id', c_uint32), ('correlation_id', c_uint64), ('type', c_char_p), ('name', c_char_p)]


class _MsptiActivityMemset(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('kind', c_int), ('value', c_uint32), ('bytes', c_uint64), ('start', c_uint64),
                ('end', c_uint64), ('device_id', c_uint32), ('stream_id', c_uint32),
                ('correlation_id', c_uint64), ('is_async', c_uint8)]


class _MsptiActivityMemcpy(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('kind', c_int), ('copy_kind', c_int), ('bytes', c_uint64), ('start', c_uint64),
                ('end', c_uint64), ('device_id', c_uint32), ('stream_id', c_uint32),
                ('correlation_id', c_uint64), ('is_async', c_uint8)]


_ACTIVITY_TYPES = {MSPTI_ACTIVITY_KIND_KERNEL: _MsptiActivityKernel,
                   MSPTI_ACTIVITY_KIND_MEMSET: _MsptiActivityMemset,
                   MSPTI_ACTIVITY_KIND_MEMCPY: _MsptiActivityMemcpy}
_Buffer = POINTER(c_uint8)
_RequestCallback = CFUNCTYPE(None, POINTER(_Buffer), POINTER(c_size_t), POINTER(c_size_t))
_CompleteCallback = CFUNCTYPE(None, _Buffer, c_size_t, c_size_t)
_SubscriberCallback = CFUNCTYPE(None, c_void_p, c_int, c_uint32, c_void_p)


def _find_libmspti():
    writable = [Path.cwd().resolve()]
    writable.extend(Path(value).resolve() for key in ('HOME', 'TMPDIR') if (value := os.environ.get(key)))
    directories = [Path(root) / suffix
                   for key in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME') if (root := os.environ.get(key))
                   for suffix in ('tools/mspti/lib64', 'lib64', 'aarch64-linux/lib64', 'x86_64-linux/lib64')]
    directories.extend(Path(entry) for entry in os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep) if entry)
    for directory in directories:
        if not directory.is_absolute():
            continue
        try:
            path = (directory / 'libmspti.so').resolve(strict=True)
            if path.is_file() and not any(path.is_relative_to(root) for root in writable):
                return str(path)
        except (OSError, RuntimeError):
            continue
    raise CaptureError('trusted libmspti.so not found', category='timing_collector_unavailable')


def _bind_mspti(lib):
    if getattr(lib, 'msptiActivityGetNumDroppedRecords', None) is None:
        raise CaptureError('balanced MSPTI requires msptiActivityGetNumDroppedRecords (CANN >= 9.2)',
                           category='timing_collector_unavailable')
    signatures = {
        'msptiSubscribe': [POINTER(c_void_p), _SubscriberCallback, c_void_p],
        'msptiUnsubscribe': [c_void_p],
        'msptiActivityRegisterCallbacks': [_RequestCallback, _CompleteCallback],
        'msptiActivityEnable': [c_int],
        'msptiActivityDisable': [c_int],
        'msptiActivityFlushAll': [c_uint32],
        'msptiActivityGetNextRecord': [_Buffer, c_size_t, POINTER(POINTER(_MsptiActivityHeader))],
        # CANN 9.2.1 mspti_activity.h uses the three-argument dropped-record ABI.
        'msptiActivityGetNumDroppedRecords': [c_void_p, c_uint32, POINTER(c_size_t)],
    }
    if hasattr(lib, 'msptiActivitySetAttribute'):
        signatures['msptiActivitySetAttribute'] = [c_int, POINTER(c_size_t), c_void_p]
    for name, arguments in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = arguments, c_int


def supports_balanced_mspti():
    """Check the native ABI without initializing a device or subscribing."""
    try:
        _bind_mspti(ctypes.CDLL(_find_libmspti()))
    except (CaptureError, OSError, AttributeError):
        return False
    return True


class _NativeMsptiCollector:
    """Own the callbacks and buffers across repeated, fully drained native sessions."""

    def __init__(self):
        try:
            self.lib = ctypes.CDLL(_find_libmspti())
            _bind_mspti(self.lib)
        except (OSError, AttributeError) as exc:
            raise CaptureError('cannot load native MSPTI', category='timing_collector_unavailable') from exc
        self._active = self._poisoned = False
        self._subscriber = c_void_p()
        self._buffers: dict[int, tuple[ctypes.Array, int]] = {}
        self._lock = Lock()
        self._callback_error = None
        # Pack as records arrive to bound memory even on very large traces.
        self._kernels, self._dmas = bytearray(), bytearray()
        self._req_cb = _RequestCallback(self._on_request)
        self._comp_cb = _CompleteCallback(self._on_complete)
        self._sub_cb = _SubscriberCallback(lambda *_: None)

    def _on_request(self, buffer, size, max_records):
        try:
            buffer[0], size[0], max_records[0] = None, 0, 0
            with self._lock:
                if len(self._buffers) >= 32:
                    raise ValueError('MSPTI outstanding buffer limit exceeded')
                capacity = 2 << 20
                data = (c_uint8 * capacity)()
                addr = ctypes.addressof(data)
                self._buffers[addr] = data, capacity
                buffer[0], size[0] = ctypes.cast(addr, _Buffer), capacity
        except Exception as exc:
            self._callback_error = str(exc)

    def _on_complete(self, buffer, size, valid_size):
        addr = None
        try:
            addr = ctypes.cast(buffer, c_void_p).value
            owned = self._buffers.get(addr)
            if owned is None or not 0 <= valid_size <= size <= owned[1]:
                raise ValueError('invalid MSPTI activity buffer')
            if not valid_size:
                return
            record = POINTER(_MsptiActivityHeader)()
            cursor, end = addr, addr + valid_size
            while True:
                rc = self.lib.msptiActivityGetNextRecord(buffer, valid_size, byref(record))
                if rc == MSPTI_ERROR_MAX_LIMIT_REACHED:
                    break
                position = ctypes.cast(record, c_void_p).value
                if (rc != MSPTI_SUCCESS or not position
                        or not cursor <= position <= end - ctypes.sizeof(_MsptiActivityHeader)):
                    raise ValueError('invalid MSPTI activity record')
                kind = record.contents.kind
                layout = _ACTIVITY_TYPES.get(kind)
                if layout is None or position + ctypes.sizeof(layout) > end:
                    raise ValueError('invalid MSPTI activity layout')
                cursor = position + ctypes.sizeof(layout)
                activity = layout.from_address(position)
                if kind == MSPTI_ACTIVITY_KIND_KERNEL:
                    target = self._kernels
                    data = ACTIVITY.pack(activity.device_id, activity.start, activity.end)
                else:
                    target = self._dmas
                    subkind = activity.copy_kind if kind == MSPTI_ACTIVITY_KIND_MEMCPY else 0
                    data = DMA_RECORD.pack(activity.device_id, kind, subkind, activity.bytes)
                with self._lock:
                    if KMS2_HEADER.size + len(self._kernels) + len(self._dmas) + len(data) > _MAX_FRAME_BYTES:
                        raise ValueError('MSPTI trace exceeded frame limit')
                    target.extend(data)
        except Exception as exc:
            self._callback_error = str(exc)
        finally:
            self._buffers.pop(addr, None)

    def start(self):
        if self._active or self._poisoned:
            raise CaptureError('MSPTI collector unavailable', category='timing_collector_unavailable')
        self._kernels.clear()
        self._dmas.clear()
        self._callback_error = None
        lib = self.lib
        subscribed = False
        enabled = []
        try:
            if lib.msptiSubscribe(byref(self._subscriber), self._sub_cb, None) != MSPTI_SUCCESS:
                raise RuntimeError('MSPTI subscription failed')
            subscribed = True
            if lib.msptiActivityRegisterCallbacks(self._req_cb, self._comp_cb) != MSPTI_SUCCESS:
                raise RuntimeError('MSPTI callback registration failed')
            if hasattr(lib, 'msptiActivitySetAttribute'):
                capacity = c_uint32(10 << 20)
                size = c_size_t(ctypes.sizeof(capacity))
                lib.msptiActivitySetAttribute(MSPTI_ACTIVITY_ATTR_CHANNEL_BUFFER_SIZE, byref(size), byref(capacity))
            for kind in _ACTIVITY_TYPES:
                if lib.msptiActivityEnable(kind) != MSPTI_SUCCESS:
                    raise RuntimeError('MSPTI activity enable failed')
                enabled.append(kind)
            self._active = True
        except Exception as exc:
            self._poisoned = True
            cleanup = [lib.msptiActivityDisable(kind) for kind in enabled]
            if subscribed:
                cleanup.append(lib.msptiUnsubscribe(self._subscriber))
            detail = {'cleanup_failed': True} if any(rc != MSPTI_SUCCESS for rc in cleanup) else None
            raise CaptureError('balanced MSPTI requires native runtime DMA hooks (CANN >= 9.2)',
                               category='timing_collector_unavailable', detail=detail) from exc

    def stop(self) -> bytes:
        self._poisoned = True
        if not self._active:
            raise CaptureError('MSPTI collector inactive', category='timing_collector_unavailable')
        self._active = False
        lib = self.lib
        dropped_stream0, dropped_global = c_size_t(), c_size_t()
        try:
            # Disabling before unsubscribe and flush loses pending device records.
            results = [lib.msptiUnsubscribe(self._subscriber)]
            time.sleep(0.05)
            results.append(lib.msptiActivityFlushAll(1))
            results.extend(lib.msptiActivityDisable(kind) for kind in _ACTIVITY_TYPES)
            results.append(lib.msptiActivityGetNumDroppedRecords(None, 0, byref(dropped_stream0)))
            results.append(lib.msptiActivityGetNumDroppedRecords(None, 0xFFFFFFFF, byref(dropped_global)))
        except Exception as exc:
            raise CaptureError('MSPTI capture failed', category='timing_collector_unavailable') from exc
        if any(rc != MSPTI_SUCCESS for rc in results) or self._callback_error is not None or self._buffers:
            raise CaptureError('incomplete MSPTI capture', category='timing_collector_unavailable')
        dropped_total = dropped_global.value + dropped_stream0.value
        if dropped_total:
            raise CaptureError('MSPTI dropped activity records', category='timing_collector_unavailable')
        header = KMS2_HEADER.pack(KMS2_MAGIC, 0, dropped_total, len(self._kernels) // ACTIVITY.size,
                                  len(self._dmas) // DMA_RECORD.size)
        frame = b''.join((header, self._kernels, self._dmas))
        self._poisoned = False
        return frame


class KernelCapture:
    """Acquire device records. The judge separates calls from cache scans and checks."""

    method = PROFILER
    _primed = False
    dvfs_a = dvfs_b = None

    def __init__(self, method, torch, device):
        self.method = method
        self.torch = torch
        self.device = device
        self.cache = None
        self.folder = None
        self.activities = []
        self.active = False
        self._primed = False
        self.frames = []
        if method in PROFILER_METHODS:
            import torch_npu.profiler as p

            self.profiler = p
            self.analyse = self._default_analyse = p.profiler.analyse
            self.msprof = shutil.which('msprof')
            for key in ('ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME'):
                if not self.msprof and (home := os.environ.get(key)):
                    executable = Path(home) / 'bin' / 'msprof'
                    if executable.is_file() and os.access(executable, os.X_OK):
                        self.msprof = str(executable)
        elif method == BALANCED_MSPTI:
            self.collector = _NativeMsptiCollector()
        elif method in (MSPTI, ADAPTIVE_MSPTI):
            from mspti import KernelMonitor, MsptiResult

            self.monitor = KernelMonitor()
            self.success = MsptiResult.MSPTI_SUCCESS
        else:
            raise ValueError('unknown Ascend kernel timing method')

    def _ensure_cache(self, sync):
        if self.cache is None:
            rows = 192 if self.method in BALANCED_METHODS else 96
            self.cache = self.torch.zeros((rows, 1024, 1024), dtype=self.torch.float16, device=self.device)
            sync()

    def boost_dvfs(self, sync, duration_ms=15.0):
        """Run short synchronized bursts so the host cannot queue unbounded work."""
        if self.dvfs_a is None or self.dvfs_b is None:
            self._dvfs_a, self._dvfs_b = (
                self.torch.ones((1024, 1024), dtype=self.torch.float16, device=self.device) for _ in range(2))
            self.dvfs_a, self.dvfs_b = self._dvfs_a, self._dvfs_b
            sync()
        deadline = time.perf_counter_ns() + int(duration_ms * 1_000_000)
        for _ in range(256):
            for _ in range(4):
                self.torch.mm(self._dvfs_a, self._dvfs_b)
            sync()
            if time.perf_counter_ns() >= deadline:
                break

    def prime(self, sync):
        """Discard the first native session, including its startup overhead."""
        if self.method != BALANCED_MSPTI or self._primed:
            return
        self._ensure_cache(sync)
        self._start()
        try:
            self.cache.amax()
            sync()
        finally:
            self._stop()
            frame = self.frames.pop()
        kernels, dmas = decode_kms2(frame)
        if dmas or not kernels or any(duration <= 0 for _, _, duration in kernels):
            raise CaptureError('invalid MSPTI prime capture', category='timing_invalid_evidence')
        self._primed = True

    def open_continuous(self, sync):
        """Start the profiler before the judge opens the first cache window."""
        if self.active:
            raise RuntimeError('continuous capture already active')
        if self.method == BALANCED_MSPTI and not self._primed:
            self.prime(sync)
        self._ensure_cache(sync)
        self._start()

    def prepare(self, sync, *, continuous=False):
        if continuous and not self.active:
            raise RuntimeError('continuous capture is not active')
        self._ensure_cache(sync)
        self.cache.amax()
        sync()

    def _start(self):
        if self.method == BALANCED_MSPTI:
            self.collector.start()
        elif self.method in MSPTI_METHODS:
            if self.monitor.start(self.activities.append) != self.success:
                raise RuntimeError('MSPTI capture did not start')
        else:
            p = self.profiler
            if self.folder is None:
                self.folder = tempfile.TemporaryDirectory(dir=os.environ['TMPDIR'])
            self.profile = p.profile(
                activities=[p.ProfilerActivity.NPU],
                schedule=p.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=p.tensorboard_trace_handler(self.folder.name, analyse_flag=False),
                experimental_config=p._ExperimentalConfig(
                    profiler_level=p.ProfilerLevel.Level1, aic_metrics=p.AiCMetrics.AiCoreNone),
            )
            self.profile.start()
        self.active = True

    def _stop(self):
        if self.method == BALANCED_MSPTI:
            try:
                self.frames.append(self.collector.stop())
            finally:
                self.active = False
            return
        if self.method in MSPTI_METHODS:
            if self.monitor.stop() != self.success:
                raise RuntimeError('MSPTI capture did not finish')
            if self.method == ADAPTIVE_MSPTI:
                self.frames.append(b''.join(ACTIVITY.pack(r.device_id, r.start, r.end) for r in self.activities))
            else:
                self.frames.append([[r.device_id, r.start, r.end] for r in self.activities])
            self.activities.clear()
        else:
            self.profile.step()
            self.profile.stop()
            self.profile = None
        self.active = False

    def collect(self, state, fn, sync):
        if self.active:
            state.run(fn)
            sync()
            return
        if self.method == BALANCED_MSPTI and not self._primed:
            self.prime(sync)
        # Fixed timers, pilots and long calls stop the collector before the
        # synchronization acknowledgement. Their entire trace is one sample.
        self.prepare(sync)
        self._start()
        try:
            state.run(fn)
            sync()
        finally:
            self._stop()

    def _export_summary(self, prof_dir):
        try:
            subprocess.run([self.msprof, '--export=on', f'--output={prof_dir}'], check=True, capture_output=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            raise CaptureError('msprof export command failed', category='timing_export_failed') from exc
        output = prof_dir / 'mindstudio_profiler_output'
        try:
            if self.method == BALANCED_PROFILER:
                path = _merge_summary(output, require_task_time=True, dma_types=_BALANCED_DMA_TYPES)
                if path is None:
                    raise CaptureError('missing Ascend profiler summary', category='timing_invalid_evidence')
                return path
            return _merge_summary(output)
        except CaptureError:
            raise
        except (csv.Error, DecimalException, ValueError, OverflowError) as exc:
            raise CaptureError('invalid Ascend profiler export', category='timing_invalid_evidence') from exc

    @contextmanager
    def export(self):
        """Keep the worker's profiler files alive only while streaming their contents."""
        if self.active:
            self._stop()
        if self.method in MSPTI_METHODS:
            data, self.frames = self.frames, []
            yield data
            return
        with self.folder as folder:
            self.folder = None
            paths = []
            balanced = self.method == BALANCED_PROFILER
            if getattr(self, 'msprof', None) and self.analyse is self._default_analyse:
                prof_dirs = sorted(p for p in Path(folder).glob('*/PROF_*') if p.is_dir())
                try:
                    if len(prof_dirs) == 1:
                        paths = [self._export_summary(prof_dirs[0])]
                    elif prof_dirs:
                        with ThreadPoolExecutor(max_workers=min(3, len(prof_dirs))) as pool:
                            paths = list(pool.map(self._export_summary, prof_dirs))
                except (OSError, subprocess.CalledProcessError) as exc:
                    if balanced:
                        raise CaptureError('Ascend msprof export failed', category='timing_export_failed') from exc
                    paths = []
                except CaptureError as exc:
                    if not balanced and exc.category == 'timing_export_failed':
                        paths = []
                    else:
                        raise
            elif balanced:
                raise CaptureError('msprof executable required for balanced profiler',
                                   category='timing_invalid_evidence')
            if not paths or not all(paths):
                if balanced:
                    raise CaptureError('missing Ascend profiler summary', category='timing_invalid_evidence')
                self.analyse(folder, max_process_number=3)
                paths = sorted(Path(folder).glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv'))
            yield paths


class CaptureError(ValueError):
    """The judge lacks valid time evidence. No performance conclusion is possible."""

    def __init__(self, message, *, category=None, detail=None):
        super().__init__(message)
        self.category = category
        self.detail = dict(detail) if detail else None


class RecoverableContinuousCaptureError(CaptureError):
    """Continuous capture failed in a way that permits independent capture."""


class AmbiguousClockAlignment(RecoverableContinuousCaptureError):
    pass


def _evidence_category(exc):
    return ('timing_mismatched_device' if 'mismatched Ascend device' in str(exc)
            else 'timing_invalid_evidence')


def decode_kms2(data: bytes | bytearray):
    if not isinstance(data, (bytes, bytearray)) or not KMS2_HEADER.size <= len(data) <= _MAX_FRAME_BYTES:
        raise CaptureError('invalid MSPTI frame', category='timing_invalid_evidence')
    magic, flags, dropped, kernel_count, dma_count = KMS2_HEADER.unpack_from(data)
    split = KMS2_HEADER.size + kernel_count * ACTIVITY.size
    if magic != KMS2_MAGIC or flags or len(data) != split + dma_count * DMA_RECORD.size:
        raise CaptureError('invalid MSPTI frame', category='timing_invalid_evidence')
    if dropped:
        raise CaptureError('MSPTI dropped activity records', category='timing_collector_unavailable')
    view = memoryview(data)
    kernels = []
    for device, start, end in ACTIVITY.iter_unpack(view[KMS2_HEADER.size:split]):
        if end < start:
            raise CaptureError('invalid MSPTI kernel timestamp', category='timing_invalid_evidence')
        kernels.append((device, start, end - start))
    return kernels, list(DMA_RECORD.iter_unpack(view[split:]))


def audit_balanced_mspti_dma(dmas, card, expected_d2h_widths=None):
    """Only the judge's exact set of scalar probes can explain native DMA."""
    expected = {int(w): int(c) for w, c in (expected_d2h_widths or {}).items() if c > 0}
    observed = Counter()
    for device, kind, subkind, nbytes in dmas:
        if device not in (0, card):
            raise CaptureError('mismatched Ascend device', category='timing_mismatched_device')
        if kind != MSPTI_ACTIVITY_KIND_MEMCPY or subkind != MSPTI_MEMCPY_KIND_DTOH:
            raise CaptureError('unexpected Ascend DMA activity', category='timing_candidate_dma')
        if nbytes not in expected or nbytes > 16:
            raise CaptureError('unexpected Ascend D2H transfer', category='timing_candidate_dma')
        observed[nbytes] += 1
    if observed != expected:
        raise CaptureError('Ascend D2H probe transfer count mismatch', category='timing_candidate_dma')


def capture_times(method, captures, card, windows, *, max_clock_offset_ns: int = 0,
                  expected_d2h_widths=None, post_call_empty_ns: int = 0, allow_inter_pair_work: bool = True):
    if not windows or not isinstance(captures, list) or len(captures) != len(windows):
        raise CaptureError('incomplete paired Ascend captures', category='timing_incomplete_captures')
    try:
        return [invocation_us(method, data, card=card, start_ns=lo, end_ns=hi,
                              max_clock_offset_ns=max_clock_offset_ns, expected_d2h_widths=expected_d2h_widths,
                              post_call_empty_ns=post_call_empty_ns, allow_inter_pair_work=allow_inter_pair_work)
                for data, (lo, hi) in zip(captures, windows, strict=True)]
    except CaptureError:
        raise
    except (csv.Error, struct.error, ValueError, OverflowError) as exc:
        # A parser error can include raw worker-controlled fields.
        raise CaptureError('invalid Ascend device timing evidence', category=_evidence_category(exc)) from exc


def _profiler_columns(fields):
    if 'Task Start Time(us)' in fields:
        start_col, duration_col = 'Task Start Time(us)', 'Task Duration(us)'
        name_col, type_col = 'Op Name', 'OP Type'
    else:
        start_col, duration_col = 'Start Time(us)', 'Duration(us)'
        name_col, type_col = 'Name', 'Type'
    clocks = {'Start Time(us)', 'Duration(us)', 'Task Start Time(us)', 'Task Duration(us)'}
    if (len(fields) != len(set(fields)) or '' in fields or 'Device_id' not in fields
            or clocks.intersection(fields) != {start_col, duration_col}
            or not {name_col, type_col}.intersection(fields)):
        raise ValueError('invalid Ascend kernel trace header')
    return name_col, type_col, start_col, duration_col


def _profiler_record(row, columns):
    name_col, type_col, start_col, duration_col = columns
    if None in row or None in row.values() or not (row.get(name_col) or row.get(type_col) or '').strip():
        raise ValueError('incomplete Ascend kernel trace')
    try:
        # Epoch nanoseconds exceed the integer precision of a double.
        start = Decimal(row[start_col]) * 1000
        duration = Decimal(row[duration_col]) * 1000
    except DecimalException as exc:
        raise ValueError('invalid Ascend kernel timestamp') from exc
    if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
        raise ValueError('invalid Ascend kernel timestamp')
    return int(row['Device_id']), round(start), float(duration)


def _records(method, data):
    if method in (PROFILER, ADAPTIVE_PROFILER) and isinstance(data, str):
        reader = csv.DictReader(io.StringIO(data), strict=True)
        columns = _profiler_columns(reader.fieldnames or [])
        for row in reader:
            yield _profiler_record(row, columns)
    elif method == MSPTI and isinstance(data, list):
        for item in data:
            if not isinstance(item, list) or len(item) != 3 or any(type(n) is not int for n in item):
                raise ValueError('invalid MSPTI kernel activity')
            device, start, end = item
            yield device, start, end - start
    elif method == ADAPTIVE_MSPTI and isinstance(data, (bytes, bytearray)):
        for device, start, end in ACTIVITY.iter_unpack(data):
            yield device, start, end - start
    else:
        raise ValueError('unexpected Ascend kernel evidence')


def _clock_offset(records, windows, limit):
    # A positive kernel changes membership or crosses a boundary only when
    # that boundary meets its start or end. Never add a float to an epoch.
    starts = sorted(start for start, duration in records if duration)
    ends = sorted(start + math.ceil(duration) for start, duration in records if duration)
    points = {-limit, 0, limit}
    for window in windows:
        for edge in window:
            for stamps in (starts, ends):
                first = bisect_left(stamps, edge - limit)
                last = bisect_right(stamps, edge + limit)
                points.update(stamp - edge for stamp in stamps[first:last])
    ordered = sorted(points)
    # Membership is constant between consecutive boundary crossings.
    points.update(left + 1 for left, right in zip(ordered, ordered[1:]) if right - left > 1)

    # Compare counts instead of rescanning a large trace for each shift.
    # A boundary is clear iff all kernels started on its left have ended.
    chosen = chosen_membership = None
    for delta in sorted(points, key=abs):
        ranges = []
        for lo, hi in windows:
            before = bisect_left(starts, lo + delta)
            through = bisect_right(starts, hi + delta)
            if (before == through or before != bisect_right(ends, lo + delta)
                    or through != bisect_right(ends, hi + delta)):
                break
            # Only the judge sleeps between a cache scan and its call.
            # After a call, probes and input restoration can launch kernels.
            if len(ranges) % 2 and ranges[-1][1] != before:
                break
            ranges.append((before, through))
        else:
            # Equal durations can belong to different launches.
            membership = tuple(ranges)
            if chosen is None:
                chosen, chosen_membership = delta, membership
            elif membership != chosen_membership:
                raise AmbiguousClockAlignment(
                    'ambiguous Ascend profiler clock alignment', category='timing_alignment_ambiguous',
                    detail={'record_count': len(records), 'zero_duration_count': len(records) - len(starts),
                            'window_count': len(windows)})
    return chosen


def _balanced_clock_offset(records, windows, limit, post_empty_ns, *, allow_inter_pair_work):
    """Find a single launch assignment across every feasible clock shift."""
    starts = sorted(s for s, d in records if d > 0)
    ends = sorted(s + math.ceil(d) for s, d in records if d > 0)
    zero_starts = sorted(s for s, d in records if d == 0)
    detail = {'record_count': len(records), 'zero_duration_count': len(zero_starts),
              'window_count': len(windows)}
    points = {-limit, 0, limit}
    for i, (lo, hi) in enumerate(windows):
        edges = (lo, hi, hi + post_empty_ns) if i % 2 else (lo, hi)
        for edge in edges:
            for stamps in (starts, ends, zero_starts):
                first = bisect_left(stamps, edge - limit)
                last = bisect_right(stamps, edge + limit)
                points.update(stamp - edge for stamp in stamps[first:last])
    ordered = sorted(points)
    points.update(left + 1 for left, right in zip(ordered, ordered[1:]) if right - left > 1)

    chosen = chosen_membership = None
    saw_scored_zero = False
    for delta in sorted(points, key=abs):
        # The first and last boundaries must enclose the entire positive trace.
        if starts and (starts[0] < windows[0][0] + delta or ends[-1] > windows[-1][1] + delta):
            continue
        ranges = []
        scored_zero = False
        for i, (lo, hi) in enumerate(windows):
            lo, hi = lo + delta, hi + delta
            before, through = bisect_left(starts, lo), bisect_right(starts, hi)
            if before != bisect_right(ends, lo) or through != bisect_right(ends, hi):
                break
            # Always forbid cache-to-call work. Only input restoration can
            # occupy a call-to-cache gap, and only beyond the empty guard.
            if ranges and (i % 2 or not allow_inter_pair_work) and ranges[-1][1] != before:
                break
            if i % 2:
                if bisect_left(starts, hi + post_empty_ns) != through:
                    break
                if bisect_left(zero_starts, lo) != bisect_right(zero_starts, hi):
                    # Even a call consisting entirely of zeros is a fatal
                    # timing failure if no clean assignment exists.
                    scored_zero = True
                elif before == through:
                    break
            elif before == through:
                break
            ranges.append((before, through))
        else:
            if scored_zero:
                saw_scored_zero = True
                continue
            membership = tuple(ranges)
            if chosen is None:
                chosen, chosen_membership = delta, membership
            elif membership != chosen_membership:
                raise AmbiguousClockAlignment('ambiguous Ascend balanced clock alignment',
                                              category='timing_alignment_ambiguous', detail=detail)
    if chosen is None and saw_scored_zero:
        raise CaptureError('invalid Ascend batch evidence', category='timing_zero_kernel_duration', detail=detail)
    return chosen


def _assign(records, windows, continuous):
    starts = [lo for lo, _ in windows]
    durations = [[] for _ in windows]
    for start, duration in records:
        i = bisect_right(starts, start) - 1
        if i >= 0 and start <= windows[i][1]:
            if duration > windows[i][1] - start:
                raise ValueError('Ascend kernel crosses capture boundary')
            durations[i].append(duration)
        elif not continuous or (i + 1 < len(starts) and duration > starts[i + 1] - start):
            raise ValueError('Ascend kernel outside judge capture interval')
        # Only complete work in gaps (probes, input restoration, etc.) is excluded.
    totals = [math.fsum(group) / 1000 for group in durations]
    if any(not math.isfinite(total) or total <= 0 for total in totals):
        raise ValueError('no positive Ascend kernel duration')
    return totals


def _window_sums(method, data, card, windows, *, continuous, max_clock_offset_ns: int = 0,
                 expected_d2h_widths=None, post_call_empty_ns: int = 0, allow_inter_pair_work: bool = True):
    # All boundaries come from the judge. The worker cannot label a launch as setup.
    if not windows or any(lo >= hi or (i and lo <= windows[i - 1][1])
                          for i, (lo, hi) in enumerate(windows)):
        raise ValueError('ambiguous Ascend capture windows')
    if method == BALANCED_MSPTI:
        activities, dmas = decode_kms2(data)
        audit_balanced_mspti_dma(dmas, card, expected_d2h_widths)
    else:
        activities = _records(PROFILER if method == BALANCED_PROFILER else method, data)
    records = []
    devices = set()
    for device, start, duration in activities:
        devices.add(device)
        if len(devices) > 1 or device not in (0, card):
            raise ValueError('mismatched Ascend device')
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError('invalid Ascend kernel timestamp')
        records.append((start, duration))
    zero_duration_count = sum(1 for _, dur in records if not dur)
    positive_count = len(records) - zero_duration_count
    detail = {'record_count': len(records), 'zero_duration_count': zero_duration_count,
              'window_count': len(windows)}
    message = 'invalid Ascend batch evidence' if continuous else 'invalid Ascend device timing evidence'
    if method in BALANCED_METHODS:
        if max_clock_offset_ns < 0 or post_call_empty_ns < 0:
            raise ValueError('invalid Ascend clock bounds')
        if not positive_count or (not continuous and zero_duration_count):
            raise CaptureError(message, category='timing_zero_kernel_duration', detail=detail)
        if continuous:
            delta = _balanced_clock_offset(
                records, windows, max_clock_offset_ns, post_call_empty_ns or BALANCED_POST_CALL_EMPTY_NS,
                allow_inter_pair_work=method == BALANCED_PROFILER and allow_inter_pair_work)
            if delta is None:
                category = 'timing_alignment_unavailable' if max_clock_offset_ns else 'timing_boundary_crossing'
                raise RecoverableContinuousCaptureError(message, category=category, detail=detail)
        else:
            # Every launch belongs to this one call. Intersect all permitted
            # shifts using integer epoch timestamps, including fractional ns.
            lo, hi = windows[0]
            lower = max(-max_clock_offset_ns, max(s + math.ceil(d) for s, d in records) - hi)
            upper = min(max_clock_offset_ns, min(s for s, _ in records) - lo)
            if lower > upper:
                raise CaptureError(message, category='timing_invalid_evidence', detail=detail)
            delta = min(upper, max(0, lower))
        windows = [(lo + delta, hi + delta) for lo, hi in windows]
    elif continuous and method == ADAPTIVE_PROFILER and max_clock_offset_ns > 0:
        if positive_count == 0:
            raise CaptureError(message, category='timing_zero_kernel_duration', detail=detail)
        delta = _clock_offset(records, windows, max_clock_offset_ns)
        if delta is None:
            raise RecoverableContinuousCaptureError(message, category='timing_alignment_unavailable', detail=detail)
        windows = [(lo + delta, hi + delta) for lo, hi in windows]
    try:
        return _assign(records, windows, continuous)
    except ValueError as exc:
        if str(exc) == 'no positive Ascend kernel duration':
            raise CaptureError(message, category='timing_zero_kernel_duration', detail=detail) from exc
        if (continuous and method == ADAPTIVE_PROFILER and positive_count > 0
                and str(exc) in ('Ascend kernel crosses capture boundary',
                                 'Ascend kernel outside judge capture interval')):
            raise RecoverableContinuousCaptureError(
                message, category='timing_boundary_crossing', detail=detail) from exc
        raise


def invocation_us(method, data, *, card, start_ns, end_ns, max_clock_offset_ns: int = 0,
                  expected_d2h_widths=None, post_call_empty_ns: int = 0, allow_inter_pair_work: bool = True):
    """Judge a complete capture. Sum launches, including repeats, copies and casts."""
    try:
        return _window_sums(method, data, card, [(start_ns, end_ns)], continuous=False,
                            max_clock_offset_ns=max_clock_offset_ns, expected_d2h_widths=expected_d2h_widths,
                            post_call_empty_ns=post_call_empty_ns, allow_inter_pair_work=allow_inter_pair_work)[0]
    except CaptureError:
        raise
    except (csv.Error, struct.error, ValueError, OverflowError) as exc:
        if method not in BALANCED_METHODS:
            raise
        raise CaptureError('invalid Ascend device timing evidence', category=_evidence_category(exc)) from exc


def batch_times(method, data, card, windows, *, max_clock_offset_ns: int = 0,
                expected_d2h_widths=None, post_call_empty_ns: int = 0, allow_inter_pair_work: bool = True):
    """Every call is preceded by a separate, synchronized cache-conditioning window."""
    if method not in DYNAMIC_METHODS or not windows or len(windows) % 2:
        raise CaptureError('incomplete Ascend batch', category='timing_incomplete_captures')
    try:
        return _window_sums(method, data, card, windows, continuous=True,
                            max_clock_offset_ns=max_clock_offset_ns, expected_d2h_widths=expected_d2h_widths,
                            post_call_empty_ns=post_call_empty_ns, allow_inter_pair_work=allow_inter_pair_work)[1::2]
    except CaptureError:
        raise
    except (csv.Error, struct.error, ValueError, OverflowError) as exc:
        raise CaptureError('invalid Ascend batch evidence', category=_evidence_category(exc)) from exc
