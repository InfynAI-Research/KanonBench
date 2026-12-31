"""Freeze ATen Bench signatures and evaluate candidates against independent inputs."""
import argparse
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import time
from typing import Any

from kanon_bench.common import ascend_sampling
from kanon_bench.common.errors import EvalError
from kanon_bench.common.hardware import load_chip_config, normalize_chip_name
from kanon_bench.common.io import atomic_write_json, atomic_write_text, hash_source_tree, sha256_bytes
from kanon_bench.common.optimization import require_optimization_contract
from kanon_bench.common.schemas import (EvaluatorManifest, EvaluatorReportMapping, TaskBudget, TaskInputCase,
                            TaskSpec, is_public_case, sanitize_diagnostics)
from kanon_bench.eval.base import (ascend_timing, build_native_extension, geometric_mean_speedup, load_torch_runtime,
                       normalize_eval_report, run_isolated_cases, static_guard_tree,
                       weighted_harmonic_speedup, write_evaluator_manifest)
from kanon_bench.eval.base.attestation import stage_source_tree
from kanon_bench.eval.base.builder import native_source_dir
from kanon_bench.eval.base.wire import FORMAL_ERROR_CLASSES, UnsupportedCase


EXACT_VALUE_OPS = frozenset('alias bitwise_not cat clone contiguous copy_ detach expand gather index index_select neg permute reshape select slice split split_with_sizes squeeze stack t to transpose type_as unbind unsqueeze view _unsafe_view where'.split())
INPLACE_OPS = frozenset('add_ copy_ div_ fill_ index_copy_ index_put_ masked_fill_ mul_ scatter_ scatter_add_ sub_ zero_'.split())
DTYPE_TOLERANCES = {'float64': (1e-10, 1e-8), 'float32': (1e-5, 1e-4),
                    'float16': (2e-3, 2e-3), 'bfloat16': (1e-2, 1.6e-2)}
_METRIC = 'weighted_harmonic_speedup'
_SPEC = 'bench/eval_spec.json'
_REF = 'bench/reference.py'
_MANIFEST = 'bench/kanon-evaluator.json'
_SYNTH_CHUNK = 1 << 20
_ACCEL_SYNTH_CHUNK = 8 << 20


def _manifest_lock(record):
    """Select the manifest filename and its sibling checksum, never the chip spelling."""
    locks = []
    for key, value in record.items():
        if isinstance(value, dict):
            locks.extend(_manifest_lock(value))
        elif isinstance(value, str) and value.endswith('.json'):
            prefix = key.removesuffix('_path').removesuffix('_file').removesuffix('_relpath')
            digest = record.get(prefix + '_sha256', record.get('sha256'))
            if digest is not None:
                locks.append((Path(value), digest))
    return locks


def load_manifest(chip: str, repo_root: Path | None = None) -> dict[str, Any]:
    from kanon_bench.paths import manifests_dir
    directory = (Path(repo_root) / 'manifests').resolve() if repo_root else manifests_dir()
    root = directory.parent
    matches = []
    for name, digest in _manifest_lock(load_chip_config(root, chip)):
        path = (directory / name.name).resolve()
        if path.parent == directory and path.is_file():
            matches.append((path, digest))
    if len(matches) != 1:
        raise EvalError(f'expected one locked ATen manifest for {chip}')
    path, digest = matches[0]
    data = path.read_bytes()
    if sha256_bytes(data) != digest:
        raise EvalError(f'ATen manifest checksum mismatch: {path.name}')
    manifest = json.loads(data)
    if str(manifest.get('schema_version')) not in ('1', '1.0'):
        raise EvalError(f'unsupported ATen manifest schema version: {path.name}')
    return manifest


def list_operators(chip, repo_root=None) -> list[str]:
    return [entry['operator'] for entry in load_manifest(chip, repo_root)['kernels']]


def _entry(manifest, operator):
    matches = [entry for entry in manifest['kernels'] if entry['operator'] == operator]
    if len(matches) != 1:
        raise EvalError(f'expected one ATen entry for {operator!r}')
    return matches[0]


def get_operator_entry(chip, operator, repo_root=None) -> dict[str, Any]:
    return _entry(load_manifest(chip, repo_root), operator)


def _parts(operator):
    namespace, name, overload = operator.split('.')
    if namespace not in ('aten', 'npu') or not all(s.isidentifier() for s in (name, overload)):
        raise EvalError('invalid operator name')
    return namespace, name, overload


def resolve_aten_callable(operator: str, runtime):
    namespace, name, overload = _parts(operator)
    return getattr(getattr(getattr(runtime.ops, namespace), name), overload)


def _map(value, leaf):
    if isinstance(value, dict):
        return {k: _map(v, leaf) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_map(v, leaf) for v in value)
    return leaf(value)


def _oracle(fn, runtime, operator=None):
    def promote(value):
        low = (runtime.bfloat16, runtime.float16)
        if isinstance(value, runtime.Tensor) and value.dtype in low:
            return value.float()
        if isinstance(value, runtime.dtype) and value in low:
            return runtime.float32
        return value

    def call(*args, **kwargs):
        if operator == 'aten.embedding.default':
            return promote(fn(*args, **kwargs))
        return fn(*_map(args, promote), **_map(kwargs, promote))
    return call


def _put(inputs, path, value):
    root, *parts = path.split('/')
    if root not in inputs or not parts:
        raise EvalError(f'invalid input path: {path}')
    node = inputs[root]
    for i, part in enumerate(parts):
        key = part
        if isinstance(node, list):
            if not part.isdecimal():
                raise EvalError(f'expected list index: {path}')
            key = int(part)
            node.extend([None] * max(0, key + 1 - len(node)))
        if i == len(parts) - 1:
            node[key] = value
        else:
            if (key not in node if isinstance(node, dict) else node[key] is None):
                node[key] = [] if parts[i + 1].isdecimal() else {}
            node = node[key]


def _input_spec(kernel, case, cuts):
    return {**case, 'cutpoints': cuts, 'operands': case.get('operands', kernel.get('operands', {}))}


def _weight(signature):
    return signature['cluster_time_pct'] if 'cluster_time_pct' in signature else signature['time_pct']


def _task_case(kernel, signature, cuts):
    tolerance = _tolerance(kernel['operator'], signature)
    inputs = _input_spec(kernel, signature, cuts)
    inputs.update(weight=_weight(signature), tolerance=tolerance)
    return TaskInputCase(signature['sig_id'], {'phase': signature['phase']}, tolerance, inputs)


def _bounds(operand, limits):
    lo, hi = limits[:2] if limits is not None else (operand.get('min'), operand.get('max'))
    if any(n is not None and not math.isfinite(n) for n in (lo, hi)):
        raise UnsupportedCase('invalid slot range')
    if lo is not None and hi is not None and lo > hi:
        raise UnsupportedCase('range is empty')
    return lo, hi


def _operand_profiles(case):
    profiles = case.get('operands') or {}
    return profiles if isinstance(profiles, dict) else {p['path']: p for p in profiles}


def _constant_inputs(case):
    profiles = _operand_profiles(case)
    ranges = case.get('slot_ranges', {})
    for desc in case['in_tensors']:
        if math.prod(desc['shape']) == 0:
            continue
        path = desc['path']
        lo, hi = _bounds(profiles.get(path, desc), ranges.get(path))
        if lo is None or lo != hi:
            return False
    return True


def _zero_fraction(operand, default):
    pct = operand.get('zero_pct')
    return default if pct is None else min(1., max(0., float(pct) / 100.))


def _histogram(torch, size, dtype, device, gen, operand, cuts, lo, hi, *, compute_device=None):
    if lo is None:
        lo = min(-1., cuts[0] * 1.25 - 1) if cuts else -1.
    if hi is None:
        hi = max(1., cuts[-1] * 1.25 + 1) if cuts else 1.
    if lo > hi:
        raise UnsupportedCase('range is empty')
    if lo == hi:
        return torch.full((size,), lo, dtype=dtype, device=device)
    edges = [min(max(v, lo), hi) for v in (lo, *cuts, hi)]
    counts = operand.get('counts') or []
    weights = [max(0., float(c)) if a < b else 0. for a, b, c in zip(edges, edges[1:], counts)]
    weighted = bool(cuts and len(counts) == len(cuts) + 1 and sum(weights) > 0)
    precision = (torch.float64 if dtype == torch.float64 or max(abs(lo), abs(hi), hi - lo) > torch.finfo(torch.float32).max
                 else torch.float32)
    if weighted:
        masses = torch.tensor([w for w in weights if w], dtype=torch.float64, device='cpu')
        cdf = (masses / masses.sum()).cumsum(0)
        cdf[-1] = 1.
        start_prob = torch.cat((cdf.new_zeros(1), cdf[:-1]))
        lower = torch.tensor([a for a, w in zip(edges, weights) if w], dtype=precision, device='cpu')
        upper = torch.tensor([b for b, w in zip(edges[1:], weights) if w], dtype=precision, device='cpu')
    out = torch.empty(size, dtype=dtype, device=device)
    sparsity = _zero_fraction(operand, 0.) if lo <= 0 <= hi else 0.
    accelerated = (compute_device is not None and compute_device.type in ('npu', 'cuda')
                   and size >= _SYNTH_CHUNK and precision == torch.float32
                   and (not weighted or float((cdf - start_prob).min()) >= 1e-5))
    chunk = _SYNTH_CHUNK
    if accelerated:
        lo_bound = torch.tensor(lo, dtype=dtype).item()
        hi_bound = torch.tensor(hi, dtype=dtype).item()
        dev_seed = int(torch.randint(0, (1 << 63) - 1, (1,), generator=gen, device='cpu').item())
        gen = torch.Generator(device=compute_device).manual_seed(dev_seed)
        chunk = max(_SYNTH_CHUNK, _ACCEL_SYNTH_CHUNK)
        if weighted:
            cdf, start_prob, lower, upper = (t.to(device=compute_device, dtype=precision)
                                             for t in (cdf, start_prob, lower, upper))
            cdf[-1] = 1.
    else:
        compute_device = 'cpu'
    for start in range(0, size, chunk):
        count = min(chunk, size - start)
        if weighted:
            u = torch.rand(count, generator=gen, dtype=cdf.dtype, device=compute_device)
            i = torch.searchsorted(cdf, u, right=True)
            if accelerated:
                i.clamp_max_(cdf.numel() - 1)
                base = start_prob[i]
                fraction = ((u - base) / (cdf[i] - base).clamp_min_(1e-30)).clamp_(0., 1.)
            else:
                fraction = ((u - start_prob[i]) / (cdf[i] - start_prob[i])).to(precision)
            values = torch.lerp(lower[i], upper[i], fraction)
        else:
            values = torch.rand(count, generator=gen, dtype=precision, device=compute_device).mul_(hi - lo).add_(lo)
        if accelerated:
            values = values.to(dtype)
            values.clamp_(lo_bound, hi_bound)
        if sparsity:
            mask = torch.rand(count, generator=gen, device=compute_device, dtype=torch.float32 if accelerated else None)
            values.masked_fill_(mask < sparsity, 0)
        out[start:start + count].copy_(values if accelerated else values.to(dtype))
    return out


def _layout(desc):
    shape = tuple(desc['shape'])
    stride = None if desc.get('stride') is None else tuple(desc['stride'])
    offset = desc.get('storage_offset', 0)
    if (type(offset) is not int or offset < 0 or stride is not None and len(shape) != len(stride)
            or any(type(n) is not int or n < 0 for n in shape + (stride or ()))):
        raise UnsupportedCase('invalid strided tensor description')
    span = math.prod(shape)
    if stride is not None and span:
        span = 1 + sum((n - 1) * s for n, s in zip(shape, stride))
    return shape, stride, offset, offset + span


def _transfer_devices(torch, case, target):
    scalars = case.get('scalars', {})
    ins, outs = case.get('in_tensors', []), case.get('out_tensors', [])
    src = case.get('source_device') or next((d.get('device') for d in ins if d['path'] in ('args/0', 'kwargs/self')), None)
    dst = (case.get('target_device') or scalars.get('kwargs/device') or scalars.get('args/1')
           or next((d['device'] for d in outs if d.get('device')), None))
    if not src or not dst:
        raise UnsupportedCase('transfer source or destination device was not recorded')
    recorded = [src, dst, scalars.get('args/1'), scalars.get('kwargs/device'), *(d.get('device') for d in ins + outs)]
    ordinals = {s for s in recorded if isinstance(s, str) and s.startswith(target.type + ':')}
    if len(ordinals) > 1:
        raise UnsupportedCase('transfer requires an unassigned accelerator')

    def bind(name):
        kind = str(name).split(':', 1)[0]
        if kind == 'cpu':
            return torch.device('cpu')
        if kind != target.type:
            raise UnsupportedCase('transfer requires an unassigned accelerator')
        return target
    return bind(src), bind(dst)


def _index_bound(name, path, shape, scalars):
    if name == 'embedding' and path in ('args/1', 'kwargs/indices'):
        return shape[0]
    if name in ('index', 'index_put_', '_unsafe_index') and path.startswith(('args/1/', 'kwargs/indices/')):
        return shape[int(path.rsplit('/', 1)[1])]
    if name in ('gather', 'scatter_', 'scatter_add_', 'index_select', 'index_copy_') and path in ('args/2', 'kwargs/index'):
        return shape[scalars.get('args/1', scalars.get('kwargs/dim', 0))] if shape else 1
    return None


def _integer_bounds(torch, dtype, lo, hi, bound):
    info = torch.iinfo(dtype)
    low = max(info.min, math.ceil(lo) if lo is not None else 0, 0 if bound is not None else info.min)
    high = min(info.max, math.floor(hi) if hi is not None else (bound - 1 if bound is not None else 1023),
               bound - 1 if bound is not None else info.max)
    return low, high


def _integers(torch, size, dtype, device, gen, lo, hi, bound, *, shift=False, group_extent=None):
    low, high = _integer_bounds(torch, dtype, lo, hi, bound)
    if size and low > high:
        raise UnsupportedCase('index domain and observed range do not overlap')
    if size and group_extent is not None and not low <= group_extent <= high:
        raise UnsupportedCase('expert offsets cannot cover workload within observed range')
    out = torch.empty(size, dtype=dtype, device=device)
    for start in range(0, size, _SYNTH_CHUNK):
        count = min(_SYNTH_CHUNK, size - start)
        if low == high:
            out[start:start + count].fill_(low)
        else:
            stop = high if high == (1 << 63) - 1 else high + 1
            values = torch.randint(low, stop, (count,), dtype=dtype, generator=gen, device='cpu')
            if shift:
                values = torch.where(values == high, low, values + 1)
            out[start:start + count].copy_(values)
    if size and group_extent is not None:
        out = out.clamp_(0, group_extent).sort().values
        out[-1] = group_extent
    return out


def _boolean(torch, size, device, gen, operand, lo, hi, *, index_shape, layout, outputs):
    probability = 0. if lo == 1 else 1. if hi == 0 else _zero_fraction(operand, .5)
    out = torch.empty(size, dtype=torch.bool, device=device)
    for start in range(0, size, _SYNTH_CHUNK):
        count = min(_SYNTH_CHUNK, size - start)
        out[start:start + count].copy_(torch.rand(count, generator=gen, device='cpu') >= probability)
    shape, _, offset, end = layout
    if shape == index_shape and end > offset and outputs and 0 < probability < 1:
        repeats = math.prod(shape) // (end - offset)
        needed = math.prod(outputs[0]['shape'])
        if repeats and needed % repeats == 0 and 0 <= needed // repeats <= end - offset:
            out.fill_(False)
            chosen = torch.randperm(end - offset, generator=gen, device='cpu')[:needed // repeats] + offset
            out[chosen.to(device)] = True
    return out


def _one_call(torch, operator, case, cuts, device, seed, *, public=False, weight=None, pair_seed=None):
    _, name, _ = _parts(operator)
    target = torch.device(device)
    source = dest = target
    cpu_input_paths = []
    if operator == 'aten.to.device':
        source, dest = _transfer_devices(torch, case, target)
    scalars = case.get('scalars', {})
    inputs = {'args': [], 'kwargs': {}}

    def scalar(value):
        if isinstance(value, str):
            if value.startswith('torch.'):
                item = getattr(torch, value[6:], None)
                if isinstance(item, (torch.dtype, torch.layout, torch.memory_format)):
                    return item
            if value in ('-inf', 'inf', 'nan'):
                return float(value)
        return value

    for path, value in scalars.items():
        if path.split('/', 1)[0] != 'output':
            _put(inputs, path, _map(value, scalar))
    descs = {d['path']: d for d in case['in_tensors']}
    if operator == 'aten.to.device':
        device_path = 'kwargs/device' if 'kwargs/device' in scalars or 'kwargs/self' in descs else 'args/1'
        _put(inputs, device_path, dest)
    elif name == 'arange':
        _put(inputs, 'kwargs/device', target)

    primary = tuple(descs.get('args/0', {}).get('shape', ()))
    layouts = {path: _layout(d) for path, d in descs.items()}
    extents = {}
    for path, desc in descs.items():
        key = desc.get('storage_id', path)
        extents[key] = max(extents.get(key, 0), layouts[path][-1])
    profiles = _operand_profiles(case)
    cuts = tuple(map(float, cuts or ()))
    if not all(math.isfinite(v) for v in cuts) or list(cuts) != sorted(cuts):
        raise UnsupportedCase('invalid histogram boundaries')
    gen = torch.Generator(device='cpu').manual_seed(seed)
    stores = {}
    if weight is not None:
        key = descs['args/0'].get('storage_id', 'args/0')
        stores[key] = weight.as_strided((extents[key],), (1,), 0), weight.device
    for path, desc in descs.items():
        key = desc.get('storage_id', path)
        size = extents[key]
        layout = layouts[path]
        shape, stride, offset, _ = layout
        dtype = getattr(torch, desc['dtype'].removeprefix('torch.'))
        operand = profiles.get(path, desc)
        lo, hi = _bounds(operand, case.get('slot_ranges', {}).get(path))
        cpu_input = source.type == 'cpu' if operator == 'aten.to.device' else desc.get('device') == 'cpu'
        if cpu_input:
            cpu_input_paths.append(tuple(int(part) if part.isdecimal() else part for part in path.split('/')))
        storage_device = source if public and not cpu_input else torch.device('cpu')
        if key not in stores:
            if dtype.is_floating_point:
                flat = _histogram(torch, size, dtype, storage_device, gen, operand, cuts, lo, hi,
                                  compute_device=source if not cpu_input else None)
            elif dtype == torch.bool:
                index_shape = primary if operator == 'aten.index.Tensor' and path == 'args/1/0' else None
                flat = _boolean(torch, size, storage_device, gen, operand, lo, hi, index_shape=index_shape,
                                layout=layout, outputs=case.get('out_tensors'))
            else:
                embedding = name == 'embedding' and path in ('args/1', 'kwargs/indices')
                if embedding:
                    gen.manual_seed(seed if pair_seed is None else pair_seed)
                group = primary[0] if name == '_grouped_mm' and path in ('args/2', 'kwargs/offs') else None
                flat = _integers(torch, size, dtype, storage_device, gen, lo, hi, _index_bound(name, path, primary, scalars),
                                 shift=embedding and pair_seed is not None, group_extent=group)
            stores[key] = flat, storage_device
        flat, placement = stores[key]
        if flat.dtype != dtype or placement != storage_device:
            raise UnsupportedCase('incompatible dtype or device for aliased inputs')
        if weight is not None and path == 'args/0':
            tensor = weight
        elif stride is None:
            tensor = flat.narrow(0, offset, math.prod(shape)).view(shape)
        else:
            tensor = flat.as_strided(shape, stride, offset)
        if name == 'linalg_solve_triangular' and path == 'args/0' and not inputs['kwargs'].get('unitriangular', False):
            diag = tensor.diagonal(dim1=-2, dim2=-1)
            replacement = min(max(1., lo if lo is not None else 0.), hi if hi is not None else 1.)
            zeros = diag == 0
            if replacement == 0 and zeros.any():
                raise UnsupportedCase('singular observed triangular diagonal')
            diag.masked_fill_(zeros, replacement)
        if tensor.numel() and not (weight is not None and path == 'args/0'):
            if (lo is not None and tensor.amin().item() < torch.tensor(lo, dtype=dtype).item()
                    or hi is not None and tensor.amax().item() > torch.tensor(hi, dtype=dtype).item()):
                raise UnsupportedCase('synthesized tensor violates observed range')
        _put(inputs, path, tensor)
    if cpu_input_paths:
        inputs['cpu_input_paths'] = tuple(cpu_input_paths)
    return inputs


def materialize_public_inputs(operator: str, inputs_spec: dict, *, device: str, seed: int):
    """Build one public call and identify its mutable positional arguments."""
    if 'in_tensors' not in inputs_spec:
        raise UnsupportedCase('public case has no recorded ATen tensor descriptors')
    runtime = load_torch_runtime(device)
    packet = _one_call(runtime, operator, inputs_spec, inputs_spec.get('cutpoints'), device, seed, public=True)
    name = _parts(operator)[1]
    return tuple(packet['args']), packet['kwargs'], [0] if name in INPLACE_OPS or name.endswith('_') else []


def _tensors_equal(runtime, left, right):
    if left is right:
        return True
    if isinstance(left, runtime.Tensor):
        return runtime.equal(left, right)
    if isinstance(left, dict):
        return all(_tensors_equal(runtime, value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return all(_tensors_equal(runtime, a, b) for a, b in zip(left, right, strict=True))
    return True


def _distinct_float(runtime, old, lo, hi):
    limit = runtime.finfo(old.dtype).max
    low = max(-limit, lo) if lo is not None else -limit
    high = min(limit, hi) if hi is not None else limit
    for target in (1., -1., high, low):
        value = old.new_tensor(min(high, max(low, target)))
        if value.item() < low:
            value = runtime.nextafter(value, old.new_tensor(math.inf))
        elif value.item() > high:
            value = runtime.nextafter(value, old.new_tensor(-math.inf))
        if low <= value.item() <= high and value.item() != old.item():
            return value
    return None


def _perturb_alternate(runtime, case, name, alternate):
    profiles = _operand_profiles(case)
    descriptors = {d['path']: d for d in case['in_tensors']}
    primary = tuple(descriptors.get('args/0', {}).get('shape', ()))
    for path, desc in reversed(descriptors.items()):
        tensor = alternate
        for part in path.split('/'):
            tensor = tensor[int(part) if isinstance(tensor, (tuple, list)) else part]
        if not tensor.numel():
            continue
        lo, hi = _bounds(profiles.get(path, desc), case.get('slot_ranges', {}).get(path))
        if lo is not None and lo == hi:
            continue
        old = tensor[(0,) * tensor.ndim]
        if tensor.dtype == runtime.bool:
            if (lo is not None and lo > 0) or (hi is not None and hi < 1):
                continue
            value = ~old
        elif tensor.is_floating_point():
            value = _distinct_float(runtime, old, lo, hi)
            if value is None:
                continue
        else:
            bound = _index_bound(name, path, primary, case.get('scalars', {}))
            lo, hi = _integer_bounds(runtime, tensor.dtype, lo, hi, bound)
            if name == '_grouped_mm' and path in ('args/2', 'kwargs/offs'):
                if tensor.numel() == 1:
                    continue
                hi = min(hi, tensor[1].item())
            if lo >= hi:
                continue
            if not tensor.dtype.is_signed and tensor.element_size() > 1:
                value = lo if old.item() == hi else min(hi, max(lo, old.item() + 1))
            else:
                value = runtime.where(old == hi, lo, old + 1).clamp(lo, hi)

        # Clone the entire backing store so offsets, strides, and sibling aliases survive.
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        base = tensor.as_strided((size,), (1,), 0).clone()
        base[tensor.storage_offset()] = value

        def rebind(leaf):
            if isinstance(leaf, runtime.Tensor) and runtime._C._is_alias_of(leaf, tensor):
                return base.as_strided(leaf.shape, leaf.stride(), leaf.storage_offset())
            return leaf

        return _map(alternate, rebind)
    raise UnsupportedCase('no distinct representable alternate in the recorded input domains')


def synthesize_aten_case_inputs(case, operator, cutpoints, seed, *, runtime=None, device: str = 'cpu') -> dict[str, Any]:
    runtime = runtime if runtime is not None else load_torch_runtime('cpu')
    name = _parts(operator)[1]
    inputs = _one_call(runtime, operator, case, cutpoints, device, seed)
    weight = inputs['args'][0] if name == 'embedding' else None
    allow_unchanged = _constant_inputs(case)
    for attempt in range(1, 5):
        alternate = _one_call(runtime, operator, case, cutpoints, device, (seed + attempt) % (1 << 64),
                              weight=weight, pair_seed=(seed + attempt - 1) % (1 << 64))
        if allow_unchanged or not _tensors_equal(runtime, inputs, alternate):
            break
    else:
        alternate = _perturb_alternate(runtime, case, name, alternate)
        if _tensors_equal(runtime, inputs, alternate):
            raise UnsupportedCase('alternate tensors are unchanged after perturbation')
    alternate.pop('cpu_input_paths', None)
    return {**inputs, 'alternate': alternate, 'in_place': name in INPLACE_OPS or name.endswith('_'),
            'destination': ['args', 0], 'check_stride': name == 'contiguous',
            'allow_unchanged_alternate': allow_unchanged}


def _tolerance(operator, case):
    values = [DTYPE_TOLERANCES.get(t['dtype'].removeprefix('torch.'), (0., 0.)) for t in case['out_tensors']]
    atol, rtol = (0., 0.) if _parts(operator)[1] in EXACT_VALUE_OPS else max(values)
    return dict(max_atol=atol, max_rtol=rtol, required_match_ratio=1.)


def _check_timeout(timeout):
    import math

    try:
        valid = type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0
    except OverflowError:
        valid = False
    if not valid:
        raise EvalError('timeout must be a positive finite number')


def optimization_inputs(spec, device):
    from kanon_bench.eval.suites.custom import paired

    kernel = spec['kernel']
    operator = kernel['operator']
    _, op, _ = _parts(operator)
    cases = tuple(_task_case(kernel, c, spec['cutpoints']) for c in kernel['golden_cases']
                  if is_public_case(c['sig_id'], c))
    metric = ascend_timing.metric(spec, _METRIC)
    optimization = paired.optimization(
        cases, spec, device, starter='candidate.py', metric=metric,
        in_place=op in INPLACE_OPS or op.endswith('_'), forbidden_calls=(operator,),
        input_keys=('sig_id', 'in_tensors', 'scalars', 'out_tensors', 'phase', 'mean_us', 'cluster_time_pct',
                    'time_pct', 'weight', 'tolerance', 'slot_ranges', 'source_device',
                    'target_device'))
    return cases, optimization


def build_task(operator, task_dir, *, chip='ascend910b', device='npu:0', allow_native_build=True,
               require_native_kernel=False, allowed_approaches=('ascendc', 'triton-ascend'), max_rounds=8,
               repo_root=None, python_executable=None, wall_seconds: float | None = None,
               timeout: float | None = None, timing_method=None) -> Path:
    if timeout is not None:
        _check_timeout(timeout)
    root = Path(task_dir)
    manifest = load_manifest(chip, repo_root)
    kernel = _entry(manifest, operator)
    if require_native_kernel and not allow_native_build:
        raise EvalError('a required native artifact needs native builds enabled')
    entrypoint = f'candidate:CUSTOM_KERNELS[{operator}]'
    baseline_src = (
        'import torch\n'
        + ('import torch_npu\n' if operator.startswith('npu.') else '')
        + f'CUSTOM_KERNELS = {{{operator!r}: torch.ops.{operator}}}\n'
    )
    _, op, _ = _parts(operator)
    mutable = op in INPLACE_OPS or op.endswith('_')
    if timing_method is None:
        timing_method = ascend_timing.default_balanced_method(device, operator, mutable=mutable)
    timing = ascend_timing.task_settings(timing_method, device)
    if timing.get('timing_method') == ascend_timing.BALANCED_MSPTI and mutable:
        raise EvalError('ascend_mspti_balanced_median does not support in-place/mutable operators; '
                        'use ascend_profiler_balanced_median')
    objective = 'Maximize weighted harmonic speedup across all recorded signatures.'
    if timing:
        objective += ' ' + ascend_timing.OBJECTIVE
    spec = dict(schema_version=1, kernel=kernel, cutpoints=manifest['cutpoints'], chip=normalize_chip_name(chip),
                device=device, entrypoint=entrypoint, allow_native_build=allow_native_build, native_target_name='kanon_op',
                require_native_kernel=require_native_kernel, allowed_approaches=list(allowed_approaches), **timing)
    metric = ascend_timing.metric(spec, _METRIC)
    cases, optimization = optimization_inputs(spec, device)
    task = TaskSpec(f'aten-bench-{chip}-{operator}', operator, 'ascend', spec['chip'], 'CANN', objective,
                    ('Match every signature, including alternate inputs and in-place semantics.',),
                    tuple(spec['allowed_approaches']), {'candidate.py': baseline_src}, (entrypoint,), cases,
                    TaskBudget(max_rounds=max_rounds, wall_seconds=wall_seconds), evaluator_manifest_path=_MANIFEST,
                    metadata=dict(timing, suite='aten_bench', spec=_SPEC, optimization=optimization))
    atomic_write_text(root / _REF, 'def reference(*args, **kwargs):\n    import torch\n'
                      + ('    import torch_npu\n' if operator.startswith('npu.') else '')
                      + f'    return torch.ops.{operator}(*args, **kwargs)\n', mode=0o444)
    atomic_write_json(root / _SPEC, spec, mode=0o444)
    atomic_write_json(root / 'task.json', task.to_dict(), mode=0o444)
    command = (str(python_executable or sys.executable), '-B', '-m', 'kanon_bench.eval.dispatcher', 'evaluate',
               '--suite', 'aten_bench', '--spec', _SPEC, '--candidate', '{candidate}', '--report', '{report}',
               '--device', device)
    if timeout is not None:
        command += ('--timeout', str(float(timeout)))
    write_evaluator_manifest(root, backend='ascend', command=command, required_cases=[c['sig_id'] for c in kernel['golden_cases']],
        fixed_inputs={p: p for p in ('task.json', _REF, _SPEC)}, report_mapping=EvaluatorReportMapping(
            'cases', 'case_name', 'passed', 'complete', 'static_checked', 'device_enabled', 'score', metric,
            'higher', 'diagnostics'))
    return root


def _public_signatures(signatures: list[dict[str, Any]], task: TaskSpec, manifest: EvaluatorManifest,
                       check_public: str | Sequence[str] | None, sweep_public: str | Sequence[str] | None) -> list[dict[str, Any]]:
    visible = {c.name for c in task.cases if is_public_case(c.name, c.inputs) and is_public_case(c.name, c.axes)}
    visible.intersection_update(manifest.required_cases)
    public = {}
    for sig in signatures:
        name = sig['sig_id']
        if name in visible and is_public_case(name, sig):
            if name in public:
                raise EvalError('unknown public signature')
            public[name] = sig
    if check_public is not None:
        names = [check_public] if isinstance(check_public, str) else check_public
    elif sweep_public is not None:
        parts = sweep_public.split(',') if isinstance(sweep_public, str) else sweep_public
        if not isinstance(parts, Sequence) or not all(isinstance(part, str) for part in parts):
            raise EvalError('unknown public signature')
        names = [part.strip() for part in parts]
    else:
        if not public:
            raise EvalError('no public signatures available')
        return list(public.values())
    if (not isinstance(names, Sequence) or not names
            or any(not isinstance(name, str) or not name.strip() or name not in public for name in names)
            or len(set(names)) != len(names)):
        raise EvalError('unknown public signature')
    return [public[name] for name in names]


def public_baseline(*, spec_path, device, timeout):
    return evaluate(None, spec_path, device=device, timeout=timeout, baseline_public=True)


def check_public(*, spec_path, device, timeout, candidate_dir, case_name=None, case_names=None):
    if case_names is None:
        if not isinstance(case_name, str) or not case_name.strip():
            raise EvalError('unknown public signature')
        selection = case_name
    elif case_name is not None or isinstance(case_names, str) or not isinstance(case_names, Sequence):
        raise EvalError('expected distinct public case names')
    else:
        selection = tuple(case_names)
    return evaluate(candidate_dir, spec_path, device=device, timeout=timeout, check_public=selection)


def qualify_public(*, spec_path, device, timeout, candidate_dir):
    return evaluate(candidate_dir, spec_path, device=device, timeout=timeout, qualify_public=True)


def sweep_public(*, spec_path, device, timeout, candidate_dir, case_names):
    if isinstance(case_names, str) or not isinstance(case_names, Sequence):
        raise EvalError('unknown public signature')
    return evaluate(candidate_dir, spec_path, device=device, timeout=timeout, sweep_public=case_names)


def evaluate(candidate_dir, spec_path, *, device='npu:0', report_path=None, reports_dir=None,
             hidden_dir=None, timeout=300.0, check_public: str | Sequence[str] | None = None, qualify_public: bool = False,
             sweep_public: str | Sequence[str] | None = None, baseline_public: bool = False) -> dict[str, Any]:
    modes = [name for name, active in (
        ('public_check' if isinstance(check_public, str) else 'public_check_batch', check_public is not None),
        ('public_qualify', qualify_public),
        ('public_sweep', sweep_public is not None),
        ('public_baseline', baseline_public),
    ) if active]
    if len(modes) > 1:
        raise EvalError('public evaluation modes are mutually exclusive')
    public_mode = modes[0] if modes else None
    _check_timeout(timeout)
    deadline = time.monotonic() + timeout if public_mode == 'public_check_batch' else None
    path = Path(spec_path).resolve(strict=True)
    root = path.parent.parent
    manifest = EvaluatorManifest.from_dict(json.loads((root / _MANIFEST).read_bytes()))
    manifest.verify_fixed_inputs(root)
    if path != root / _SPEC:
        raise EvalError('expected frozen ATen evaluation spec')
    if public_mode and (hidden_dir is not None or 'KANON_JUDGE_HIDDEN_DIR' in os.environ
                        or 'task.json' not in manifest.fixed_inputs or _SPEC not in manifest.fixed_inputs):
        raise EvalError('public check requires frozen public inputs')
    if hidden_dir and Path(hidden_dir).resolve().is_relative_to(Path(candidate_dir).resolve()):
        raise EvalError('candidate overlaps private inputs')
    spec = json.loads(path.read_bytes())
    baseline_source = None
    if public_mode:
        task = TaskSpec.from_dict(json.loads((root / 'task.json').read_bytes()))
        contract = require_optimization_contract(task, manifest)
        caps = contract.capabilities
        if not (caps.public_baseline if baseline_public else caps.controlled_sweep if sweep_public is not None
                else caps.check_public):
            raise EvalError('public operation unavailable')
        kernel = spec['kernel']
        kernel['golden_cases'] = _public_signatures(kernel['golden_cases'], task, manifest, check_public, sweep_public)
        public = {case['name'] for case in contract.public_cases.cases}
        if any(c['sig_id'] not in public for c in kernel['golden_cases']):
            raise EvalError('unknown public signature')
        if sweep_public is not None and not any(_weight(c) for c in kernel['golden_cases']):
            raise EvalError('public sweep needs a positive case weight')
        if (device != 'cpu' and (sweep_public is not None or baseline_public)
                and spec.get('timing_method') not in ascend_sampling.BALANCED_METHODS):
            spec['timing_method'] = ascend_timing.PROFILER
        if baseline_public:
            baseline_source = task.baseline_files['candidate.py']
            if device == 'cpu':
                spec.pop('timing_method', None)
            spec.update(allow_native_build=False, require_native_kernel=False,
                        allowed_approaches=('pytorch', 'ascendc', 'triton-ascend'))
    with tempfile.TemporaryDirectory(prefix='kanon-snap-') as tmp:
        snapshot = Path(tmp) / 'candidate'
        try:
            if baseline_source is None:
                stage_source_tree(Path(candidate_dir), snapshot)
            else:
                atomic_write_text(snapshot / 'candidate.py', baseline_source)
        except ValueError as exc:
            reasons = [str(exc)]
        except (OSError, RecursionError):
            reasons = ['could not stage candidate source tree']
        else:
            reasons = []
        return _evaluate_snapshot(snapshot, spec, manifest, reasons, device=device, timeout=timeout,
                                  report_path=report_path, reports_dir=reports_dir, public_mode=public_mode,
                                  deadline=deadline)


def _evaluate_snapshot(snapshot, spec, manifest, reasons, *, device, timeout, report_path, reports_dir,
                       public_mode: str | None = None, deadline=None):
    def remaining():
        if deadline is None:
            return timeout
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('public check deadline exceeded')
        return seconds

    kernel = spec['kernel']
    operator, signatures = kernel['operator'], kernel['golden_cases']
    # A failed staging attempt has no complete candidate digest.
    digest = '0' * 64
    allowed = set(spec['allowed_approaches'])
    forbid_compute = bool(device != 'cpu' and (spec['require_native_kernel'] or 'pytorch' not in allowed))
    forbid_target = operator if forbid_compute else None
    if not reasons:
        digest = hash_source_tree(snapshot)
        reasons = static_guard_tree(snapshot, allow_cmake=spec['allow_native_build'],
                                    forbid_native_target=forbid_target, forbid_compute_delegation=forbid_compute)
    checked = not reasons
    build, artifact, rows = None, None, []
    source = native_source_dir(snapshot) if checked and spec['allow_native_build'] else None
    if checked and spec['allow_native_build'] and (spec['require_native_kernel'] or source is not None):
        build = build_native_extension(source or snapshot, backend='ascend', target_name=spec.get('native_target_name', 'kanon_op'),
                                       soc_version=spec.get('soc_version'), cann_root=spec.get('cann_root'), timeout=remaining())
        if build['ok']:
            artifact = Path(build['so_path'])
        else:
            reasons.append('native build failed')
    if not reasons:
        runtime = load_torch_runtime(device)
        fn = resolve_aten_callable(operator, runtime)
        fp32_oracle = _oracle(fn, runtime, operator)
        def _lazy_case(sig):
            def _build():
                inputs_spec = _input_spec(kernel, sig, spec['cutpoints'])
                built = synthesize_aten_case_inputs(inputs_spec, operator, spec['cutpoints'], secrets.randbits(63),
                                                    runtime=runtime, device=device)
                built.update(case_name=sig['sig_id'], tolerance=_tolerance(operator, sig))
                if operator in ('aten.sort.default', 'aten.sort.stable'):
                    kw = built.get('kwargs') or {}
                    args = built.get('args') or ()
                    is_stable = bool(kw.get('stable', False)) if operator == 'aten.sort.stable' else False
                    if not is_stable:
                        dim = kw['dim'] if 'dim' in kw else (args[1] if len(args) > 1 and type(args[1]) is int else -1)
                        built['unstable_sort'] = True
                        built['unstable_sort_dim'] = dim
                if device == 'cpu':
                    built['baseline_us'] = sig['mean_us']
                precise = (_parts(operator)[1] not in EXACT_VALUE_OPS and any(
                    t['dtype'].removeprefix('torch.') in ('float16', 'bfloat16') for t in sig['in_tensors']))
                built['oracle'] = fp32_oracle if precise else None
                return built
            return {'case_name': sig['sig_id'], 'materialize': _build, 'check_stride': _parts(operator)[1] == 'contiguous'}

        prepared_cases = [_lazy_case(c) for c in signatures]
        if public_mode in ('public_check', 'public_check_batch', 'public_qualify'):
            # One primary and one alternate input, with the same isolation and runtime checks.
            schedule = dict(warmup=0, iters=2, replicates=1)
        elif (public_mode in ('public_baseline', 'public_sweep') and device != 'cpu'
              and spec.get('timing_method') not in ascend_sampling.BALANCED_METHODS):
            schedule = dict(warmup=1, iters=1 if public_mode == 'public_baseline' else 3,
                            replicates=1, timing_method=spec.get('timing_method'))
        else:
            schedule = dict(timing_method=spec.get('timing_method'))
        raw_rows = run_isolated_cases(prepared_cases, runtime=runtime, candidate_dir=snapshot,
                                      entrypoint=spec['entrypoint'], reference=fn, device=device,
                                      timeout=remaining(), overall_deadline=deadline, build_artifact=artifact,
                                      reference_entrypoint=f'native:{operator}', forbid_native_target=forbid_target,
                                      forbid_compute_delegation=forbid_compute,
                                      public_mode=public_mode, **schedule)
        for c, row in zip(signatures, raw_rows, strict=True):
            if row.setdefault('case_name', c['sig_id']) != c['sig_id']:
                raise EvalError('worker returned a different signature')
            language = row.setdefault('detected_language', 'unknown')
            verified = row.setdefault('runtime_verified', False)
            if row.get('status') == 'unsupported':
                row.setdefault('executed', False)
                row.setdefault('stage', 'inputs')
            if (spec['require_native_kernel'] and not (verified and language in ('ascendc', 'hybrid')
                                                       and row.get('built_artifact_loaded') is True)
                    or device != 'cpu' and not (language in allowed or language == 'hybrid' and
                                                 {'ascendc', 'triton-ascend'} <= allowed)):
                row['passed'] = False
            if public_mode:
                detail = row.get('diagnostic') or row.get('error')
            else:
                # The worker's message and logs can encode hidden inputs, even
                # for an unsupported case. Only judge-selected labels may leave.
                row.pop('diagnostic', None)
                if row.pop('error', None) or row.get('error_class'):
                    row['passed'] = False
                if not isinstance(row.get('error_class'), str) or row['error_class'] not in FORMAL_ERROR_CLASSES:
                    row.pop('error_class', None)
                detail = row.pop('formal_error_summary', None) or row.get('error_class')
            row['diagnostics'] = {key: row[key] for key in ('detected_language', 'runtime_verified', 'stage',
                                  'built_artifact_loaded', 'error_class', 'match_ratio', 'max_abs_diff', 'max_rel_diff', 'timing_method',
                                  'repeat', 'replicates') if key in row}
            if not row['passed']:
                row['diagnostics']['error_message_redacted'] = (
                    detail or 'worker, accuracy or runtime evidence check failed')
            row['weight'] = _weight(c)
            rows.append(row)
    else:
        reason_text = '; '.join(reasons)
        stage = 'native_build' if build is not None and not build['ok'] else 'static_guard'
        diag = {'error_message_redacted': reason_text, 'stage': stage, 'detected_language': 'unknown',
                'runtime_verified': False}
        if build is not None and build.get('compiler_diagnostic'):
            diag['compiler_diagnostic'] = build['compiler_diagnostic']
        for c in signatures:
            rows.append(dict(case_name=c['sig_id'], passed=False, executed=False,
                             detected_language='unknown', runtime_verified=False, stage=stage,
                             diagnostics=dict(diag),
                             weight=_weight(c)))
    if public_mode:
        report = _public_report(public_mode, digest, signatures, rows, reasons, device, spec.get('timing_method'))
        if public_mode == 'public_check_batch':
            report['evaluator_manifest_sha256'] = manifest.digest()
        if report_path:
            atomic_write_json(Path(report_path), report)
        return report
    harmonic, geometric = weighted_harmonic_speedup(rows), geometric_mean_speedup(rows)
    public_build = None
    if build is not None:
        public_build = {k: build[k] for k in ('ok', 'cache_hit', 'so_sha256', 'compile_ms', 'has_ascend_kernel',
                                              'has_cuda_kernel') if k in build}
        public_build.update(built=build['ok'], backend=build.get('backend', 'ascend'),
                            soc_version=build.get('soc_version', spec.get('soc_version')))
        for key, value in (('cache_key', build.get('cache_key')),
                            ('sha256', build.get('sha256') or build.get('so_sha256'))):
            if isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{64}', value):
                public_build[key] = value
        if build.get('compiler_diagnostic'):
            public_build.update(sanitize_diagnostics({'compiler_diagnostic': build['compiler_diagnostic']}))
    raw = dict(cases=rows, complete=not reasons and harmonic is not None, static_checked=checked, device_enabled=device != 'cpu',
               isolated_judge=True, isolation_mode=next((r['isolation_mode'] for r in rows if r.get('isolation_mode')), None),
               require_native_kernel=spec['require_native_kernel'], native_build=public_build, score=harmonic)
    report = normalize_eval_report(raw, candidate_sha256=digest, manifest=manifest)
    signatures_by_name = {c['sig_id']: c for c in signatures}
    raw_by_name = {r['case_name']: r for r in rows}
    for row in report['cases']:
        name = row['case_name']
        signature = signatures_by_name[name]
        row['manifest_mean_us'] = signature['mean_us']
        result = raw_by_name.get(name, {})
        row.update({key: result[key] for key in ('runtime_verified', 'timing_method', 'timing_mode', 'graph_replay_steps',
                                                   'effective_graph_replay_steps', 'state_replay_mode') if key in result})
        row.update(ascend_timing.samples(result, signature))
        if 'built_artifact_loaded' in result:
            row['built_artifact_loaded'] = result['built_artifact_loaded']
        if result.get('alternate_inputs_unchanged'):
            row['alternate_inputs_unchanged'] = True
        if result.get('status') == 'unsupported':
            row.update(status='unsupported', error=result['diagnostics'].get('error_message_redacted', 'unsupported case'))
    languages = sorted({r['detected_language'] for r in rows if r['detected_language'] not in (None, '', 'unknown')})
    verified = sum(r['runtime_verified'] is True for r in rows)
    report.update(schema=manifest.schema, weighted_harmonic_speedup=report['score'],
                  geometric_mean_speedup=geometric if report['complete'] else None,
                  runtime_verified=bool(rows) and verified == len(rows), runtime_verified_cases=verified,
                  observed_languages=languages, detected_language=languages[0] if len(languages) == 1 else 'unknown')
    if public_build is not None:
        report['native_build'] = public_build
    if reasons:
        report['error'] = '; '.join(reasons)
        diag_top = {'error_message_redacted': report['error']}
        if build is not None and build.get('compiler_diagnostic'):
            diag_top['compiler_diagnostic'] = build['compiler_diagnostic']
        report['diagnostics'] = sanitize_diagnostics(diag_top)
    dest = Path(report_path) if report_path else Path(reports_dir) / 'report.json' if reports_dir else None
    if dest is not None:
        atomic_write_json(dest, report)
    return report


def _public_report(mode: str, digest: str, signatures: list[dict[str, Any]], rows: list[dict[str, Any]],
                   reasons: list[str], device: str, timing_method: str | None) -> dict[str, Any]:
    if mode == 'public_baseline':
        cases = []
        for sig, row in zip(signatures, rows, strict=True):
            baseline = row.get('baseline_us') or (sig['mean_us'] if device == 'cpu' else row.get('candidate_us'))
            cases.append(dict(case_name=sig['sig_id'], baseline_us=baseline, passed=bool(row['passed'])))
        return dict(schema_version=1, kind=mode, timing_method='cpu_manifest' if device == 'cpu' else timing_method,
                    cases=cases)
    cases = [dict(case_name=r['case_name'], passed=r['passed'] is True, diagnostics=sanitize_diagnostics(r['diagnostics']))
             for r in rows]
    if mode in ('public_check', 'public_check_batch'):
        allowed = ('stage', 'match_ratio', 'max_abs_diff', 'max_rel_diff', 'runtime_verified',
                   'compiler_diagnostic', 'error_class', 'error_message_redacted')
        for case in cases:
            case['diagnostics'] = {k: v for k, v in case['diagnostics'].items() if k in allowed}
        if mode == 'public_check':
            case, = cases
            return dict(schema_version=1, kind=mode, candidate_sha256=digest, **case)
    passed = sum(c['passed'] for c in cases)
    all_ok = len(cases) > 0 and passed == len(cases)
    if mode != 'public_check_batch' and reasons:
        all_ok = False
    report = dict(schema_version=1, kind=mode, candidate_sha256=digest, all_passed=all_ok, cases=cases)
    if mode in ('public_qualify', 'public_check_batch'):
        report.update(passed_cases=passed, total_cases=len(cases))
    else:
        for case, row in zip(cases, rows, strict=True):
            case.update({k: row[k] for k in ('weight', 'baseline_us', 'candidate_us', 'speedup') if k in row})
        report.update(timing_method=timing_method, score=weighted_harmonic_speedup(rows) if all_ok else None)
        report['all_passed'] = report['score'] is not None
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('candidate', 'spec', 'device', 'report'):
        parser.add_argument('--' + flag, required=True)
    parser.add_argument('--timeout', type=float, default=300.0)
    parser.add_argument('--check-public')
    parser.add_argument('--qualify-public', action='store_true')
    parser.add_argument('--sweep-public')
    parser.add_argument('--baseline-public', action='store_true')
    cli = parser.parse_args()
    evaluate(cli.candidate, cli.spec, device=cli.device, report_path=cli.report, timeout=cli.timeout,
             check_public=cli.check_public, qualify_public=cli.qualify_public,
             sweep_public=cli.sweep_public, baseline_public=cli.baseline_public)
