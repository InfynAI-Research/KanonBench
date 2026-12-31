"""Deterministic out-of-distribution generalization shape generator for correctness checks."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any


def _contiguous_strides(shape: list[int]) -> list[int]:
    if not shape:
        return []
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * max(1, shape[i + 1])
    return strides


def _scale_dim(dim: int, mode: str) -> int:
    if dim <= 1:
        return dim
    if mode == 'odd_tail':
        # Force a non-power-of-2, non-32-aligned tail while keeping memory bounded
        candidate = max(3, min(dim, 4096) - 1)
        return candidate if candidate % 2 == 1 else max(3, candidate - 1)
    if mode == 'small_edge':
        return min(dim, 17)
    return dim


def _transform_case(case: dict[str, Any], *, operator: str, mode: str) -> dict[str, Any] | None:
    """Derive a safe, schema-consistent generalization case by adjusting leading/batch axes."""
    # Only mutate operators whose input/output batch or elementwise shapes scale cleanly together.
    # Complex shape-coupled ops (conv1d, linear, bmm, matmul, sdpa, grouped_mm, einsum, cat, index, pad, gather, scatter)
    # require operator-specific constraints; for those we vary only batch dim 0 when shared identically.
    ins = case.get('in_tensors') or []
    outs = case.get('out_tensors') or []
    if not ins or not outs:
        return None
    if any(not t.get('contiguous', True) for t in ins):
        return None
    if case.get('scalars'):
        # Avoid breaking explicit dimension/padding/index scalars on shape-coupled ops
        op_name = operator.split('.')[1]
        if op_name in ('cat', 'pad', 'gather', 'scatter_', 'repeat_interleave', 'index', 'conv1d',
                       'einsum', 'linalg_solve_triangular', '_grouped_mm', 'scaled_dot_product_attention'):
            return None

    # Check if all non-scalar inputs and outputs share the same leading dimension > 1
    first_shape = ins[0].get('shape') or []
    if not first_shape:
        return None

    all_same_shape = all(t.get('shape') == first_shape for t in ins + outs)
    cloned = deepcopy(case)
    if all_same_shape:
        new_shape = list(first_shape)
        # Perturb the innermost dimension for tail-alignment coverage
        new_shape[-1] = _scale_dim(new_shape[-1], mode)
        if new_shape == first_shape:
            return None
        new_stride = _contiguous_strides(new_shape)
        for t in cloned['in_tensors'] + cloned['out_tensors']:
            t['shape'] = list(new_shape)
            t['stride'] = list(new_stride)
            t['contiguous'] = True
    else:
        lead = first_shape[0]
        if lead <= 1 or not all((t.get('shape') or [None])[0] == lead for t in ins + outs):
            return None
        new_lead = _scale_dim(lead, mode)
        if new_lead == lead:
            return None
        for t in cloned['in_tensors'] + cloned['out_tensors']:
            sh = list(t['shape'])
            sh[0] = new_lead
            t['shape'] = sh
            t['stride'] = _contiguous_strides(sh)
            t['contiguous'] = True

    tag = hashlib.sha256(f"{operator}:{case['sig_id']}:{mode}".encode()).hexdigest()[:16]
    cloned['sig_id'] = f'gen_{mode}_{tag}'
    cloned['golden_role'] = f'Generalization ({mode})'
    cloned['time_pct'] = 0.0
    cloned['cluster_time_pct'] = 0.0
    cloned['mean_us'] = max(1.0, float(case.get('mean_us', 1.0)))
    return cloned


def derive_generalization_cases(kernel_entry: dict[str, Any], *, max_cases: int = 3) -> list[dict[str, Any]]:
    """Deterministically derive up to ``max_cases`` unseen shape variants for correctness checking."""
    operator = kernel_entry['operator']
    golden = kernel_entry.get('golden_cases') or []
    derived: list[dict[str, Any]] = []
    seen_shapes: set[tuple[tuple[int, ...], ...]] = {
        tuple(tuple(t['shape']) for t in c.get('in_tensors', [])) for c in golden
    }
    for mode in ('odd_tail', 'small_edge'):
        for c in golden:
            if len(derived) >= max_cases:
                return derived
            # Avoid oversized memory allocations during quick generalization checks
            elems = sum(math.prod(t['shape']) for t in c.get('in_tensors', []) if t.get('shape'))
            if elems > 64_000_000:
                continue
            cand = _transform_case(c, operator=operator, mode=mode)
            if cand is None:
                continue
            sig = tuple(tuple(t['shape']) for t in cand['in_tensors'])
            if sig in seen_shapes:
                continue
            seen_shapes.add(sig)
            derived.append(cand)
    return derived
