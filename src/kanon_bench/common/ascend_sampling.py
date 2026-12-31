"""Frozen per-input sampling rules shared by the Ascend judge and receipt reader."""
from collections.abc import Sequence
import math
from statistics import median

from .errors import EvalError
from .schemas import (ASCEND_ADAPTIVE_MSPTI, ASCEND_ADAPTIVE_PROFILER,
                      ASCEND_BALANCED_MSPTI, ASCEND_BALANCED_PROFILER)

ADAPTIVE_METHODS = (ASCEND_ADAPTIVE_PROFILER, ASCEND_ADAPTIVE_MSPTI)
BALANCED_METHODS = (ASCEND_BALANCED_PROFILER, ASCEND_BALANCED_MSPTI)
DYNAMIC_METHODS = ADAPTIVE_METHODS + BALANCED_METHODS
BALANCED_BLOCK_ORDERS = ('ABBA', 'BAAB')
FIXED_ITERS = 5
FIXED_REPLICATES = 1

# Exclusive upper bound in microseconds, warmups (including pilot), formal calls.
_BANDS = ((10, 10, 51), (100, 5, 31), (1_000, 5, 15), (10_000, 3, 9),
          (100_000, 2, 5), (1_000_000, 1, 5), (math.inf, 1, 3))

# Exclusive upper bound in microseconds, extra warmups and samples per block.
_BALANCED_BANDS = ((500, 64, 50), (2_000, 8, 25), (10_000, 3, 10),
                   (100_000, 1, 5), (1_000_000, 1, 3), (math.inf, 0, 2))


def schedule(baseline_pilot_us, candidate_pilot_us):
    for value in (baseline_pilot_us, candidate_pilot_us):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('invalid Ascend pilot')
    slower = max(baseline_pilot_us, candidate_pilot_us)
    return next((warmup, count) for limit, warmup, count in _BANDS if slower < limit)


def relative_mad(values):
    center = median(values)
    return median(abs(value - center) for value in values) / center


def extension(baseline, candidate):
    """One bounded, counterbalanced second batch. Never branch on speedup."""
    if max(relative_mad(baseline), relative_mad(candidate)) >= 0.02:
        return len(baseline) - 1
    return 0


def evidence(baseline_pilot_us, candidate_pilot_us, baseline, candidate):
    warmup, initial = schedule(baseline_pilot_us, candidate_pilot_us)
    if len(baseline) != len(candidate) or len(baseline) < initial:
        raise ValueError('incomplete adaptive samples')
    extra = extension(baseline[:initial], candidate[:initial])
    if len(baseline) != initial + extra:
        raise ValueError('adaptive sample count differs from the frozen rule')
    left, right = relative_mad(baseline), relative_mad(candidate)
    noise = max(left, right)
    return dict(baseline_pilot_us=baseline_pilot_us, candidate_pilot_us=candidate_pilot_us,
                warmups_per_side=warmup, initial_samples_per_side=initial,
                additional_samples_per_side=extra, samples_per_side=initial + extra,
                baseline_rmad=left, candidate_rmad=right,
                sampling_status='noisy' if noise >= 0.05 else 'variable' if noise >= 0.02 else 'stable')


def verify(row):
    """Recompute the sampling decision from public evidence before accepting a receipt."""
    reported = row.get('sampling')
    if not isinstance(reported, dict):
        raise ValueError('missing adaptive sampling evidence')
    expected = evidence(reported.get('baseline_pilot_us'), reported.get('candidate_pilot_us'),
                        row['baseline_samples_us'], row['candidate_samples_us'])
    if reported != expected or any(type(reported[k]) is not type(v) for k, v in expected.items()):
        raise ValueError('inconsistent adaptive sampling evidence')
    return expected


def _positive_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def balanced_schedule(baseline_pilot_us, candidate_pilot_us) -> tuple[int, int]:
    if not _positive_number(baseline_pilot_us) or not _positive_number(candidate_pilot_us):
        raise ValueError('invalid Ascend pilot')
    slower = max(baseline_pilot_us, candidate_pilot_us)
    return next((warmup, count) for limit, warmup, count in _BALANCED_BANDS if slower < limit)


def _block_drift(values, count) -> float:
    if count < 1 or len(values) != 2 * count:
        return 0.0
    first = median(values[:count])
    second = median(values[count:])
    low = min(first, second)
    return abs(second - first) / low if low > 0 else 0.0


def balanced_evidence(baseline_pilot_us, candidate_pilot_us, baseline, candidate, *, block_order):
    if type(block_order) is not str or block_order not in BALANCED_BLOCK_ORDERS:
        raise ValueError('invalid balanced block order')
    warmup, count = balanced_schedule(baseline_pilot_us, candidate_pilot_us)
    for side in (baseline, candidate):
        if not isinstance(side, Sequence) or len(side) != 2 * count or not all(map(_positive_number, side)):
            raise ValueError('balanced sample count differs from the frozen rule')
    left, right = relative_mad(baseline), relative_mad(candidate)
    drift = max(_block_drift(baseline, count), _block_drift(candidate, count))
    noise = max(left, right, drift)
    return dict(baseline_pilot_us=baseline_pilot_us, candidate_pilot_us=candidate_pilot_us,
                block_order=block_order, warmups_per_block=warmup, samples_per_block=count,
                samples_per_side=2 * count, baseline_rmad=left, candidate_rmad=right,
                sampling_status='noisy' if noise >= 0.05 else 'variable' if noise >= 0.02 else 'stable')


def verify_balanced(row):
    reported = row.get('sampling')
    if not isinstance(reported, dict):
        raise ValueError('missing balanced sampling evidence')
    expected = balanced_evidence(reported.get('baseline_pilot_us'), reported.get('candidate_pilot_us'),
                                 row['baseline_samples_us'], row['candidate_samples_us'],
                                 block_order=reported.get('block_order'))
    if reported != expected or any(type(reported[k]) is not type(v) for k, v in expected.items()):
        raise ValueError('inconsistent balanced sampling evidence')
    return expected


def fixed_count(case):
    iters, replicates = case.get('iters', FIXED_ITERS), case.get('replicates', FIXED_REPLICATES)
    if type(iters) is not int or iters < 1 or type(replicates) is not int or not 1 <= replicates <= 10:
        raise EvalError('invalid fixed sample schedule')
    return iters * replicates


def sample_summary(row, method, baseline_us, candidate_us, speedup, fixed_samples):
    """Verify a judge trace before private samples are dropped or public samples are summarized."""
    summary = {}
    for side, elapsed in (('baseline', baseline_us), ('candidate', candidate_us)):
        values = row.get(side + '_samples_us')
        if (not isinstance(values, list) or not values
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)
                or median(values) != elapsed):
            raise EvalError('invalid paired kernel timing samples or median')
        summary[side + '_min_us'] = min(values)
        summary[side + '_max_us'] = max(values)
    if len(row['baseline_samples_us']) != len(row['candidate_samples_us']):
        raise EvalError('unpaired kernel timing samples')
    summary['samples_per_side'] = len(row['baseline_samples_us'])
    if method in ADAPTIVE_METHODS:
        try:
            summary.update(verify(row))
        except (ValueError, OverflowError) as exc:
            raise EvalError('invalid adaptive sampling evidence') from exc
    elif method in BALANCED_METHODS:
        try:
            summary.update(verify_balanced(row))
        except (ValueError, OverflowError) as exc:
            raise EvalError('invalid balanced sampling evidence') from exc
    elif fixed_samples is not None and summary['samples_per_side'] != fixed_samples:
        raise EvalError('fixed kernel sample count differs from the frozen task')
    if speedup is None or not math.isclose(baseline_us / candidate_us, speedup, rel_tol=1e-12):
        raise EvalError('speedup differs from paired kernel medians')
    return summary
