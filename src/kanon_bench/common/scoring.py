"""Time-weighted harmonic speedup shared by the evaluator and its receipt reader."""
from collections.abc import Mapping
from typing import Any
import math

from .io import canonical_json_bytes, require_finite_number


PROFILE_DIGEST_MAX_BYTES = 12288


def limit_profile_digest(digest, max_bytes=PROFILE_DIGEST_MAX_BYTES):
    """Fit optional case detail around the final aggregate and evidence bindings."""
    if len(canonical_json_bytes(digest)) <= max_bytes:
        return digest
    rows = digest.get('cases', [])
    for row in reversed(rows):
        while row.get('top_kernels') and len(canonical_json_bytes(digest)) > max_bytes:
            row['top_kernels'].pop()
    for row in reversed(rows):
        if len(canonical_json_bytes(digest)) <= max_bytes:
            return digest
        row.pop('ncu_error', None)
        if row.get('error'):
            row['error'] = row['error'][:96]
    if len(canonical_json_bytes(digest)) > max_bytes:
        digest.get('aggregate', {}).pop('summary_text', None)
    while rows and len(canonical_json_bytes(digest)) > max_bytes:
        rows.pop()
    if len(canonical_json_bytes(digest)) > max_bytes:
        raise ValueError('profile metadata exceeds the digest size limit')
    return digest


def harmonic_speedup(speeds, weights):
    active = []
    for speed, weight in zip(speeds, weights, strict=True):
        speed = require_finite_number(speed, 'speedup')
        weight = require_finite_number(weight, 'weight')
        if speed <= 0 or weight < 0:
            raise ValueError('invalid harmonic speedup or weight')
        if weight:
            active.append((speed, weight))
    if not active:
        raise ValueError('no positive case weight')

    def logsumexp(values):
        peak = max(values)
        return peak + math.log(math.fsum(math.exp(value - peak) for value in values))

    log_num = logsumexp([math.log(w) for _, w in active])
    log_den = logsumexp([math.log(w) - math.log(s) for s, w in active])
    log_score = log_num - log_den
    # Clamp at the actual extrema before exponentiating, including near float limits.
    low = min(s for s, _ in active)
    high = max(s for s, _ in active)
    if log_score <= math.log(low):
        return low
    if log_score >= math.log(high):
        return high
    return math.exp(log_score)


def effective_case_weights(cases, *, weight_policy: str,
                           baseline_us_by_name: Mapping[str, float] | None = None) -> dict[str, float] | None:
    """Resolve the objective's weights, without guessing missing measurement costs."""
    if weight_policy == 'none':
        return None
    if weight_policy not in ('explicit', 'baseline_time'):
        raise ValueError('invalid weight policy')
    weights = {}
    for case in cases:
        name = case.get('name', case.get('case_name'))
        if not isinstance(name, str) or not name or name in weights:
            raise ValueError('expected unique case names')
        if weight_policy == 'explicit':
            value = require_finite_number(case.get('weight'), 'weight')
            if value < 0:
                raise ValueError('negative weight')
        else:
            try:
                value = require_finite_number((baseline_us_by_name or {}).get(name), 'baseline time')
            except ValueError:
                return None
            if value <= 0:
                return None
        weights[name] = value
    return weights


def public_cost_shares(cases, *, weight_policy: str, baseline_us_by_name=None,
                       candidate_us_by_name=None) -> dict[str, Any]:
    """Normalize baseline weights or candidate costs (weight / speedup) over visible cases."""
    weights = effective_case_weights(cases, weight_policy=weight_policy, baseline_us_by_name=baseline_us_by_name)
    result = dict(scope='public_subset', weights=weights, shares={}, known=False)
    if not weights or not any(weights.values()):
        return result
    log_costs = {}
    for name, weight in weights.items():
        if not weight:
            continue
        cost = math.log(weight)
        if candidate_us_by_name is not None:
            try:
                baseline = require_finite_number((baseline_us_by_name or {}).get(name), 'baseline time')
                candidate = require_finite_number(candidate_us_by_name.get(name), 'candidate time')
            except ValueError:
                return result
            if baseline <= 0 or candidate <= 0:
                return result
            cost += math.log(candidate) - math.log(baseline)
        log_costs[name] = cost
    peak = max(log_costs.values())
    costs = {name: math.exp(value - peak) for name, value in log_costs.items()}
    total = math.fsum(costs.values())
    return dict(result, known=True, shares={name: costs.get(name, 0.) / total for name in weights})
