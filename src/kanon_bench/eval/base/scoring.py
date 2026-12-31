"""Case scores. Missing evidence and an actual numerical zero are distinct."""
from collections.abc import Mapping, Sequence
import math
from typing import Any

from kanon_bench.common.io import require_finite_number
from kanon_bench.common.scoring import harmonic_speedup


def _positive(value, name):
    value = require_finite_number(value, name)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def _speeds(rows):
    if not rows or not all(row.get('passed') is True for row in rows):
        raise ValueError('incomplete case coverage')
    return [_positive(row.get('speedup'), 'speedup') for row in rows]


def weighted_harmonic_speedup(rows: Sequence[Mapping[str, Any]]) -> float | None:
    try:
        speeds = _speeds(rows)
        weights = [r['weight'] if 'weight' in r else _positive(r.get('baseline_us'), 'baseline_us') for r in rows]
        return harmonic_speedup(speeds, weights)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def geometric_mean_speedup(rows: Sequence[Mapping[str, Any]]) -> float | None:
    try:
        speeds = _speeds(rows)
        return math.exp(math.fsum(math.log(s) for s in speeds) / len(speeds))
    except (ValueError, OverflowError):
        return None


def hap_case_score(baseline_us: float, candidate_us: float, hardware_us: float) -> float:
    b, c, h = (_positive(v, k) for k, v in (('baseline_us', baseline_us), ('candidate_us', candidate_us),
                                             ('hardware_us', hardware_us)))
    if c < h:
        return min(h / c, 3.0)
    gap = b - h
    return 1.0 / (1.0 + (c - h) / gap) if gap > 0 else h / c


def hap_rollup(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = []
    for case in cases:
        try:
            score = (hap_case_score(case.get('baseline_us'), case.get('candidate_us'), case.get('hardware_us'))
                     if case.get('passed') is True else None)
        except ValueError:
            score = None
        scores.append(score)
    passed = sum(s is not None for s in scores)
    return {'case_scores': scores, 'passed_cases': passed, 'total_cases': len(scores),
            'score': math.fsum(scores) / passed if scores and passed == len(scores) else None}
