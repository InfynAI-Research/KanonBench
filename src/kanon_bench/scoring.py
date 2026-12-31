"""Four-dimension KanonBench scoring and leaderboard aggregation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

from kanon_bench.catalog import STRATA, canonical_chip, load_manifest, load_subsets, subset_operators
from kanon_bench.common.errors import ContractError

FAST_THRESHOLDS = (1.0, 1.2, 1.5, 2.0)
PATHOLOGICAL_CAP = 50.0
GEOMEAN_CAP = 10.0


def _geomean(values: Sequence[float]) -> float | None:
    pos = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
    if not pos:
        return None
    return math.exp(math.fsum(math.log(v) for v in pos) / len(pos))


def _weighted_harmonic(speeds: Sequence[float], weights: Sequence[float]) -> float | None:
    pairs = [
        (s, w) for s, w in zip(speeds, weights, strict=True)
        if isinstance(s, (int, float)) and math.isfinite(s) and s > 0
        and isinstance(w, (int, float)) and math.isfinite(w) and w > 0
    ]
    if not pairs:
        return None
    total_w = math.fsum(w for _, w in pairs)
    denom = math.fsum(w / s for s, w in pairs)
    return total_w / denom if denom > 0 else None


def summarize_chip_results(
    chip: str,
    records: Mapping[str, Mapping[str, Any]],
    *,
    subset: str = 'full',
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute the 4-dimension KanonBench summary for one chip.

    ``records`` maps operator name -> dict with at least ``passed`` (bool) and
    ``median_speedup`` (or ``speedup`` / ``score``) when passed.
    """
    key = canonical_chip(chip)
    manifest = load_manifest(key, base_dir)
    allowed = subset_operators(key, subset, base_dir)

    entries = [k for k in manifest['kernels'] if allowed is None or k['operator'] in allowed]
    total_ops = len(entries)
    total_weight = math.fsum(float(k['global_time_pct']) for k in entries)

    per_op: list[dict[str, Any]] = []
    passed_speeds: list[float] = []
    passed_clamped: list[float] = []
    passed_capped: list[float] = []
    passed_weights: list[float] = []
    robust_speeds: list[float] = []
    robust_clamped: list[float] = []
    robust_weights: list[float] = []
    by_stratum: dict[str, dict[str, list[float] | int]] = {
        s: {'total': 0, 'passed': 0, 'speeds': [], 'clamped': [], 'capped': [], 'weights': []}
        for s in STRATA
    }
    by_regime: dict[str, dict[str, list[float] | int]] = {
        'compute_or_bw_bound': {'total': 0, 'passed': 0, 'speeds': [], 'clamped': []},
        'launch_bound_micro': {'total': 0, 'passed': 0, 'speeds': [], 'clamped': []},
    }

    for k in entries:
        op = k['operator']
        w = float(k['global_time_pct'])
        st = str(k['stratum'])
        reg = str(k.get('regime', 'compute_or_bw_bound'))
        by_stratum[st]['total'] += 1
        by_regime.setdefault(reg, {'total': 0, 'passed': 0, 'speeds': [], 'clamped': []})['total'] += 1

        rec = records.get(op) or {}
        if rec.get('chip', key) != key or rec.get('operator', op) != op:
            raise ContractError(f'Receipt does not match {key}/{op}')
        score = rec.get('median_speedup')
        if score is None:
            score = rec.get('speedup')
        if score is None:
            score = rec.get('score')
        passed = bool(rec.get('passed', False)) and isinstance(score, (int, float)) and math.isfinite(score) and score > 0
        row = {
            'operator': op,
            'stratum': st,
            'category': k.get('category', ''),
            'regime': reg,
            'median_case_us': k.get('median_case_us'),
            'global_time_pct': w,
            'passed': passed,
            'speedup': float(score) if passed else None,
            'trials': rec.get('trials'),
            'spread_pct': rec.get('spread_pct'),
            'timing_method': rec.get('timing_method'),
            'attestation': rec.get('attestation'),
            'candidate_sha256': rec.get('candidate_sha256'),
        }
        per_op.append(row)
        if not passed:
            continue
        s = float(score)
        cs = max(s, 1.0)
        cap_s = min(s, GEOMEAN_CAP)
        passed_speeds.append(s)
        passed_clamped.append(cs)
        passed_capped.append(cap_s)
        passed_weights.append(w)
        if s <= PATHOLOGICAL_CAP:
            robust_speeds.append(s)
            robust_clamped.append(cs)
            robust_weights.append(w)

        bs = by_stratum[st]
        bs['passed'] += 1
        bs['speeds'].append(s)
        bs['clamped'].append(cs)
        bs['capped'].append(cap_s)
        bs['weights'].append(w)

        br = by_regime[reg]
        br['passed'] += 1
        br['speeds'].append(s)
        br['clamped'].append(cs)

    passed_count = len(passed_speeds)
    covered_weight = math.fsum(passed_weights)
    fast_p = {
        f'fast_{t:.1f}': {
            'count': sum(1 for s in passed_speeds if s >= t),
            'rate': (sum(1 for s in passed_speeds if s >= t) / total_ops) if total_ops else 0.0,
        }
        for t in FAST_THRESHOLDS
    }

    stratum_metrics = {}
    for st in STRATA:
        bs = by_stratum[st]
        sp = bs['speeds']
        stratum_metrics[st] = {
            'total': bs['total'],
            'passed': bs['passed'],
            'ge_1x': sum(1 for s in sp if s >= 1.0),
            'geomean': _geomean(sp),
            'capped_10x_geomean': _geomean(bs['capped']),
            'clamped_geomean': _geomean(bs['clamped']),
            'weighted_harmonic': _weighted_harmonic(sp, bs['weights']),
        }

    regime_metrics = {}
    for reg, br in by_regime.items():
        sp = br['speeds']
        regime_metrics[reg] = {
            'total': br['total'],
            'passed': br['passed'],
            'ge_1x': sum(1 for s in sp if s >= 1.0),
            'geomean': _geomean(sp),
            'clamped_geomean': _geomean(br['clamped']),
        }

    return {
        'schema_version': 1,
        'chip': key,
        'chip_label': manifest['hardware_label'],
        'suite_id': manifest['suite_id'],
        'subset': subset,
        'total_operators': total_ops,
        'passed_operators': passed_count,
        'pass_rate': (passed_count / total_ops) if total_ops else 0.0,
        'total_weight_pct': round(total_weight, 4),
        'covered_weight_pct': round(covered_weight, 4),
        'fast_p': fast_p,
        'geomean': _geomean(passed_speeds),
        'capped_10x_geomean': _geomean(passed_capped),
        'clamped_geomean': _geomean(passed_clamped),
        'weighted_harmonic': _weighted_harmonic(passed_speeds, passed_weights),
        'clamped_weighted_harmonic': _weighted_harmonic(passed_clamped, passed_weights),
        'robust_weighted_harmonic_excl_50x': _weighted_harmonic(robust_speeds, robust_weights),
        'robust_clamped_weighted_harmonic_excl_50x': _weighted_harmonic(robust_clamped, robust_weights),
        'by_stratum': stratum_metrics,
        'by_regime': regime_metrics,
        'operators': per_op,
    }


def summarize_cross_chip(
    chip_summaries: Mapping[str, Mapping[str, Any]],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare multiple chips strictly on Core-42 shared operators."""
    core_ops = load_subsets(base_dir)['subsets']['core']['operators']
    chips = sorted(chip_summaries)
    per_chip: dict[str, Any] = {}
    all_chips_ge_1x = 0
    all_chips_passed = 0

    op_maps = {
        c: {row['operator']: row for row in chip_summaries[c].get('operators', [])}
        for c in chips
    }
    for op in core_ops:
        rows = [op_maps[c].get(op) for c in chips]
        if all(r and r.get('passed') for r in rows):
            all_chips_passed += 1
            if all((r.get('speedup') or 0.0) >= 1.0 for r in rows):
                all_chips_ge_1x += 1

    for c in chips:
        rows = [op_maps[c][op] for op in core_ops if op in op_maps[c]]
        sp = [r['speedup'] for r in rows if r.get('passed') and r.get('speedup')]
        per_chip[c] = {
            'core_passed': len(sp),
            'core_total': len(core_ops),
            'core_ge_1x': sum(1 for s in sp if s >= 1.0),
            'core_geomean': _geomean(sp),
            'core_capped_10x_geomean': _geomean([min(s, GEOMEAN_CAP) for s in sp]),
        }

    return {
        'schema_version': 1,
        'core_total': len(core_ops),
        'chips': chips,
        'all_chips_passed': all_chips_passed,
        'all_chips_ge_1x': all_chips_ge_1x,
        'per_chip': per_chip,
    }


def _fmt_x(val: float | None) -> str:
    return f'{val:.4f}×' if isinstance(val, (int, float)) and math.isfinite(val) else '—'


def _fmt_pct(val: float | None) -> str:
    return f'{val * 100:.1f}%' if isinstance(val, (int, float)) and math.isfinite(val) else '—'


def format_markdown(summary: Mapping[str, Any], *, include_operators: bool = True) -> str:
    lines = [
        f"## {summary['chip']} (`{summary['suite_id']}` / `{summary['subset']}`)",
        '',
        '| Metric | Value |',
        '|---|---:|',
        f"| Pass Rate | {summary['passed_operators']} / {summary['total_operators']} ({_fmt_pct(summary['pass_rate'])}) |",
        f"| `fast_1.0` (`≥ 1.0×`) | {summary['fast_p']['fast_1.0']['count']} / {summary['total_operators']} ({_fmt_pct(summary['fast_p']['fast_1.0']['rate'])}) |",
        f"| `fast_1.2` (`≥ 1.2×`) | {summary['fast_p']['fast_1.2']['count']} / {summary['total_operators']} ({_fmt_pct(summary['fast_p']['fast_1.2']['rate'])}) |",
        f"| `fast_1.5` (`≥ 1.5×`) | {summary['fast_p']['fast_1.5']['count']} / {summary['total_operators']} ({_fmt_pct(summary['fast_p']['fast_1.5']['rate'])}) |",
        f"| `fast_2.0` (`≥ 2.0×`) | {summary['fast_p']['fast_2.0']['count']} / {summary['total_operators']} ({_fmt_pct(summary['fast_p']['fast_2.0']['rate'])}) |",
        f"| Unweighted GeoMean | **{_fmt_x(summary['geomean'])}** |",
        f"| Capped@10× GeoMean | {_fmt_x(summary['capped_10x_geomean'])} |",
        f"| Trace-Weighted Harmonic | **{_fmt_x(summary['weighted_harmonic'])}** (Clamped: {_fmt_x(summary['clamped_weighted_harmonic'])}) |",
        f"| Robust Weighted Harmonic (excl. >50×) | {_fmt_x(summary['robust_weighted_harmonic_excl_50x'])} (Clamped: {_fmt_x(summary['robust_clamped_weighted_harmonic_excl_50x'])}) |",
        '',
        '### Breakdown by Stratum (L1–L4)',
        '',
        '| Stratum | Passed | `≥ 1.0×` | GeoMean | Capped@10× GeoMean | Weighted Harmonic |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for st in STRATA:
        bs = summary['by_stratum'][st]
        lines.append(
            f"| {st} | {bs['passed']}/{bs['total']} | {bs['ge_1x']} | "
            f"{_fmt_x(bs['geomean'])} | {_fmt_x(bs['capped_10x_geomean'])} | {_fmt_x(bs['weighted_harmonic'])} |"
        )
    lines.extend([
        '',
        '### Breakdown by Regime (Non-Micro vs Launch-Bound Micro `< 5 µs`)',
        '',
        '| Regime | Passed | `≥ 1.0×` | GeoMean | Clamped GeoMean |',
        '|---|---:|---:|---:|---:|',
    ])
    for reg_key, label in (('compute_or_bw_bound', 'Compute / BW-Bound (`≥ 5 µs`)'),
                           ('launch_bound_micro', 'Launch-Bound Micro (`< 5 µs`)')):
        br = summary['by_regime'].get(reg_key)
        if br:
            lines.append(
                f"| {label} | {br['passed']}/{br['total']} | {br['ge_1x']} | "
                f"{_fmt_x(br['geomean'])} | {_fmt_x(br['clamped_geomean'])} |"
            )
    if include_operators:
        lines.extend([
            '',
            '### Per-Operator Results',
            '',
            '| Operator | Stratum | Regime | Weight % | Speedup | Spread % | Timing | Attestation |',
            '|---|---|---|---:|---:|---:|---|---|',
        ])
        for r in summary['operators']:
            reg_short = 'micro' if r['regime'] == 'launch_bound_micro' else 'std'
            sp = f"{r['spread_pct']:.2f}%" if isinstance(r.get('spread_pct'), (int, float)) else '—'
            tm = r.get('timing_method') or '—'
            att = r.get('attestation') or ('passed' if r['passed'] else 'failed')
            lines.append(
                f"| `{r['operator']}` | {r['stratum']} | {reg_short} | {r['global_time_pct']:.3f} | "
                f"{_fmt_x(r['speedup'])} | {sp} | `{tm}` | {att} |"
            )
    return '\n'.join(lines) + '\n'


def format_csv(summary: Mapping[str, Any]) -> str:
    buf = io.StringIO()
    cols = ['chip', 'operator', 'stratum', 'category', 'regime', 'median_case_us',
            'global_time_pct', 'passed', 'speedup', 'spread_pct', 'timing_method', 'attestation', 'candidate_sha256']
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in summary['operators']:
        row = {c: r.get(c) for c in cols}
        row['chip'] = summary['chip']
        writer.writerow(row)
    return buf.getvalue()


def load_results_dir(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Load operator receipt JSONs from a result directory."""
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(results_dir).glob('*.json')):
        if path.name in ('summary.json', 'leaderboard.json', 'VERIFIED_MANIFEST.json'):
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        op = data.get('operator')
        if isinstance(op, str) and op:
            if op in records:
                raise ContractError(f'Duplicate operator receipt: {op}')
            records[op] = data
    return records
