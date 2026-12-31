"""Manifest publication and fail-closed normalization of mapped evaluator reports."""
from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any

from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.common.io import atomic_write_json, relative_path, require_finite_number, require_sha256, sha256_file
from kanon_bench.common.promotion import is_ratio_metric
from kanon_bench.common.schemas import EvaluatorManifest, EvaluatorReportMapping, sanitize_diagnostics


def write_evaluator_manifest(task_dir: Path, *, backend: str, command: Sequence[str], required_cases: Sequence[str],
                             fixed_inputs: Mapping[str, Path | str], report_mapping: EvaluatorReportMapping,
                             extra_metadata: Mapping[str, Any] | None = None) -> Path:
    root = task_dir.resolve(strict=True)
    fixed = {}
    for name, source in fixed_inputs.items():
        relative_path(name, 'fixed_inputs')
        if isinstance(source, str) and re.fullmatch('[0-9a-f]{64}', source):
            fixed[name] = source
        else:
            path = (root / source).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ContractError('fixed input outside task')
            fixed[name] = sha256_file(path)
    manifest = EvaluatorManifest(backend, tuple(command), tuple(required_cases), fixed, report_mapping)
    manifest.verify_fixed_inputs(root)
    bench = root / 'bench'
    if bench.is_symlink():
        raise ContractError('invalid manifest directory')
    dest = bench / 'kanon-evaluator.json'
    metadata = bench / 'kanon-evaluator.metadata.json'
    if extra_metadata is not None:
        atomic_write_json(metadata, dict(extra_metadata), require_version=False, mode=0o444)
    else:
        metadata.unlink(missing_ok=True)
    atomic_write_json(dest, manifest.to_dict(), mode=0o444)
    return dest


def _get(obj, dotted):
    for key in dotted.split('.'):
        if not isinstance(obj, Mapping) or key not in obj:
            return None
        obj = obj[key]
    return obj


def verify_timing_mode(row, spec):
    if row.get('passed') is not True:
        return
    if 'timing_mode' in spec and row.get('timing_mode') != spec['timing_mode']:
        raise EvalError('case timing mode differs from the frozen task')
    if spec.get('state_replay_mode') is not None and row.get('state_replay_mode') != spec['state_replay_mode']:
        raise EvalError('case state replay mode differs from the frozen task')
    if spec.get('timing_mode') == 'graph_replay':
        steps = row.get('graph_replay_steps')
        if 'graph_replay_steps' in spec and (type(steps) is not int or steps != spec['graph_replay_steps']):
            raise EvalError('case graph replay steps differ from the frozen task')
        effective = row.get('effective_graph_replay_steps')
        if spec.get('state_replay_mode') == 'single_step' and (type(effective) is not int or effective != 1):
            raise EvalError('single-step replay requires one effective graph replay step')
        if row.get('state_replay_mode') == 'multi_slot':
            if (type(steps) is not int or not 1 <= steps <= 64
                    or type(effective) is not int or not 1 <= effective <= steps):
                raise EvalError('invalid multi-slot effective graph replay steps')
            native_eff = row.get('native_effective_graph_replay_steps', effective)
            if type(native_eff) is not int or native_eff != effective:
                raise EvalError('native and candidate multi-slot replay counts differ')
            if spec.get('frozen_baseline_us') is not None and effective != 1:
                raise EvalError('multi-slot replay requires live paired baseline')


def normalize_eval_report(raw: Mapping[str, Any], *, candidate_sha256: str, manifest: EvaluatorManifest) -> dict[str, Any]:
    require_sha256(candidate_sha256)
    manifest.validate()
    m = manifest.report
    static = _get(raw, m.static_checked) is True
    enabled = _get(raw, m.device_enabled)
    isolated = raw.get('isolated_judge') is True
    valid = (isolated and _get(raw, m.complete) is True and static and type(enabled) is bool
             and raw.get('candidate_sha256', candidate_sha256) == candidate_sha256 and not raw.get('error')
             and raw.get('metric_name', m.metric) == m.metric and raw.get('direction', m.direction) == m.direction)
    required_build = raw.get('require_native_kernel', False)
    build = raw.get('native_build')
    if type(required_build) is not bool or required_build or build is not None:
        valid &= (type(required_build) is bool and isinstance(build, Mapping) and
                  build.get('ok', build.get('built')) is True and build.get('built', True) is True and not build.get('error'))
    try:
        score = require_finite_number(_get(raw, m.score), 'score')
        valid &= score > 0 if is_ratio_metric(m.metric) else score >= 0
    except ContractError:
        valid, score = False, None
    rows, seen = [], set()
    data = _get(raw, m.rows)
    required = set(manifest.required_cases)
    if not isinstance(data, (tuple, list)):
        valid, data = False, ()
    for row in data:
        name, passed = _get(row, m.case_name), _get(row, m.correctness)
        if not isinstance(name, str) or name not in required or name in seen:
            valid = False
            continue
        seen.add(name)
        ok = passed is True and not row.get('error') and not row.get('error_class') and row.get('executed', True) is True
        item = {'case_name': name, 'passed': ok}
        for field in ('candidate_us', 'baseline_us', 'speedup', 'latency_us', 'hardware_us', 'hap_case_score'):
            if field in row and row[field] is not None:
                try:
                    value = require_finite_number(row[field], field)
                    if value < 0 or (value == 0 and field != 'hap_case_score'):
                        raise ContractError('invalid case measurement')
                    item[field] = value
                except ContractError:
                    valid = False
            elif field in row and ok:
                valid = False
        diagnostics = _get(row, m.profiler or 'profiler')
        if diagnostics is not None:
            try:
                item['diagnostics'] = sanitize_diagnostics(diagnostics)
                if item['diagnostics'].get('error_class'):
                    valid = False
            except ContractError:
                valid = False
        if 'isolation_mode' in row:
            item.setdefault('diagnostics', {}).update(sanitize_diagnostics({'isolation_mode': row['isolation_mode']}))
        rows.append(item)
        valid &= ok
    complete = valid and seen == required
    return {'schema_version': 1, 'candidate_sha256': candidate_sha256, 'static_checked': static,
            'isolated_judge': isolated,
            **sanitize_diagnostics({'isolation_mode': raw.get('isolation_mode')}),
            'device_enabled': enabled is True, 'complete': complete, 'score': score if complete else None,
            'metric_name': m.metric, 'direction': m.direction, 'cases': rows,
            'passed_cases': sum(row['passed'] for row in rows), 'total_cases': len(required)}
