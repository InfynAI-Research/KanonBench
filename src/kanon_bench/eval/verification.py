"""Validate a trial against its frozen numerical policy and project public evidence."""
from collections.abc import Mapping
from dataclasses import replace
import json
import math
from pathlib import Path
import re
from typing import Any

from kanon_bench.common import ascend_sampling
from kanon_bench.common.errors import EvalError
from kanon_bench.common.io import require_finite_number, require_sha256, sha256_bytes, utc_now
from kanon_bench.common.schemas import (ASCEND_KERNEL_METRICS, EvalCaseResult, EvalReceipt, EvalResult,
                            EvaluatorManifest, TaskSpec, is_public_case, sanitize_public_diagnostics)
from kanon_bench.common.scoring import effective_case_weights, harmonic_speedup
from .base.protocol import verify_timing_mode
from .score_policy import frozen_cases, frozen_policy


def _field(obj, path):
    for key in path.split('.'):
        if not isinstance(obj, dict) or key not in obj:
            raise EvalError(f'missing evaluator field: {path}')
        obj = obj[key]
    return obj


def _diagnostics(data):
    return sanitize_public_diagnostics(data)


def native_summary(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    build = raw.get('native_build') or {}
    if not isinstance(build, dict):
        raise EvalError('native_build must be an object')
    result = {k: build[k] for k in ('built', 'cache_hit', 'custom_cmake', 'has_ascend_kernel', 'has_cuda_kernel')
              if type(build.get(k)) is bool}
    for key in ('so_sha256', 'cache_key'):
        digest = build.get(key)
        if isinstance(digest, str) and re.fullmatch('[0-9a-fA-F]{64}', digest):
            result[key] = digest.lower()
    if 'built' not in result and type(build.get('ok')) is bool:
        result['built'] = build['ok']
    diagnostics = raw.get('diagnostics') or {}
    if not isinstance(diagnostics, dict):
        raise EvalError('diagnostics must be an object')
    for key in ('backend', 'target_name', 'soc_version', 'error_kind', 'error_summary'):
        value = build.get(key)
        if key == 'error_summary' and not value:
            value = diagnostics.get('error_message_redacted')
        safe = _diagnostics({'error_message_redacted': value})
        if safe:
            result[key] = safe['error_message_redacted']
    compiler = build.get('compiler_diagnostic') or raw.get('compiler_diagnostic') or diagnostics.get('compiler_diagnostic')
    result.update(_diagnostics({'compiler_diagnostic': compiler}))
    return result or None


_NON_REPAIRABLE_TIMING_CLASSES = frozenset({
    'timing_alignment_ambiguous', 'timing_alignment_unavailable', 'timing_boundary_crossing',
    'timing_collector_unavailable', 'timing_export_count_mismatch', 'timing_export_failed',
    'timing_incomplete_captures',
})


def timing_infrastructure_failure(receipt, raw) -> bool:
    """Suppress repairs only when every failure identifies a judge timing capture problem."""
    if receipt.isolated_judge is not True or receipt.all_passed:
        return False
    try:
        payload = raw if isinstance(raw, Mapping) else json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return False
    if not isinstance(payload, dict) or payload.get('isolated_judge') is not True:
        return False
    build = payload.get('native_build') or {}
    if not isinstance(build, dict) or build.get('ok', build.get('built', True)) is False:
        return False
    cases = payload.get('cases')
    if not isinstance(cases, list) or not cases:
        return False
    failed_cases = [c for c in cases if isinstance(c, dict) and c.get('passed') is not True]
    if not failed_cases:
        return False
    for case in failed_cases:
        diagnostics = case.get('diagnostics') or case.get('profiler') or {}
        if not isinstance(diagnostics, dict):
            return False
        stage = case.get('stage') or diagnostics.get('stage')
        error_class = case.get('error_class') or diagnostics.get('error_class')
        message = diagnostics.get('error_message_redacted') or case.get('error') or case.get('diagnostic')
        if stage != 'timing':
            return False
        if isinstance(error_class, str) and error_class in _NON_REPAIRABLE_TIMING_CLASSES:
            continue
        if error_class is None and message == 'ambiguous Ascend profiler clock alignment':
            continue
        return False
    return True


def _check_case_errors(source):
    while isinstance(source, Mapping):
        if any(source.get(key) for key in ('error', 'error_class', 'error_message_redacted')):
            raise EvalError('passing case contains error evidence')
        source = source.get('profiling_summary')


def _case_diagnostics(row, mapping):
    passed = _field(row, mapping.correctness) is True
    if passed:
        _check_case_errors(row)
    diagnostics = _diagnostics(row)
    for path in dict.fromkeys(('diagnostics', 'profiler', mapping.profiler or 'profiler')):
        if path.split('.')[0] in row:
            obj = _field(row, path)
            if not isinstance(obj, dict):
                raise EvalError('expected case diagnostic object')
            if passed:
                _check_case_errors(obj)
            for key in ('runtime_verified', 'built_artifact_loaded', 'detected_language', 'timing_mode', 'timing_method'):
                if key in obj and key in diagnostics and (
                        type(obj[key]) is not type(diagnostics[key]) or obj[key] != diagnostics[key]):
                    raise EvalError('conflicting case attestation or timing evidence')
            diagnostics.update(_diagnostics(obj))
    return diagnostics


def _failure_kind(raw, receipt, stages):
    diag = raw.get('diagnostics') or {}
    gates = raw.get('gates') or {}
    if raw.get('threshold_failed') is True or gates.get('benchmark') == 'failed_threshold':
        return 'threshold'
    if receipt.all_passed:
        return 'none'
    if 'timeout' in str(diag.get('error_code', '')).lower() or 'timeout' in stages:
        return 'timeout'
    if diag.get('error_code') == 'evaluator_process_failed':
        return 'worker'
    if (receipt.native_build or {}).get('built') is False or stages & {'build', 'compile', 'native_build'}:
        return 'build'
    if raw.get('static_checked') is False or gates.get('static') == 'failed' or stages & {'static', 'static_guard'}:
        return 'static'
    if 'accuracy' in stages:
        return 'accuracy'
    if 'timing' in stages:
        return 'timing_infra' if timing_infrastructure_failure(receipt, raw) else 'timing_candidate'
    if 'attestation' in stages or receipt.passed_cases == receipt.total_cases and not gates:
        return 'attestation'
    if 'worker' in stages or 'runtime' in stages:
        return 'worker'
    return 'gate' if gates else 'worker'


def classify_assessment(raw, *, manifest, task, receipt, policy_rules) -> dict[str, Any]:
    allowed = set(policy_rules.allowed_languages)
    native, triton = ('ascendc', 'triton-ascend') if task.backend == 'ascend' else ('cuda-cpp', 'triton')
    if {native, triton} <= allowed:
        allowed.add('hybrid')
    languages, stages = set(), set()
    verified = 0
    for row in _field(raw, manifest.report.rows):
        diag = _case_diagnostics(row, manifest.report)
        if (lang := diag.get('detected_language')) and lang != 'unknown':
            languages.add(lang)
        verified += diag.get('runtime_verified') is True
        if _field(row, manifest.report.correctness) is not True:
            stages.add(diag.get('stage'))
    if not languages and (lang := _diagnostics(raw).get('detected_language')) and lang != 'unknown':
        languages.add(lang)
    if not stages - {None}:
        stages.add((raw.get('diagnostics') or {}).get('stage'))
    violation = any((allowed and lang not in allowed) or (policy_rules.require_native_kernel and lang not in (native, 'hybrid'))
                    for lang in languages)
    kind = _failure_kind(raw, receipt, stages)
    def score(key):
        return None if raw.get(key) is None else require_finite_number(raw[key], key)
    return dict(failure_kind=kind, observed_languages=sorted(languages), runtime_verified_cases=verified,
                required_cases=len(manifest.required_cases), language_violation=violation,
                observed_score=score('observed_score'), required_score=score('required_score'),
                repairable=kind not in ('none', 'timing_infra'))


def _verify_score(cases, rules, contract, *, scored, score, quick_probe):
    weights = effective_case_weights(
        [dict(name=name, weight=rule['weight']) for name, rule in rules.items()],
        weight_policy=contract.public_cases.weight_policy,
        baseline_us_by_name={c.case_name: c.baseline_us for c in cases})
    speeds = []
    for case in cases:
        if not case.passed:
            continue
        if any(v is None or v <= 0 for v in (case.baseline_us, case.candidate_us, case.speedup)):
            raise EvalError('passing case lacks positive paired timings')
        ratio = case.baseline_us / case.candidate_us
        if not math.isclose(ratio, case.speedup, rel_tol=1e-12):
            raise EvalError('case speedup differs from paired timings')
        frozen = rules[case.case_name]['frozen_baseline_us']
        if not quick_probe and frozen is not None and case.baseline_us != frozen:
            raise EvalError('case baseline differs from the frozen production denominator')
        speeds.append(ratio)
    if scored:
        if len(speeds) != len(rules) or weights is None:
            raise EvalError('incomplete cases for harmonic score')
        expected = harmonic_speedup(speeds, [weights[c.case_name] for c in cases])
        if not math.isclose(expected, require_finite_number(score, 'reported speedup'), rel_tol=1e-12):
            raise EvalError('aggregate speedup differs from frozen case weights and timings')


def _verify_gates(gates, frozen):
    from .suites.engine_gate.suite import _points

    engine = frozen.engine
    points = iter(_points(engine))
    next(points)
    skips = {}
    if len(frozen.spec['devices']) == 1:
        skips['multi_device'] = 'skipped_single_device'
    if frozen.optimization.device_requirements.kind == 'cpu':
        skips['static_graph'] = 'skipped_cpu'
    if next(points, None) is None:
        skips['dynamic'] = 'skipped_static_axes'
    required = {'static', 'eager', 'benchmark', 'multi_device', 'static_graph', 'dynamic'}
    if (engine.get('private_capture_digests') and engine.get('mutates_inputs')
            or engine.get('private_trajectories') or any(c.get('private_trajectory') for c in frozen.spec['captured'])):
        required.add('state_trajectory')
    if not required <= gates.keys() or any(
            status != 'passed' and (key not in skips or status != skips[key]) for key, status in gates.items()):
        raise EvalError('missing or inconsistent engine gate evidence')


def _verify_native(raw, row, diag, task, abi):
    build = raw.get('native_build')
    if (not isinstance(build, dict) or build.get('built') is not True or build.get('ok', True) is not True
            or build.get(f'has_{task.backend}_kernel') is not True or build.get('error')
            or build.get('target_name', abi.target_name) != abi.target_name
            or build.get('backend', task.backend) != task.backend
            or not isinstance(build.get('so_sha256'), str) or not re.fullmatch('[0-9a-fA-F]{64}', build['so_sha256'])
            or row.get('runtime_verified') is not True or diag.get('built_artifact_loaded') is not True
            or diag.get('detected_language') not in ('ascendc' if task.backend == 'ascend' else 'cuda-cpp', 'hybrid')):
        raise EvalError('passing case lacks required native build or runtime evidence')


def _check_method(source, policy, *, required=False):
    method = policy.timing_method
    if method is None:
        method = ('isolated_paired_graph_replay' if policy.timing_mode == 'graph_replay'
                  else 'isolated_paired_synchronized_calls')
    if ('timing_method' in source or required) and source.get('timing_method') != method:
        raise EvalError('timing method differs from the frozen task')


def verify_report(raw_payload: bytes, *, task_root: Path, task: TaskSpec, manifest: EvaluatorManifest, suite: str,
                  candidate_sha256: str, evaluated_at: str | None = None, hidden_dir: Path | None = None,
                  reports_dir: Path | None = None) -> dict[str, Any]:
    root = Path(task_root).resolve(strict=True)
    frozen = frozen_policy(root, task, manifest)
    contract = frozen.optimization
    policy, mapping = contract.verifier_policy, manifest.report
    if (suite != frozen.suite or not task.evaluator_manifest_path
            or TaskSpec.from_dict(json.loads((root / 'task.json').read_bytes())) != task
            or EvaluatorManifest.from_dict(json.loads((root / task.evaluator_manifest_path).read_bytes())) != manifest):
        raise EvalError('task differs from the frozen scoring policy')
    raw = json.loads(raw_payload)
    if not isinstance(raw, dict) or raw.get('candidate_sha256') != require_sha256(candidate_sha256):
        raise EvalError('report is not bound to the evaluated candidate')
    manifest_digest = manifest.digest()
    if raw.get('evaluator_manifest_sha256', manifest_digest) != manifest_digest:
        raise EvalError('report differs from the frozen evaluator manifest')
    native_required = frozen.spec.get('require_native_kernel', False)
    if raw.get('require_native_kernel', native_required) is not native_required:
        raise EvalError('native requirement differs from the frozen task')
    isolated = raw.get('isolated_judge') is True
    complete = _field(raw, mapping.complete)
    static = _field(raw, mapping.static_checked)
    enabled = _field(raw, mapping.device_enabled)
    raw_score = _field(raw, mapping.score)
    if complete and raw_score is None:
        raise EvalError('passing evaluation missing score')
    diagnostics = raw.get('diagnostics', {})
    if not isinstance(diagnostics, dict):
        raise EvalError('diagnostics must be an object')
    if complete is True and (raw.get('error') or diagnostics.get('error_class')):
        raise EvalError('complete evaluation contains error evidence')
    if raw_score is not None:
        raw_score = require_finite_number(raw_score, 'score')
        if raw_score < 0 or (contract.objective.is_speedup_ratio and raw_score == 0):
            raise EvalError('invalid score for objective')
    if ((complete and ('metric_name' not in raw or 'direction' not in raw))
            or raw.get('metric_name', mapping.metric) != mapping.metric
            or raw.get('direction', mapping.direction) != mapping.direction):
        raise EvalError('report metric or direction differs from the frozen task')
    if suite != 'cannbench':
        _check_method(raw, policy)
        for key in ('timing_mode', 'graph_replay_steps', 'state_replay_mode'):
            expected = getattr(policy, key)
            if expected is not None and (raw.get(key, expected) != expected
                                         or type(raw.get(key, expected)) is not type(expected)):
                raise EvalError('report timing policy differs from the frozen task')
    rows = _field(raw, mapping.rows)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise EvalError('expected evaluator case array')
    names = [_field(row, mapping.case_name) for row in rows]
    if (len(names) != len(manifest.required_cases) or not all(isinstance(n, str) for n in names)
            or set(names) != set(manifest.required_cases)):
        raise EvalError('case coverage differs from evaluator manifest')
    gates = raw.get('gates', {})
    if not isinstance(gates, dict) or (complete and gates and (
            gates.get('benchmark') != 'passed' or any(v in ('failed', 'not_run') for v in gates.values()))):
        raise EvalError('invalid evaluation gate evidence')
    if complete and suite == 'engine_gate':
        _verify_gates(gates, frozen)
    threshold = raw.get('threshold_failed') is True or gates.get('benchmark') == 'failed_threshold'
    if threshold and (complete or raw_score is not None or policy.min_score is None
                      or not all(_field(r, mapping.correctness) is True for r in rows)
                      or require_finite_number(raw.get('required_score'), 'threshold') != policy.min_score
                      or require_finite_number(raw.get('observed_score'), 'score') >= policy.min_score):
        raise EvalError('inconsistent threshold failure')
    if complete and policy.min_score is not None and raw_score < policy.min_score:
        raise EvalError('passing score below frozen threshold')
    has_passing_row = any(_field(r, mapping.correctness) is True for r in rows)
    if suite == 'cannbench' and (complete or isolated or has_passing_row or any(k.startswith('official_') for k in raw)):
        from .suites.cannbench import ISOLATION_MODES, verify_official_report
        if (reports_dir is None or not raw.get('official_report_sha256') or not raw.get('official_evidence_sha256')
                or not isinstance(raw.get('isolation_mode'), str) or raw['isolation_mode'] not in ISOLATION_MODES):
            raise EvalError('missing official report archive or invalid isolation evidence')
        verify_official_report(raw, reports_dir=Path(reports_dir), task=task, manifest=manifest, spec=frozen.spec)
    rules = None
    if suite != 'cannbench' and has_passing_row:
        rules = frozen_cases(root, manifest, suite, hidden_dir=hidden_dir)
        if not rules:
            raise EvalError('missing frozen scoring policy')
    visible = {c['name']: c for c in contract.public_cases.cases}
    # Prior to the benchmark, EngineGate probes eager correctness without the production denominator.
    quick_probe = suite == 'engine_gate' and gates.get('benchmark') == 'not_run' and not (complete or threshold)
    cases, public = [], []
    for row, name in zip(rows, names, strict=True):
        passed = _field(row, mapping.correctness)
        diag = _case_diagnostics(row, mapping)
        if passed and row.get('executed', True) is not True:
            raise EvalError('passing case did not execute')
        if passed and native_required:
            _verify_native(raw, row, diag, task, contract.candidate_abi)
        case = EvalCaseResult(name, passed, latency_us=row.get('latency_us'), candidate_us=row.get('candidate_us'),
                              baseline_us=row.get('baseline_us'), speedup=row.get('speedup', diag.get('speedup')),
                              diagnostics=diag)
        cases.append(case)
        rule = rules[name] if rules else None
        show = name in visible and (not rule or rule['public'])
        if not show and any(k in row for k in ('baseline_samples_us', 'candidate_samples_us', 'sampling')):
            raise EvalError('private case timing samples must remain inside the judge')
        if passed and rule:
            if show and rule['weight'] != visible[name]['weight']:
                raise EvalError('public case weight differs from frozen policy')
            if 'weight' in row:
                weight = case.baseline_us if rule['weight'] is None else rule['weight']
                if require_finite_number(row['weight'], 'case weight') != weight:
                    raise EvalError('reported case weight differs from the frozen scoring policy')
            if not quick_probe:
                _check_method(row, policy)
                _check_method(diag, policy, required=policy.timing_method is not None)
                verify_timing_mode({**row, **diag, 'passed': True}, rule)
            if show and policy.timing_method in ASCEND_KERNEL_METRICS:
                diag.update(ascend_sampling.sample_summary(row, policy.timing_method, case.baseline_us,
                                                          case.candidate_us, case.speedup, rule['fixed_samples']))
        if show and is_public_case(name, row):
            for key in ('hardware_us', 'hap_case_score'):
                if row.get(key) is not None:
                    value = require_finite_number(row[key], key)
                    if value < 0 or key == 'hardware_us' and value == 0:
                        raise EvalError('invalid official measurement')
                    diag[key] = value
            measurements = {k: getattr(case, k) for k in ('latency_us', 'candidate_us', 'baseline_us', 'speedup')
                            if getattr(case, k) is not None}
            public.append({'name': name, 'passed': passed, **diag, **measurements})
    if rules:
        _verify_score(cases, rules, contract, scored=complete or threshold, quick_probe=quick_probe,
                      score=raw['observed_score'] if threshold else raw_score)
    result = EvalResult(complete, static, enabled, mapping.metric, raw_score, mapping.direction,
                        tuple(cases), {'isolated_judge': isolated})
    count = sum(c.passed for c in cases)
    passed = isolated and complete and static and enabled and count == len(cases) and not raw.get('error')
    build = native_summary(raw)
    receipt = EvalReceipt(manifest_digest, candidate_sha256, sha256_bytes(raw_payload), result.digest(), passed,
                          raw_score if passed else None, mapping.metric, mapping.direction,
                          utc_now() if evaluated_at is None else evaluated_at, isolated, passed_cases=count,
                          total_cases=len(cases), cases=tuple(public), native_build=build)
    assessment = classify_assessment(raw, manifest=manifest, task=task, receipt=receipt,
                                     policy_rules=contract.candidate_abi.policy_rules)
    languages = assessment['observed_languages']
    language = languages[0] if len(languages) == 1 else _diagnostics(raw).get('detected_language')
    receipt = replace(receipt, detected_language=language)
    native = build or {}
    attested = (not assessment['language_violation'] and native.get('built') is not False
                and raw.get('runtime_verified', True) is True
                and (policy.kind == 'official' or assessment['runtime_verified_cases'] == len(cases)))
    if passed and not attested:
        receipt = replace(receipt, all_passed=False, score=None)
        assessment.update(failure_kind='attestation', repairable=True)
    return dict(schema_version=1, candidate_sha256=candidate_sha256, evaluator_manifest_sha256=manifest_digest,
                receipt=receipt.to_dict(), assessment=assessment)
