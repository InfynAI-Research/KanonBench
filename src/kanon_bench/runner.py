"""High-level evaluation runner: doctor, check, single-op eval (1x/3x), and multi-device suite eval."""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from dataclasses import replace as _dc_replace
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from kanon_bench.catalog import canonical_chip, get_operator_entry, list_operators, load_chips_index, verify_manifests
from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.common.hardware import detect_cann_version, physical_device
from kanon_bench.common.io import atomic_write_json, hash_source_tree, sha256_file, sha256_json, utc_now
from kanon_bench.eval.base import ascend_timing, sandbox
from kanon_bench.eval.suites.aten_bench import suite as aten_suite
from kanon_bench.generalization import derive_generalization_cases
from kanon_bench.paths import cache_dir, kernels_dir, manifests_dir
from kanon_bench.scoring import format_markdown, summarize_chip_results

TRACK_POLICIES: dict[str, dict[str, Any]] = {
    'ascendc': {
        'allow_native_build': True,
        'require_native_kernel': True,
        'allowed_approaches': ('ascendc',),
    },
    'dsl': {
        'allow_native_build': False,
        'require_native_kernel': False,
        'allowed_approaches': ('triton-ascend',),
    },
    'open': {
        'allow_native_build': True,
        'require_native_kernel': False,
        'allowed_approaches': ('ascendc', 'triton-ascend', 'hybrid'),
    },
}


def _policy_for_track(track: str, device: str) -> dict[str, Any]:
    if track not in TRACK_POLICIES:
        raise ContractError(f'Unknown track {track!r}. Expected one of: {", ".join(TRACK_POLICIES)}')
    pol = dict(TRACK_POLICIES[track])
    if device == 'cpu':
        pol['require_native_kernel'] = False
        pol['allow_native_build'] = False
        pol['allowed_approaches'] = ('pytorch', 'ascendc', 'triton-ascend')
    return pol


def doctor(base_dir: Path | None = None) -> dict[str, Any]:
    """Inspect local Python, PyTorch, CANN, NPU, isolation, and manifest health."""
    info: dict[str, Any] = {
        'python': sys.version.split()[0],
        'executable': sys.executable,
        'platform': platform.platform(),
        'arch': platform.machine(),
        'euid': os.geteuid(),
        'cann_version': detect_cann_version(),
        'tools': {
            'bisheng': shutil.which('bisheng'),
            'msprof': shutil.which('msprof'),
            'npu_smi': shutil.which('npu-smi'),
            'cmake': shutil.which('cmake'),
            'gcc': shutil.which('gcc') or shutil.which('cc'),
            'bwrap': sandbox.detect_bwrap(),
        },
        'cache_dir': str(cache_dir()),
    }
    # Check torch / torch_npu without forcing device init
    for mod_name in ('torch', 'torch_npu', 'triton'):
        try:
            mod = __import__(mod_name)
            info[mod_name] = getattr(mod, '__version__', 'installed')
        except Exception:
            info[mod_name] = None

    # Check libmspti.so availability
    mspti_ok = False
    for cand in ('libmspti.so',):
        try:
            ctypes.CDLL(cand)
            mspti_ok = True
        except OSError:
            pass
    info['libmspti_loaded'] = mspti_ok

    # Visible /dev/davinci* nodes
    davinci = sorted(p.name for p in Path('/dev').glob('davinci[0-9]*') if p.name[7:].isdigit())
    info['npu_devices'] = davinci
    try:
        info['isolation_mode_npu'] = sandbox.resolve_isolation_mode('npu')
    except Exception as exc:
        info['isolation_mode_npu'] = f'unavailable: {exc}'
    try:
        info['isolation_mode_cpu'] = sandbox.resolve_isolation_mode('cpu')
    except Exception as exc:
        info['isolation_mode_cpu'] = f'unavailable: {exc}'

    try:
        mres = verify_manifests(base_dir)
        info['manifests_ok'] = mres['ok']
        info['manifests_dir'] = mres['manifests_dir']
    except Exception as exc:
        info['manifests_ok'] = False
        info['manifests_error'] = str(exc)

    info['recommended_timing_method'] = (
        ascend_timing.BALANCED_MSPTI if (mspti_ok and info['cann_version']) else ascend_timing.BALANCED_PROFILER
    )
    return info


def _build_task_dir(
    task_dir: Path,
    *,
    chip: str,
    operator: str,
    device: str,
    track: str,
    timing_method: str | None,
    timeout: float,
    base_dir: Path | None,
) -> Path:
    pol = _policy_for_track(track, device)
    repo_root = Path(base_dir).resolve().parent if base_dir else manifests_dir().parent
    return aten_suite.build_task(
        operator,
        task_dir,
        chip=chip,
        device=device,
        allow_native_build=pol['allow_native_build'],
        require_native_kernel=pol['require_native_kernel'],
        allowed_approaches=pol['allowed_approaches'],
        repo_root=repo_root,
        python_executable=sys.executable,
        timeout=timeout,
        timing_method=timing_method,
    )


def check_candidate(
    *,
    chip: str,
    operator: str,
    candidate_dir: Path,
    device: str = 'npu:0',
    track: str = 'ascendc',
    case_name: str | None = None,
    timeout: float = 300.0,
    generalization: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a fast functional & static-guard check without full balanced timing."""
    key = canonical_chip(chip)
    cand = Path(candidate_dir).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='kbench-check-') as tmp:
        task_root = _build_task_dir(
            Path(tmp) / 'task',
            chip=key,
            operator=operator,
            device=device,
            track=track,
            timing_method=None if device == 'cpu' else ascend_timing.BALANCED_PROFILER,
            timeout=timeout,
            base_dir=base_dir,
        )
        spec_path = task_root / 'bench' / 'eval_spec.json'
        if case_name is not None:
            res = aten_suite.check_public(
                spec_path=spec_path, device=device, timeout=timeout,
                candidate_dir=cand, case_name=case_name,
            )
            passed = bool(res.get('passed'))
        else:
            res = aten_suite.qualify_public(
                spec_path=spec_path, device=device, timeout=timeout,
                candidate_dir=cand,
            )
            passed = bool(res.get('all_passed'))
        out: dict[str, Any] = {
            'schema_version': 1,
            'chip': key,
            'operator': operator,
            'track': track,
            'device': device,
            'candidate_sha256': res.get('candidate_sha256') or hash_source_tree(cand),
            'passed': passed,
            'report': res,
        }
        if generalization:
            entry = get_operator_entry(key, operator, base_dir)
            gen_cases = derive_generalization_cases(entry)
            if not gen_cases:
                out['generalization'] = {'skipped': True, 'reason': 'no_safe_derived_cases', 'cases': []}
            else:
                # Build an ephemeral generalization spec using derived unseen shapes
                gen_root = Path(tmp) / 'gen_task'
                _build_task_dir(
                    gen_root, chip=key, operator=operator, device=device, track=track,
                    timing_method=None if device == 'cpu' else ascend_timing.BALANCED_PROFILER,
                    timeout=timeout, base_dir=base_dir,
                )
                gen_spec_path = gen_root / 'bench' / 'eval_spec.json'
                gen_spec = json.loads(gen_spec_path.read_text(encoding='utf-8'))
                gen_spec['kernel']['golden_cases'] = gen_cases
                # Refresh task.json and manifest fixed_inputs hashes for the ephemeral generalization check
                from kanon_bench.common.io import atomic_write_json as _awj
                from kanon_bench.common.schemas import EvaluatorManifest, EvaluatorReportMapping, TaskBudget, TaskSpec
                from kanon_bench.eval.base import write_evaluator_manifest
                _awj(gen_spec_path, gen_spec)
                cases_t, opt = aten_suite.optimization_inputs(gen_spec, device)
                old_task = TaskSpec.from_dict(json.loads((gen_root / 'task.json').read_bytes()))
                new_task = _dc_replace(
                    old_task,
                    cases=cases_t,
                    metadata={**old_task.metadata, 'optimization': opt},
                )
                _awj(gen_root / 'task.json', new_task.to_dict())
                old_manifest = EvaluatorManifest.from_dict(
                    json.loads((gen_root / 'bench' / 'kanon-evaluator.json').read_bytes())
                )
                write_evaluator_manifest(
                    gen_root, backend='ascend', command=old_manifest.command,
                    required_cases=[c['sig_id'] for c in gen_cases],
                    fixed_inputs={p: p for p in ('task.json', 'bench/reference.py', 'bench/eval_spec.json')},
                    report_mapping=old_manifest.report,
                )
                gen_res = aten_suite.qualify_public(
                    spec_path=gen_spec_path, device=device, timeout=timeout, candidate_dir=cand,
                )
                out['generalization'] = {
                    'skipped': False,
                    'passed': bool(gen_res.get('all_passed')),
                    'passed_cases': gen_res.get('passed_cases', 0),
                    'total_cases': gen_res.get('total_cases', len(gen_cases)),
                    'report': gen_res,
                }
                out['passed'] = bool(out['passed'] and out['generalization']['passed'])
        return out


def _run_one_verified_trial(
    *,
    chip: str,
    operator: str,
    candidate_dir: Path,
    device: str,
    track: str,
    timing_method: str | None,
    timeout: float,
    base_dir: Path | None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix='kbench-trial-') as tmp:
        tmp_path = Path(tmp)
        task_root = _build_task_dir(
            tmp_path / 'task',
            chip=chip,
            operator=operator,
            device=device,
            track=track,
            timing_method=timing_method,
            timeout=timeout,
            base_dir=base_dir,
        )
        spec_path = task_root / 'bench' / 'eval_spec.json'
        report_path = tmp_path / 'report.json'
        receipt_path = tmp_path / 'receipt.json'
        cmd = [
            sys.executable, '-B', '-m', 'kanon_bench.eval.dispatcher', 'evaluate',
            '--suite', 'aten_bench',
            '--spec', str(spec_path),
            '--candidate', str(candidate_dir),
            '--report', str(report_path),
            '--receipt', str(receipt_path),
            '--device', device,
            '--timeout', str(float(timeout)),
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  text=True, timeout=timeout + 600.0)
        except subprocess.TimeoutExpired:
            return dict(passed=False, score=None, error='judge timed out', timing_method=timing_method)
        if proc.returncode != 0 or not receipt_path.is_file():
            err = (proc.stderr or f'dispatcher exited with code {proc.returncode}').strip()[-600:]
            return {
                'passed': False,
                'score': None,
                'error': err,
                'timing_method': timing_method,
            }
        raw_report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
        verified = json.loads(receipt_path.read_text(encoding='utf-8'))
        return _parse_verified_trial(
            verified, raw_report, device=device, track=track, timing_method=timing_method
        )


def _parse_verified_trial(
    verified: dict[str, Any],
    raw_report: dict[str, Any],
    *,
    device: str,
    track: str,
    timing_method: str | None,
) -> dict[str, Any]:
    inner = verified.get('receipt') if isinstance(verified.get('receipt'), dict) else verified
    assessment = verified.get('assessment') if isinstance(verified.get('assessment'), dict) else {}
    nb = inner.get('native_build') or raw_report.get('native_build') or {}
    cases = inner.get('cases') or raw_report.get('cases') or []
    tmethod = inner.get('timing_method') or raw_report.get('timing_method') or (
        cases[0].get('timing_method') if cases else timing_method
    )
    all_passed = bool(inner.get('all_passed')) and inner.get('score') is not None
    has_kernel = nb.get('has_ascend_kernel') is True
    runtime_ver = bool(raw_report.get('runtime_verified', False)) or (
        bool(cases) and assessment.get('runtime_verified_cases') == len(cases)
    )
    failure_kind = assessment.get('failure_kind')
    if failure_kind == 'none':
        failure_kind = None
    err_msg = None if all_passed else (raw_report.get('error') or failure_kind or 'evaluation failed')
    return {
        'passed': all_passed,
        'score': inner.get('score'),
        'timing_method': tmethod,
        'detected_language': inner.get('detected_language') or raw_report.get('detected_language'),
        'attestation': 'verified' if (
            all_passed and (device == 'cpu' or runtime_ver) and (track != 'ascendc' or device == 'cpu' or has_kernel)
        ) else 'unverified',
        'has_ascend_kernel': has_kernel,
        'so_sha256': nb.get('so_sha256'),
        'raw_report_sha256': inner.get('raw_report_sha256'),
        'candidate_sha256': inner.get('candidate_sha256'),
        'failure_kind': failure_kind,
        'error': err_msg,
        'cases': cases,
    }


def _resolve_timer(chip, operator, method):
    if method != 'reference':
        return method
    root = kernels_dir()
    if root is None:
        raise ContractError('Reference timing requires the release kernels/ directory')
    manifest = json.loads((root / 'VERIFIED_MANIFEST.json').read_bytes())
    timer = manifest['chips'][chip]['operators'][operator]['timing_method']
    if timer not in ascend_timing.BALANCED_METHODS:
        raise ContractError(f'Invalid reference timing method for {chip}/{operator}')
    return timer


def _protocol_digest(chip: str, base_dir: Path | None) -> str:
    """Invalidate old receipts when the workload, judge or numerical stack changes."""
    packages = {}
    for name in ('torch', 'torch-npu', 'triton', 'triton-ascend'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    root = Path(__file__).resolve().parent
    files = {str(p.relative_to(root)): sha256_file(p) for p in root.rglob('*')
             if p.suffix in ('.py', '.c') and p.is_file()}
    return sha256_json(dict(chip=load_chips_index(base_dir)['chips'][chip], judge=files,
                            python=platform.python_version(), arch=platform.machine(),
                            cann=detect_cann_version(), packages=packages))


def _reusable(receipt, *, chip, operator, track, trials, timing_method, devices, protocol, candidate):
    if not isinstance(receipt, dict):
        return False
    expected = dict(schema_version=1, benchmark='KanonBench', chip=chip, operator=operator,
                    track=track, trials_requested=trials, trials_passed=trials,
                    protocol_sha256=protocol, requested_timing_method=timing_method or 'auto',
                    attestation='verified')
    if receipt.get('passed') is not True or any(receipt.get(k) != v for k, v in expected.items()):
        return False
    if receipt.get('physical_device') not in devices:
        return False
    method = receipt.get('timing_method')
    if timing_method not in (None, 'auto') and timing_method != method:
        return False
    if receipt['physical_device'] != 'cpu' and method not in ascend_timing.BALANCED_METHODS:
        return False
    values = receipt.get('trials')
    if (not isinstance(values, list) or len(values) != trials
            or any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in values)
            or statistics.median(values) != receipt.get('median_speedup')):
        return False
    details = receipt.get('trial_details')
    if not isinstance(details, list) or len(details) != trials:
        return False
    for detail, score in zip(details, values):
        if (not isinstance(detail, dict) or detail.get('passed') is not True
                or detail.get('score') != score or detail.get('attestation') != 'verified'
                or detail.get('timing_method') != method
                or detail.get('candidate_sha256') != receipt.get('candidate_sha256')):
            return False
    return receipt.get('candidate_sha256') == hash_source_tree(candidate)


def evaluate_candidate(
    *,
    chip: str,
    operator: str,
    candidate_dir: Path,
    device: str = 'npu:0',
    track: str = 'ascendc',
    trials: int = 3,
    timing_method: str | None = None,
    timeout: float | None = None,
    out_path: Path | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate with 1..N fresh-process verified trials and aggregate median/spread."""
    if trials < 1:
        raise ContractError('trials must be >= 1')
    key = canonical_chip(chip)
    cand = Path(candidate_dir).resolve(strict=True)
    cand_sha = hash_source_tree(cand)
    op_entry = get_operator_entry(key, operator, base_dir)
    t0 = time.monotonic()

    timing_method = _resolve_timer(key, operator, timing_method)
    requested_timing = None if timing_method in (None, 'auto') else timing_method
    promoted_from: str | None = None
    trial_results: list[dict[str, Any]] = []

    actual_timer = requested_timing or ascend_timing.default_balanced_method(
        device, operator, mutable=operator.split('.')[1].endswith('_'))
    trial_timeout = timeout if timeout is not None else (
        7200.0 if actual_timer == ascend_timing.BALANCED_PROFILER else 1200.0)
    for idx in range(trials):
        tr = _run_one_verified_trial(
            chip=key,
            operator=operator,
            candidate_dir=cand,
            device=device,
            track=track,
            timing_method=requested_timing,
            timeout=trial_timeout,
            base_dir=base_dir,
        )
        # Automatic fail-closed MSPTI -> PROFILER fallback on Trial 1 when caller left timing_method='auto'
        if (idx == 0 and timing_method in (None, 'auto') and device != 'cpu'
                and not tr['passed'] and tr.get('timing_method') == ascend_timing.BALANCED_MSPTI
                and tr.get('failure_kind') in ('timing_infra', 'timing_invalid_evidence', None)
                and 'timing' in str(tr.get('error') or '').lower()):
            promoted_from = ascend_timing.BALANCED_MSPTI
            requested_timing = ascend_timing.BALANCED_PROFILER
            trial_timeout = timeout if timeout is not None else 7200.0
            tr = _run_one_verified_trial(
                chip=key,
                operator=operator,
                candidate_dir=cand,
                device=device,
                track=track,
                timing_method=requested_timing,
                timeout=trial_timeout,
                base_dir=base_dir,
            )
        if tr['passed'] and (tr.get('candidate_sha256') != cand_sha
                             or (device != 'cpu' and tr['timing_method'] != (requested_timing or actual_timer))):
            tr.update(passed=False, score=None, error='trial source or timing method changed')
        trial_results.append(tr)
        if not tr['passed']:
            break

    all_ok = len(trial_results) == trials and all(tr['passed'] for tr in trial_results)
    scores = [float(tr['score']) for tr in trial_results if tr['passed'] and isinstance(tr.get('score'), (int, float))]
    median_score = statistics.median(scores) if all_ok and scores else None
    spread_pct = ((max(scores) - min(scores)) / median_score * 100.0) if (all_ok and median_score and len(scores) > 1) else 0.0
    final_timing = trial_results[-1].get('timing_method') if trial_results else requested_timing
    attestation = 'verified' if (all_ok and all(tr.get('attestation') == 'verified' for tr in trial_results)) else 'failed'

    result = {
        'schema_version': 1,
        'benchmark': 'KanonBench',
        'evaluated_at': utc_now(),
        'elapsed_seconds': round(time.monotonic() - t0, 3),
        'chip': key,
        'operator': operator,
        'stratum': op_entry['stratum'],
        'global_time_pct': op_entry['global_time_pct'],
        'track': track,
        'device': device,
        'physical_device': physical_device(device),
        'protocol_sha256': _protocol_digest(key, base_dir),
        'requested_timing_method': timing_method or 'auto',
        'candidate_sha256': cand_sha,
        'passed': all_ok and attestation == 'verified',
        'trials_requested': trials,
        'trials_passed': len(scores),
        'trials': scores,
        'median_speedup': median_score,
        'spread_pct': round(spread_pct, 4) if all_ok else None,
        'timing_method': final_timing,
        'promoted_from': promoted_from,
        'attestation': attestation,
        'detected_language': trial_results[-1].get('detected_language') if trial_results else None,
        'has_ascend_kernel': all(tr.get('has_ascend_kernel') is True for tr in trial_results) if all_ok else False,
        'cann_version': detect_cann_version(),
        'error': (None if attestation == 'verified' else 'missing runtime attestation' if all_ok
                  else trial_results[-1].get('error') if trial_results else 'no trials executed'),
        'trial_details': trial_results,
    }
    if out_path is not None:
        atomic_write_json(Path(out_path), result)
    return result


def evaluate_suite(
    *,
    chip: str,
    solutions_dir: Path,
    output_dir: Path,
    subset: str = 'full',
    devices: Sequence[str] = ('npu:0',),
    track: str = 'ascendc',
    trials: int = 3,
    timing_method: str | None = None,
    timeout: float | None = None,
    resume: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a directory of per-operator solutions across one or more devices."""
    key = canonical_chip(chip)
    sol_root = Path(solutions_dir).resolve(strict=True)
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ops = list_operators(key, subset=subset, base_dir=base_dir)
    if not devices or trials < 1:
        raise ContractError('At least one device and one trial are required')
    physical = {physical_device(device) for device in devices}
    if len(physical) != len(devices) or ('cpu' in physical and len(physical) > 1):
        raise ContractError('Use distinct devices of the same kind')
    protocol = _protocol_digest(key, base_dir)

    dev_pool: queue.Queue[str] = queue.Queue()
    for d in devices:
        dev_pool.put(d)

    records: dict[str, dict[str, Any]] = {}

    def _run_op(op_name: str) -> tuple[str, dict[str, Any]]:
        cand_dir = sol_root / op_name
        receipt_file = out_root / f'{op_name}.json'
        if not cand_dir.is_dir():
            rec = {
                'schema_version': 1, 'chip': key, 'operator': op_name, 'passed': False,
                'median_speedup': None, 'error': f'missing candidate directory: {op_name}',
            }
            atomic_write_json(receipt_file, rec)
            return op_name, rec
        timer = _resolve_timer(key, op_name, timing_method)
        if resume and receipt_file.is_file():
            try:
                prev = json.loads(receipt_file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                prev = None
            if _reusable(prev, chip=key, operator=op_name, track=track, trials=trials,
                         timing_method=timer, devices=physical, protocol=protocol,
                         candidate=cand_dir):
                return op_name, prev
        dev = dev_pool.get()
        try:
            rec = evaluate_candidate(
                chip=key, operator=op_name, candidate_dir=cand_dir, device=dev,
                track=track, trials=trials, timing_method=timer,
                timeout=timeout, out_path=receipt_file, base_dir=base_dir,
            )
            return op_name, rec
        finally:
            dev_pool.put(dev)

    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = [ex.submit(_run_op, info.operator) for info in ops]
        for fut in as_completed(futs):
            op_name, rec = fut.result()
            records[op_name] = rec

    summary = summarize_chip_results(key, records, subset=subset, base_dir=base_dir)
    atomic_write_json(out_root / 'summary.json', summary)
    (out_root / 'summary.md').write_text(format_markdown(summary), encoding='utf-8')
    return summary
