"""Dispatch a trusted suite by name without importing other evaluators."""
import argparse
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import signal
import time

from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.common.io import atomic_write_json, canonical_json_bytes, hash_source_tree, require_identifier
from .tasks import guard_public, public_task, task_inputs

SUITE_REGISTRY = {'aten_bench': 'kanon_bench.eval.suites.aten_bench'}


def register_suite(name, suite):
    """Register a suite object or a lazy module path under eval.suites."""
    require_identifier(name, 'suite')
    if name in SUITE_REGISTRY:
        raise ContractError(f'suite already registered: {name}')
    if isinstance(suite, str):
        if not suite.startswith('kanon_bench.eval.suites.') or not all(p.isidentifier() for p in suite.split('.')):
            raise ContractError('expected an eval.suites module')
    elif not all(callable(getattr(suite, fn, None)) for fn in ('build_task', 'evaluate')):
        raise ContractError('suite must implement build_task and evaluate')
    SUITE_REGISTRY[name] = suite


def list_suites():
    return tuple(sorted(SUITE_REGISTRY))


def _suite(name):
    try:
        suite = SUITE_REGISTRY[name]
    except KeyError as exc:
        raise ContractError(f'unknown evaluation suite: {name}') from exc
    return import_module(suite) if isinstance(suite, str) else suite


def build_task(suite, *args, **kwargs):
    return _suite(suite).build_task(*args, **kwargs)


@contextmanager
def _gate_progress(fd):
    """Only the outer judge can publish phase boundaries, never the isolated submissions."""
    os.set_inheritable(fd, False)

    def mark(stage):
        # A diagnostic write failure is not a candidate correctness failure.
        with suppress(OSError):
            os.write(fd, f'{time.monotonic_ns()} {stage}\n'.encode('ascii'))

    def terminate(signum, frame):
        # Unwind the worker pools, including processes with their own sessions.
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        mark('dispatch')
        yield mark
        mark('shutdown')
    finally:
        signal.signal(signal.SIGTERM, previous)
        os.close(fd)


def build_optimization_task(suite, *, operator, task_dir, device, chip=None, budget=None, build_args=None,
                            hidden_dir=None) -> Path:
    options = dict(build_args or {})
    options.update(task_dir=task_dir, device=device)
    if budget is not None:
        for key in ('max_rounds', 'wall_seconds'):
            if key in budget:
                options[key] = budget[key]
    if chip is not None and suite in ('aten_bench', 'custom', 'cannbench'):
        options['chip'] = chip
    if suite in ('aten_bench', 'cannbench'):
        options['operator'] = operator
    elif suite == 'custom':
        options.update(operator_name=operator, task_id=operator, hidden_dir=hidden_dir)
    elif suite == 'engine_gate':
        if hidden_dir is not None:
            options['hidden_dir'] = hidden_dir
    else:
        raise EvalError('suite does not build optimization tasks')
    return build_task(suite, **options)


def _write(result, report_path):
    if report_path is not None:
        atomic_write_json(Path(report_path), result)
    return result


def _verify(suite, spec_path, payload, **kwargs):
    from .verification import verify_report as verify
    root, task, manifest = task_inputs(suite, spec_path)
    return verify(payload, task_root=root, task=task, manifest=manifest, suite=suite, **kwargs)


def verify_report(suite, *, spec_path, raw_path, candidate_sha256, evaluated_at=None,
                  hidden_dir=None, reports_dir=None, report_path=None):
    result = _verify(suite, spec_path, Path(raw_path).read_bytes(), candidate_sha256=candidate_sha256,
                     evaluated_at=evaluated_at, hidden_dir=hidden_dir, reports_dir=reports_dir)
    return _write(result, report_path)


def evaluate(suite, *args, receipt_path=None, **kwargs):
    judge = _suite(suite).evaluate
    channel = os.environ.pop('KANON_GATE_PROGRESS_FD', None)
    if receipt_path is not None:
        bound = inspect.signature(judge).bind(*args, **kwargs).arguments
        digest = hash_source_tree(Path(bound['candidate_dir']))
    if channel is not None and 'progress' in inspect.signature(judge).parameters:
        with _gate_progress(int(channel)) as mark:
            result = judge(*args, **kwargs, progress=mark)
    else:
        result = judge(*args, **kwargs)
    if receipt_path is not None:
        report = bound.get('report_path')
        payload = Path(report).read_bytes() if report else canonical_json_bytes(result)
        verified = _verify(suite, bound['spec_path'], payload, candidate_sha256=digest,
                           hidden_dir=bound.get('hidden_dir'), reports_dir=bound.get('reports_dir'))
        _write(verified, receipt_path)
    return result


def _public(suite, operation, capability, *, spec_path, device, timeout, candidate_dir=None,
            report_path=None, **selection):
    guard_public()
    if 'hidden_dir' in selection:
        raise EvalError('public operations cannot accept a hidden directory')
    module = _suite(suite)
    handler = getattr(module, operation, None)
    if operation == 'check_public' and 'case_names' in selection:
        handler = getattr(module, 'check_public_batch', handler)
        try:
            inspect.signature(handler).bind_partial(case_names=selection['case_names'])
        except TypeError:
            raise EvalError(f'batch public checks are unsupported for {suite}') from None
    if not callable(handler):
        raise EvalError(f'{operation} is unsupported for {suite}')
    names = [selection['case_name']] if 'case_name' in selection else selection.get('case_names')
    root, _, manifest, _ = public_task(suite, spec_path, capability, names)
    binding = dict(schema_version=1, evaluator_manifest_sha256=manifest.digest())
    if operation != 'public_baseline':
        selection['candidate_dir'] = Path(candidate_dir)
        binding['candidate_sha256'] = hash_source_tree(selection['candidate_dir'])
    result = handler(spec_path=spec_path, device=device, timeout=timeout, **selection)
    manifest.verify_fixed_inputs(root)
    if candidate_dir is not None and hash_source_tree(Path(candidate_dir)) != binding['candidate_sha256']:
        raise EvalError('candidate changed during public operation')
    if any(result.get(key, value) != value for key, value in binding.items()):
        raise EvalError('public operation returned mismatched evidence')
    return _write({**result, **binding}, report_path)


def public_baseline(suite, **kwargs):
    return _public(suite, 'public_baseline', 'public_baseline', **kwargs)


def check_public(suite, **kwargs):
    if ('case_name' in kwargs) == ('case_names' in kwargs):
        raise EvalError('expected one public case selector')
    if 'case_names' in kwargs:
        names = kwargs['case_names']
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise EvalError('expected distinct public case names')
        kwargs['case_names'] = list(names)
    return _public(suite, 'check_public', 'check_public', **kwargs)


def qualify_public(suite, **kwargs):
    return _public(suite, 'qualify_public', 'check_public', **kwargs)


def sweep_public(suite, **kwargs):
    return _public(suite, 'sweep_public', 'controlled_sweep', **kwargs)


_OPERATIONS = {'evaluate': evaluate, 'verify-report': verify_report, 'check-public': check_public,
               'public-baseline': public_baseline, 'qualify-public': qualify_public, 'sweep-public': sweep_public}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list-suites')
    build = commands.add_parser('build-task')
    build.add_argument('--suite', choices=list_suites(), required=True)
    build.add_argument('--config', type=Path, required=True)
    for command in _OPERATIONS:
        op = commands.add_parser(command, allow_abbrev=False)
        op.add_argument('--suite', choices=list_suites(), required=True)
        op.add_argument('--spec', dest='spec_path', type=Path, required=True)
        op.add_argument('--report', dest='report_path', type=Path)
        if command in ('evaluate', 'verify-report'):
            op.add_argument('--reports-dir', type=Path)
            op.add_argument('--hidden-dir', type=Path)
        if command == 'verify-report':
            op.add_argument('--raw', dest='raw_path', type=Path, required=True)
            op.add_argument('--candidate-sha256', required=True)
            op.add_argument('--evaluated-at', required=True)
            continue
        op.add_argument('--device', default='npu:0')
        op.add_argument('--timeout', type=float, default=600.)
        if command != 'public-baseline':
            op.add_argument('--candidate', dest='candidate_dir', type=Path, required=True)
        if command == 'evaluate':
            op.add_argument('--receipt', dest='receipt_path', type=Path)
        if command == 'check-public':
            op.add_argument('--batch', action='store_true')
        if command in ('check-public', 'sweep-public'):
            op.add_argument('--case', dest='case_names', action='append', required=True)
    options = vars(parser.parse_args(argv))
    command = options.pop('command')
    if command == 'check-public' and not options.pop('batch') and len(options['case_names']) == 1:
        options['case_name'] = options.pop('case_names')[0]
    if command == 'list-suites':
        result = list_suites()
    elif command == 'build-task':
        result = str(build_task(options['suite'], **json.loads(options['config'].read_bytes())))
    else:
        result = _OPERATIONS[command](**{k: v for k, v in options.items() if v is not None})
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
