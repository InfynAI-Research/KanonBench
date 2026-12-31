"""Reconstruct evaluator policy from the suite's locked inputs."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from kanon_bench.common.ascend_sampling import DYNAMIC_METHODS, fixed_count
from kanon_bench.common.errors import EvalError
from kanon_bench.common.io import require_finite_number, sha256_bytes
from kanon_bench.common.optimization import OptimizationContract, require_optimization_contract
from kanon_bench.common.schemas import ASCEND_KERNEL_METRICS, EvaluatorManifest, is_public_case
from .base.sandbox import parse_device


@dataclass(frozen=True)
class FrozenPolicy:
    suite: str
    spec: dict
    engine: dict | None
    optimization: OptimizationContract


def read_frozen_json(root, manifest, name):
    """Hash the same bytes that will be decoded, including on a second read."""
    path = (root / name).resolve(strict=True)
    if name not in manifest.fixed_inputs or not path.is_relative_to(root):
        raise EvalError('missing or escaped frozen scoring input')
    data = path.read_bytes()
    if sha256_bytes(data) != manifest.fixed_inputs[name]:
        raise EvalError('scoring input digest mismatch')
    return json.loads(data)


def _option(command, flag):
    values = [command[i + 1] if arg == flag else arg[len(flag) + 1:]
              for i, arg in enumerate(command) if arg == flag or arg.startswith(flag + '=')]
    if len(values) != 1:
        raise EvalError('missing or ambiguous frozen evaluator option')
    return values[0]


def _derive_policy(root, task, manifest):
    if 'bench/eval_spec.json' not in manifest.fixed_inputs or 'task.json' not in manifest.fixed_inputs:
        raise EvalError('expected one frozen suite spec and task')
    path = 'bench/eval_spec.json'
    spec = read_frozen_json(root, manifest, path)
    device = _option(manifest.command, '--device')
    kind, _ = parse_device(device)
    if spec['device'] != device or 'kernel' not in spec:
        raise EvalError('device or spec differs from frozen suite spec')
    from .suites.aten_bench.suite import optimization_inputs
    suite = 'aten_bench'
    backend = 'ascend'
    operator = spec['kernel']['operator']
    cases, projected = optimization_inputs(spec, device)
    if (kind not in ('cpu', 'npu')
            or task.metadata.get('suite') != suite or task.metadata.get('spec') != path
            or _option(manifest.command, '--suite') != suite or _option(manifest.command, '--spec') != path
            or task.operator_name != operator or task.backend != backend or manifest.backend != backend
            or task.cases != cases):
        raise EvalError('task identity or case projection differs from frozen suite inputs')
    expected = OptimizationContract.from_dict(projected)
    if (task.allowed_approaches != expected.candidate_abi.policy_rules.allowed_languages
            or require_optimization_contract(task, manifest).digest() != expected.digest()):
        raise EvalError('optimization contract differs from frozen suite inputs')
    return FrozenPolicy(suite, spec, None, expected)


def frozen_policy(root, task, manifest):
    """Rebuild the entire public contract before using it for a reservation or a verification."""
    try:
        manifest.verify_fixed_inputs(root)
        return _derive_policy(root, task, manifest)
    except EvalError:
        raise
    except (KeyError, IndexError, AttributeError, TypeError, OSError, ValueError) as exc:
        raise EvalError('invalid frozen suite inputs or optimization contract') from exc


def frozen_cases(root, manifest, suite, *, hidden_dir=None):
    if suite != 'aten_bench':
        raise EvalError(f'unsupported scoring suite: {suite}')
    spec = read_frozen_json(root, manifest, 'bench/eval_spec.json')
    cases = spec['kernel']['golden_cases']
    names = [c['sig_id'] for c in cases]
    weights = [c['cluster_time_pct'] if 'cluster_time_pct' in c else c['time_pct'] for c in cases]
    if ASCEND_KERNEL_METRICS.get(spec.get('timing_method'), 'weighted_harmonic_speedup') != manifest.report.metric:
        raise EvalError('frozen timer differs from the report metric')
    if tuple(names) != manifest.required_cases:
        raise EvalError('frozen scoring cases differ from manifest')
    rules = {}
    for name, case, weight in zip(names, cases, weights, strict=True):
        count = None
        weight = require_finite_number(weight, 'frozen case weight')
        if weight < 0:
            raise EvalError('negative frozen case weight')
        if spec.get('timing_method') and spec['timing_method'] not in DYNAMIC_METHODS:
            count = fixed_count({})
        rules[name] = dict(weight=weight, public=is_public_case(name, case), fixed_samples=count,
                           frozen_baseline_us=None, timing_mode=spec.get('timing_mode', 'eager'))
    if rules and all(rule['weight'] == 0 for rule in rules.values()):
        raise EvalError('no positive frozen case weight')
    return rules


if __name__ == '__main__':
    task_root, name = sys.argv[1:]
    manifest = EvaluatorManifest.from_dict(json.load(sys.stdin))
    print(json.dumps(frozen_cases(Path(task_root).resolve(strict=True), manifest, name), allow_nan=False))
