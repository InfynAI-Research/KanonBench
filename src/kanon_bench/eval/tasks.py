"""Resolve an optimization spec to its pinned task and public interface."""
import json
import os
from pathlib import Path

from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.common.schemas import EvaluatorManifest, TaskSpec


def guard_public():
    if 'KANON_JUDGE_HIDDEN_DIR' in os.environ:
        raise EvalError('public operations cannot access judge data')


def _load(root):
    task = TaskSpec.from_dict(json.loads((root / 'task.json').read_bytes()))
    if not task.evaluator_manifest_path:
        raise EvalError('expected a frozen evaluator manifest')
    manifest = EvaluatorManifest.from_dict(json.loads((root / task.evaluator_manifest_path).read_bytes()))
    return task, manifest


def verified_task(task_root):
    """Return the suite-derived contract, including its complete device reservation."""
    from .score_policy import frozen_policy

    root = Path(task_root).resolve(strict=True)
    try:
        task, manifest = _load(root)
        policy = frozen_policy(root, task, manifest)
    except EvalError as exc:
        raise ContractError(str(exc)) from exc
    return task, manifest, policy.optimization


def task_inputs(suite, spec_path):
    path = Path(spec_path).resolve(strict=True)
    root = path.parent.parent if path.parent.name == 'bench' and not (path.parent / 'task.json').exists() else path.parent
    task, manifest = _load(root)
    name = task.metadata.get('spec')
    if task.metadata.get('suite') != suite or not name or (root / name) != path:
        raise EvalError('spec does not belong to the requested suite')
    return root, task, manifest


def frozen_task(suite, spec_path):
    from .score_policy import frozen_policy

    root, task, manifest = task_inputs(suite, spec_path)
    return root, task, manifest, frozen_policy(root, task, manifest).optimization


def public_task(suite, spec_path, capability, names=None):
    guard_public()
    root, task, manifest, contract = frozen_task(suite, spec_path)
    if not getattr(contract.capabilities, capability):
        raise EvalError(f'{capability} is unsupported for this task')
    public = {c['name'] for c in contract.public_cases.cases}
    if names is not None and (not isinstance(names, (list, tuple)) or not names
                              or not all(isinstance(n, str) for n in names) or len(names) != len(set(names))
                              or not set(names) <= public):
        raise EvalError('expected distinct public case names')
    return root, task, manifest, contract
