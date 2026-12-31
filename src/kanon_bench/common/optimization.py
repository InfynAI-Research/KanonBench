"""Frozen public interface between the optimizer and a trusted evaluator."""
from collections.abc import Mapping
from dataclasses import dataclass
import keyword
import re
from typing import Any

from .errors import ContractError
from .io import check_tolerance, relative_path, require_finite_number, require_non_empty_str
from .schemas import Contract, EvaluatorManifest, TaskSpec, is_public_case


@dataclass(frozen=True)
class PolicyRules(Contract, Mapping):
    allow_native_build: bool
    require_native_kernel: bool
    allowed_languages: tuple[str, ...]
    forbidden_calls: tuple[str, ...]
    in_place: bool
    mutated_paths: tuple[str, ...]

    def __iter__(self):
        return iter(vars(self))

    def __len__(self):
        return len(vars(self))

    def __getitem__(self, key):
        return vars(self)[key]

    def _check(self):
        for name in (*self.allowed_languages, *self.forbidden_calls, *self.mutated_paths):
            require_non_empty_str(name, 'policy rule')


@dataclass(frozen=True)
class CandidateABI(Contract):
    target_name: str | None
    entrypoints: tuple[str, ...]
    starter_files: tuple[str, ...]
    policy_rules: PolicyRules

    def _check(self):
        if self.target_name is not None and (not self.target_name.isidentifier() or keyword.iskeyword(self.target_name)):
            raise ContractError('invalid native target name')
        if not self.entrypoints or not self.starter_files:
            raise ContractError('entrypoints and starter files are required')
        for name in self.entrypoints:
            require_non_empty_str(name, 'entrypoint')
        for name in self.starter_files:
            path = relative_path(name, 'starter file')
            if not path.parts or str(path) != name or '\\' in name or ':' in name:
                raise ContractError('invalid starter file')


_PRIVATE = re.compile(r'(?:^|\W)(?:hidden|private|oracle)(?:[_-]|\b)|\.(?:pt|pth|safetensors|npy|npz|bin)$', re.I)
_SLOT = re.compile(r'(?:args/[0-9]+|kwargs/[A-Za-z_]\w*|output)(?:/(?:[0-9]+|[A-Za-z_]\w*))*')
_CASE_KEYS = {'name', 'axes', 'inputs', 'tolerance', 'weight'}


def check_public_projection(value):
    """Only allow public descriptors and logical argument slots, never file references."""
    if isinstance(value, dict):
        if not is_public_case('case', value):
            raise ContractError('non-public case descriptor')
        for key, item in value.items():
            if (not isinstance(key, str)
                    or key.lower() in ('file', 'blob', 'blobs', 'blob_path', 'blob_ref', 'blob_refs',
                                      'file_path', 'filesystem_path', 'alternate', 'alternate_path')
                    or key == 'path' and not (isinstance(item, str) and _SLOT.fullmatch(item))):
                raise ContractError('file references are not public descriptors')
            check_public_projection(key)
            check_public_projection(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_public_projection(item)
    elif isinstance(value, str) and (_PRIVATE.search(value) or value == '..'
                                     or re.search(r'[/\\\x00]', value) and not _SLOT.fullmatch(value)):
        raise ContractError('unsafe public case projection')


@dataclass(frozen=True)
class PublicCases(Contract):
    weight_policy: str
    cases: tuple[dict[str, Any], ...]

    def _check(self):
        if self.weight_policy not in ('explicit', 'baseline_time', 'none'):
            raise ContractError('invalid case weight policy')
        seen = set()
        for case in self.cases:
            if not _CASE_KEYS <= case.keys() <= _CASE_KEYS | {'layout', 'kwargs'}:
                raise ContractError('invalid public case fields')
            name = require_non_empty_str(case['name'], 'public case name')
            if name in seen or '/' in name or not is_public_case(name, case):
                raise ContractError('duplicate or private public case')
            seen.add(name)
            if (not all(isinstance(case[k], dict) for k in ('axes', 'tolerance'))
                    or not isinstance(case['inputs'], (dict, list)) or not isinstance(case.get('kwargs', {}), dict)):
                raise ContractError('invalid public case descriptors')
            if case['tolerance']:
                check_tolerance(case['tolerance'])
            check_public_projection(case)
            if self.weight_policy == 'explicit':
                if require_finite_number(case['weight'], 'case weight') < 0:
                    raise ContractError('negative case weight')
            elif case['weight'] is not None:
                raise ContractError('unexpected case weight')


@dataclass(frozen=True)
class Objective(Contract):
    metric: str
    direction: str
    is_speedup_ratio: bool
    decomposition: str

    def _check(self):
        require_non_empty_str(self.metric, 'metric')
        if self.direction not in ('higher', 'lower') or self.decomposition not in ('weighted_harmonic', 'none'):
            raise ContractError('invalid optimization objective')


@dataclass(frozen=True)
class Capabilities(Contract):
    public_baseline: bool
    check_public: bool
    controlled_sweep: bool
    hardware_replay: bool


@dataclass(frozen=True)
class DeviceRequirements(Contract):
    mode: str
    kind: str
    ordinals: tuple[int, ...]

    def _check(self):
        if self.kind not in ('npu', 'cuda', 'cpu') or self.mode not in ('interchangeable', 'pinned', 'multi_device'):
            raise ContractError('invalid device requirements')
        n = len(self.ordinals)
        if (len(set(self.ordinals)) != n or any(i < 0 for i in self.ordinals)
                or (self.kind == 'cpu' and n) or (self.mode == 'interchangeable' and n)
                or (self.mode == 'pinned' and n != 1) or (self.mode == 'multi_device' and n < 2)):
            raise ContractError('invalid device ordinals')


@dataclass(frozen=True)
class VerifierPolicy(Contract):
    kind: str
    timing_method: str | None
    timing_mode: str | None
    graph_replay_steps: int | None
    state_replay_mode: str | None
    require_runtime_attestation: bool
    min_score: float | None

    @property
    def gate_progress(self):
        return self.kind == 'engine_gate'

    def _check(self):
        if self.kind not in ('paired', 'engine_gate', 'official') or self.timing_mode not in (None, 'eager', 'graph_replay'):
            raise ContractError('invalid verifier policy')
        if self.graph_replay_steps is not None and self.graph_replay_steps < 1:
            raise ContractError('invalid graph replay steps')


@dataclass(frozen=True)
class OptimizationContract(Contract):
    candidate_abi: CandidateABI
    public_cases: PublicCases
    objective: Objective
    capabilities: Capabilities
    device_requirements: DeviceRequirements
    verifier_policy: VerifierPolicy
    schema_version: int = 1

    def _check(self):
        if self.objective.decomposition == 'weighted_harmonic' and (
                not self.objective.is_speedup_ratio or self.public_cases.weight_policy == 'none'):
            raise ContractError('harmonic decomposition requires weighted speedup ratios')
        if not self.public_cases.cases and any(vars(self.capabilities).values()):
            raise ContractError('public operations require public cases')

    def validate(self, task: TaskSpec | None = None, manifest: EvaluatorManifest | None = None):
        super().validate()
        if task is not None:
            if self.candidate_abi.entrypoints != task.entrypoints:
                raise ContractError('entrypoints differ from task')
            if not set(self.candidate_abi.starter_files) <= task.baseline_files.keys():
                raise ContractError('missing starter file')
        if manifest is not None:
            if not {c['name'] for c in self.public_cases.cases} <= set(manifest.required_cases):
                raise ContractError('public case missing from manifest')
            if (self.objective.metric, self.objective.direction) != (manifest.report.metric, manifest.report.direction):
                raise ContractError('objective differs from manifest')


def optimization_contract(task: TaskSpec, manifest: EvaluatorManifest | None = None) -> OptimizationContract | None:
    metadata = getattr(task, 'metadata', {})
    if 'optimization' not in metadata:
        return None
    contract = OptimizationContract.from_dict(metadata['optimization'])
    contract.validate(task, manifest)
    return contract


def require_optimization_contract(task: TaskSpec, manifest: EvaluatorManifest | None = None) -> OptimizationContract:
    contract = optimization_contract(task, manifest)
    if contract is None:
        raise ContractError('task lacks an optimization contract')
    return contract
