'''Validated wire records. Nested records omit the independently persisted root's version.'''
from _thread import LockType
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import MISSING, asdict, dataclass, field, fields
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import threading
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin

from .errors import ContractError
from .hardware import normalize_chip_name, parse_sdk_version
from .io import (SCHEMA_VERSION, atomic_write_text, canonical_json, check_tolerance, relative_path,
                 require_finite_number, require_non_empty_str, require_schema_version, require_sha256,
                 sha256_file, sha256_json)

__all__ = ('Contract', 'TaskBudget', 'TaskInputCase', 'TaskSpec', 'EVALUATOR_SCHEMA',
           'ASCEND_PROFILER', 'ASCEND_MSPTI', 'ASCEND_ADAPTIVE_PROFILER', 'ASCEND_ADAPTIVE_MSPTI',
           'ASCEND_BALANCED_PROFILER', 'ASCEND_BALANCED_MSPTI', 'ASCEND_KERNEL_METRICS',
           'DIAGNOSTIC_KEYS', 'is_public_case', 'sanitize_diagnostics', 'sanitize_public_diagnostics',
           'EvaluatorReportMapping', 'EvaluatorManifest',
           'EvalCaseResult', 'EvalResult', 'EvalReceipt', 'ConfirmationSummary', 'TokenUsage',
           'REQUIRED_PROSE_FIELDS', 'RoundProse', 'RoundAttempt', 'RoundRecord', 'round_evidence_digest',
           'verify_round_record', 'load_committed_rounds', 'commit_round_record', 'TensorConstraint',
           'ChipCannCompat', 'OpContract', 'ApplyRuntimeReport', 'BOARD_TYPES', 'OPTIMIZATION_BOARD_TYPES',
           'EXPERIMENT_STATUSES', 'EXPERIMENT_ID_RE', 'RoundEvidenceSpec', 'ExperimentSpec', 'validate_e2e_completion',
           'ExperimentState', 'ExperimentCheckpoint', 'ExperimentBody', 'assert_projection_revision_consistent')

_T = TypeVar('_T', bound='Contract')


def _json_value(value: Any, name: str) -> None:
    if value is None or type(value) in (str, int, bool):
        return
    if type(value) is float:
        require_finite_number(value, name)
    elif isinstance(value, list):
        for item in value:
            _json_value(item, name)
    elif isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _json_value(item, name)
    else:
        raise ContractError(f'{name}: expected JSON data')


def _field_value(kind: Any, value: Any, name: str, wire: bool) -> Any:
    '''Decode only contract field types. Never coerce scalar evidence (including int to float).'''
    origin, args = get_origin(kind), get_args(kind)
    if kind is Any:
        _json_value(value, name)
    elif origin in (UnionType, Union):
        if value is None and type(None) in args:
            return None
        for option in args:
            if option is type(None):
                continue
            try:
                return _field_value(option, value, name, wire)
            except ContractError:
                continue
        raise ContractError(f'{name}: wrong value type')
    elif origin is tuple:
        if not isinstance(value, (list, tuple) if wire else tuple):
            raise ContractError(f'{name}: expected array')
        if args[-1] is Ellipsis:
            return tuple(_field_value(args[0], v, name, wire) for v in value)
        if len(value) != len(args):
            raise ContractError(f'{name}: wrong array length')
        return tuple(_field_value(t, v, name, wire) for t, v in zip(args, value))
    elif origin is dict:
        if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
            raise ContractError(f'{name}: expected object with string keys')
        return {k: _field_value(args[1], v, f'{name}.{k}', wire) for k, v in value.items()}
    elif isinstance(kind, type) and issubclass(kind, Contract):
        if wire:
            return kind.from_dict(value)
        if not isinstance(value, kind):
            raise ContractError(f'{name}: expected {kind.__name__}')
        value._validate()
    elif kind is float:
        require_finite_number(value, name)
    elif type(value) is not kind:
        raise ContractError(f'{name}: expected {kind.__name__}')
    return value


@dataclass(frozen=True)
class Contract:
    def __post_init__(self) -> None:
        self._validate()

    def _check(self) -> None:
        '''Domain constraints in addition to structural field checks.'''

    def _validate(self) -> None:
        for f in fields(self):
            _field_value(f.type, getattr(self, f.name), f.name, False)
        if hasattr(self, 'schema_version'):
            require_schema_version(vars(self))
        self._check()

    def validate(self) -> None:
        self._validate()

    def to_dict(self) -> dict[str, Any]:
        self._validate()
        return json.loads(canonical_json(asdict(self)))

    @classmethod
    def from_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:
        spec = {f.name: f for f in fields(cls)}
        if not isinstance(data, Mapping) or set(data) - spec.keys():
            raise ContractError(f'{cls.__name__}: expected object without extra fields')
        if 'schema_version' in spec:
            require_schema_version(data)
        for name, f in spec.items():
            if name not in data and f.default is MISSING and f.default_factory is MISSING:
                raise ContractError(f'{cls.__name__}: missing {name}')
        return cls(**{k: _field_value(spec[k].type, v, k, True) for k, v in data.items()})

    def digest(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True)
class TaskInputCase(Contract):
    name: str
    axes: dict[str, Any]
    tolerance: dict[str, float]
    inputs: dict[str, Any]
    note: str = ''

    def _check(self) -> None:
        require_non_empty_str(self.name, 'case.name')
        check_tolerance(self.tolerance, require_ratio=True)


@dataclass(frozen=True)
class TaskBudget(Contract):
    max_rounds: int
    max_tokens: int | None = None
    wall_seconds: float | None = None
    max_measurements: int | None = None

    def _check(self) -> None:
        for name, value in vars(self).items():
            if value is not None and value <= 0:
                raise ContractError(f'{name}: budget must be positive')


@dataclass(frozen=True)
class TaskSpec(Contract):
    task_id: str
    operator_name: str
    backend: str
    chip: str
    cann_or_cuda: str
    objective: str
    correctness_requirements: tuple[str, ...]
    allowed_approaches: tuple[str, ...]
    baseline_files: dict[str, str]
    entrypoints: tuple[str, ...]
    cases: tuple[TaskInputCase, ...]
    budget: TaskBudget
    evaluator_manifest_path: str | None = None
    performance_target: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        for name in ('task_id', 'operator_name', 'chip', 'cann_or_cuda', 'objective'):
            require_non_empty_str(getattr(self, name), name)
        if self.backend not in ('ascend', 'cuda'):
            raise ContractError('unsupported task backend')
        for name in ('correctness_requirements', 'allowed_approaches', 'entrypoints'):
            for item in getattr(self, name):
                require_non_empty_str(item, name)
        for path in self.baseline_files:
            relative_path(path, 'baseline_files')
        if self.evaluator_manifest_path is not None:
            relative_path(self.evaluator_manifest_path, 'evaluator_manifest_path')
        if self.performance_target is not None:
            require_non_empty_str(self.performance_target, 'performance_target')
        if not self.cases:
            # An optimization task may delegate all cases to its frozen judge.
            contract = self.metadata.get('optimization')
            public = contract.get('public_cases') if isinstance(contract, dict) else None
            if not self.evaluator_manifest_path or not isinstance(public, dict) or public.get('cases') != []:
                raise ContractError('expected task cases or a frozen evaluator with no public cases')
        if len({c.name for c in self.cases}) != len(self.cases):
            raise ContractError('expected uniquely named task cases')


EVALUATOR_SCHEMA = 'kanon-evaluator/v1'
ASCEND_PROFILER = 'ascend_profiler_kernel_median'
ASCEND_MSPTI = 'ascend_mspti_kernel_median'
ASCEND_ADAPTIVE_PROFILER = 'ascend_profiler_adaptive_median'
ASCEND_ADAPTIVE_MSPTI = 'ascend_mspti_adaptive_median'
ASCEND_BALANCED_PROFILER = 'ascend_profiler_balanced_median'
ASCEND_BALANCED_MSPTI = 'ascend_mspti_balanced_median'
ASCEND_KERNEL_METRICS = {
    ASCEND_PROFILER: 'ascend_kernel_speedup', ASCEND_MSPTI: 'ascend_mspti_kernel_speedup',
    ASCEND_ADAPTIVE_PROFILER: 'ascend_adaptive_kernel_speedup',
    ASCEND_ADAPTIVE_MSPTI: 'ascend_mspti_adaptive_kernel_speedup',
    ASCEND_BALANCED_PROFILER: 'ascend_balanced_kernel_speedup',
    ASCEND_BALANCED_MSPTI: 'ascend_mspti_balanced_kernel_speedup',
}
_NUMERIC = frozenset({'runtime_ms', 'compile_ms', 'speedup', 'metric_value', 'max_abs_diff',
                      'max_rel_diff', 'match_ratio'})
DIAGNOSTIC_KEYS = _NUMERIC | {'stage', 'error_class', 'error_message_redacted', 'compile_status',
                              'metric_name', 'device_name', 'profiling_summary', 'compiler_diagnostic',
                              'detected_language', 'runtime_verified', 'built_artifact_loaded', 'isolation_mode',
                              'timing_mode', 'timing_method'}
_SECRET_TEXT = re.compile(r'secret|password|credential|authorization|bearer|api[_ -]?key|access[_ -]?token|'
                          r'raw[_ -]?inputs?|hidden[_ -]?eval|judge[_-]?(?:private|hidden)|'
                          r'[/\\](?:hidden|judge|golden|configs[/\\]local)(?:[/\\]|\b)|sk-[\w-]+|-----BEGIN [A-Z ]+-----', re.I)
_DUMP_TEXT = re.compile(r'\b(?:tensor|array)\s*\(\s*\[|\[\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?'
                        r'\s*,\s*[-+]?(?:\d|\.\d)', re.I)
_LABEL_UNSAFE = re.compile(r'[\[\]{}]|\btensor\b', re.I)


_DUMP_OPEN = re.compile(r'\b(?:tensor|array)\s*\(\s*\[|\[', re.I)
_LIST_HEAD = re.compile(r'\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?\s*(,|\]|\Z)', re.I)
_NESTED_HEAD = re.compile(r'\s*\[')


def _redact_dumps(value: str) -> str:
    parts: list[str] = []
    pos = copied = 0
    while opener := _DUMP_OPEN.search(value, pos):
        pos = opener.end()
        tensor = opener.group() != '['
        if not tensor:
            # Consume a chain of opening brackets once, even if it has no numbers.
            nested = False
            while child := _NESTED_HEAD.match(value, pos):
                nested = True
                pos = child.end()
            head = _LIST_HEAD.match(value, pos)
            if not head or (head[1] == ']' and not nested):
                continue
        # Include tensor arguments through the closing parenthesis. An incomplete
        # or mismatched delimiter consumes the remaining text conservatively.
        if tensor:
            pending = [')', ']']
        else:
            pending = [']'] * value.count('[', opener.start(), pos)
        while pos < len(value) and pending:
            char = value[pos]
            pos += 1
            if char == '[':
                pending.append(']')
            elif tensor and char == '(':
                pending.append(')')
            elif char == ']' or (tensor and char == ')'):
                if char != pending.pop():
                    pos = len(value)
        parts.extend((value[copied:opener.start()], '<redacted_tensor>' if tensor else '[<redacted>]'))
        copied = pos
    parts.append(value[copied:])
    return ''.join(parts)


def is_public_case(name, row=None):
    """Use one visibility rule for timing samples, operator profiles and model feedback."""
    if not isinstance(name, str):
        return False
    folded = name.casefold()
    if folded in ('hidden', 'private') or folded.startswith(('hidden-', 'private-', 'hidden_', 'private_')):
        return False
    return row is None or (not row.get('hidden') and not row.get('private')
                           and row.get('visibility', 'public') == 'public' and row.get('public', True) is True)


def sanitize_diagnostics(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ContractError('diagnostics must be an object')
    safe: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in DIAGNOSTIC_KEYS:
            continue
        if key in _NUMERIC:
            if type(value) in (float, int):
                safe[key] = require_finite_number(value, key)
        elif key in ('runtime_verified', 'built_artifact_loaded'):
            if type(value) is bool:
                safe[key] = value
        elif key == 'profiling_summary' and isinstance(value, Mapping):
            safe[key] = sanitize_diagnostics(value)
        elif isinstance(value, str):
            if key in ('compiler_diagnostic', 'error_message_redacted'):
                value = re.sub(r'[\r\n\t]+', ' ', value)
            elif _LABEL_UNSAFE.search(value):
                continue
            if not value.isprintable() or _SECRET_TEXT.search(value):
                continue
            if key == 'error_message_redacted':
                value = _redact_dumps(value)
                if _DUMP_TEXT.search(value):
                    continue
            safe[key] = value
    return safe


def sanitize_public_diagnostics(raw: Mapping[str, Any]) -> dict[str, Any]:
    # A subprocess exception serialized by a harness can include its full command.
    def public_value(value):
        if isinstance(value, Mapping):
            return {k: public_value(v) for k, v in value.items() if k in DIAGNOSTIC_KEYS}
        if not isinstance(value, str):
            return value
        text = ' '.join(value.splitlines())
        if ('\\' in text or '--hidden-dir' in text or 'KANON_JUDGE_HIDDEN_DIR' in text
                or re.search(r'\bCommand\s+.*\btimed\s+out\b', text, re.I)):
            return None
        residual = re.sub(r'(?<![\w./\\-])solution(?:/(?!\.{1,2}(?:[^A-Za-z0-9._-]|$))[A-Za-z0-9._-]+)+',
                          'solution', text)
        residual = re.sub(r'(?<=\S) / (?=\S)', ' ', residual)
        if '/' in residual:
            return None
        return text
    return sanitize_diagnostics(public_value(raw))


def _direction(value: str) -> None:
    if value not in ('higher', 'lower'):
        raise ContractError('metric direction must be higher or lower')


def _case_counts(passed: int | None, total: int | None) -> None:
    if (passed is not None and passed < 0) or (total is not None and total < 0):
        raise ContractError('negative case count')
    if passed is not None and total is not None and passed > total:
        raise ContractError('passed_cases exceeds total_cases')


@dataclass(frozen=True)
class EvaluatorReportMapping(Contract):
    rows: str
    case_name: str
    correctness: str
    complete: str
    static_checked: str
    device_enabled: str
    score: str
    metric: str
    direction: str
    profiler: str | None = None

    def _check(self) -> None:
        for name, value in vars(self).items():
            if value is not None:
                require_non_empty_str(value, name)
        _direction(self.direction)


@dataclass(frozen=True)
class EvaluatorManifest(Contract):
    backend: str
    command: tuple[str, ...]
    required_cases: tuple[str, ...]
    fixed_inputs: dict[str, str]
    report: EvaluatorReportMapping
    cwd: str = '.'
    schema: str = EVALUATOR_SCHEMA
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        if self.schema != EVALUATOR_SCHEMA or self.backend not in ('ascend', 'cuda'):
            raise ContractError('unsupported evaluator schema or backend')
        if not self.command or not self.command[0].strip() or not any('{candidate}' in arg for arg in self.command):
            raise ContractError('command must evaluate {candidate}')
        if not 1 <= len(self.required_cases) <= 10000 or len(set(self.required_cases)) != len(self.required_cases):
            raise ContractError('expected 1..10000 unique required cases')
        for name in self.required_cases:
            require_non_empty_str(name, 'required_cases')
        relative_path(self.cwd, 'cwd')
        if not self.fixed_inputs:
            raise ContractError('fixed_inputs is empty')
        for name, digest in self.fixed_inputs.items():
            relative_path(name, 'fixed_inputs')
            require_sha256(digest, name)

    def verify_fixed_inputs(self, root: Path) -> None:
        self.validate()
        root = root.resolve()
        if not (root / self.cwd).resolve().is_relative_to(root):
            raise ContractError('cwd escapes task root')
        for name, expected in self.fixed_inputs.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != expected:
                raise ContractError(f'missing, escaped or changed fixed input: {name}')


@dataclass(frozen=True)
class EvalCaseResult(Contract):
    case_name: str
    passed: bool
    latency_us: float | None = None
    baseline_us: float | None = None
    speedup: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    candidate_us: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'diagnostics', sanitize_diagnostics(self.diagnostics))
        super().__post_init__()

    def _check(self) -> None:
        require_non_empty_str(self.case_name, 'case_name')
        if any(v is not None and v < 0 for v in (self.candidate_us, self.latency_us, self.baseline_us, self.speedup)):
            raise ContractError('negative case measurement')
        if self.diagnostics != sanitize_diagnostics(self.diagnostics):
            raise ContractError('unsafe diagnostics')


def _put(target: dict[str, Any], path: str, value: Any) -> None:
    *parents, key = path.split('.')
    for part in parents:
        child = target.setdefault(part, {})
        if not isinstance(child, dict):
            raise ContractError(f'overlapping report mapping: {path}')
        target = child
    if key in target:
        raise ContractError(f'duplicate report mapping: {path}')
    target[key] = value


def _required_evidence():
    # Required fields following optional score retain their positional constructor slots.
    raise ContractError('missing required evaluator evidence')


@dataclass(frozen=True)
class EvalResult(Contract):
    complete: bool
    static_checked: bool
    device_enabled: bool
    metric_name: str
    score: float | None = None
    direction: str = field(default_factory=_required_evidence)
    cases: tuple[EvalCaseResult, ...] = field(default_factory=_required_evidence)
    runtime_attestation: dict[str, Any] = field(default_factory=_required_evidence)
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        _direction(self.direction)
        require_non_empty_str(self.metric_name, 'metric_name')
        if self.complete and type(self.score) is not float:
            raise ContractError('complete result requires a finite float score')
        if len({c.case_name for c in self.cases}) != len(self.cases) or (self.complete and not self.cases):
            raise ContractError('invalid evaluator case coverage')

    def to_external_report_dict(self, mapping: EvaluatorReportMapping | None = None) -> dict[str, Any]:
        self.validate()
        if mapping is None:
            mapping = EvaluatorReportMapping('cases', 'case_name', 'passed', 'complete', 'static_checked',
                                             'device_enabled', 'score', self.metric_name, self.direction)
        mapping.validate()
        if (mapping.metric, mapping.direction) != (self.metric_name, self.direction):
            raise ContractError('result metric does not match manifest')
        rows = []
        for case in self.cases:
            row: dict[str, Any] = {}
            _put(row, mapping.case_name, case.case_name)
            _put(row, mapping.correctness, case.passed)
            if case.diagnostics:
                _put(row, mapping.profiler or 'profiler', sanitize_diagnostics(case.diagnostics))
            rows.append(row)
        raw: dict[str, Any] = {'schema_version': SCHEMA_VERSION}
        _put(raw, mapping.rows, rows)
        for name in ('complete', 'static_checked', 'device_enabled', 'score'):
            _put(raw, getattr(mapping, name), getattr(self, name))
        return raw


@dataclass(frozen=True)
class EvalReceipt(Contract):
    evaluator_manifest_sha256: str
    candidate_sha256: str
    raw_report_sha256: str
    result_digest: str
    all_passed: bool
    score: float | None = None
    metric_name: str = field(default_factory=_required_evidence)
    direction: str = field(default_factory=_required_evidence)
    evaluated_at: str = field(default_factory=_required_evidence)
    isolated_judge: bool = field(default_factory=_required_evidence)
    schema_version: int = SCHEMA_VERSION
    passed_cases: int | None = None
    total_cases: int | None = None
    detected_language: str | None = None
    cases: tuple[dict[str, Any], ...] = ()
    native_build: dict[str, Any] | None = None
    trial_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.trial_digest is None:
            data.pop('trial_digest')
        return data

    def _check(self) -> None:
        if self.trial_digest is not None:
            require_sha256(self.trial_digest, 'trial_digest')
        for name in ('evaluator_manifest_sha256', 'candidate_sha256', 'raw_report_sha256', 'result_digest'):
            require_sha256(getattr(self, name), name)
        _direction(self.direction)
        require_non_empty_str(self.metric_name, 'metric_name')
        if self.all_passed and type(self.score) is not float:
            raise ContractError('passing receipt requires a finite float score')
        require_non_empty_str(self.evaluated_at, 'evaluated_at')
        _case_counts(self.passed_cases, self.total_cases)
        if (self.all_passed and self.passed_cases is not None and self.total_cases is not None
                and self.passed_cases != self.total_cases):
            raise ContractError('passing receipt requires all cases to pass')
        if self.detected_language is not None:
            require_non_empty_str(self.detected_language, 'detected_language')


@dataclass(frozen=True)
class ConfirmationSummary(Contract):
    run_id: str
    best_round: int
    best_candidate_sha256: str
    requested_runs: int
    all_passed: bool
    median_score: float | None
    scores: tuple[float, ...]
    raw_report_sha256s: tuple[str, ...]
    min_above_one: bool
    meets_threshold: bool
    speedup_threshold: float | None = None
    evaluator_sha256: str | None = None
    schema_version: int = SCHEMA_VERSION
    completed_runs: int | None = None
    passed_runs: int | None = None
    direction: str = 'higher'

    @staticmethod
    def score_meets_threshold(score: float, threshold: float | None, direction: str) -> bool:
        if threshold is None:
            return True
        return score >= threshold - 1e-12 if direction == 'higher' else score <= threshold + 1e-12

    def _check(self) -> None:
        if self.direction not in ('higher', 'lower'):
            raise ContractError('invalid confirmation direction')
        require_non_empty_str(self.run_id, 'run_id')
        require_sha256(self.best_candidate_sha256, 'best_candidate_sha256')
        if self.evaluator_sha256 is not None:
            require_sha256(self.evaluator_sha256, 'evaluator_sha256')
        if self.best_round < 1 or self.requested_runs < 1:
            raise ContractError('confirmation requires a round and a positive run count')
        for digest in self.raw_report_sha256s:
            require_sha256(digest, 'raw_report_sha256s')
        passed, completed = len(self.scores), len(self.raw_report_sha256s)
        if not passed <= completed <= self.requested_runs:
            raise ContractError('confirmation coverage disagrees with requested_runs')
        if self.passed_runs not in (None, passed) or self.completed_runs not in (None, completed):
            raise ContractError('confirmation counts disagree with trial evidence')
        if self.all_passed and (passed != self.requested_runs or completed != self.requested_runs
                                or self.median_score is None):
            raise ContractError('passing confirmation requires all trials and a median')
        if (self.all_passed and self.median_score is not None and not math.isclose(
                self.median_score, float(median(self.scores)), rel_tol=1e-9, abs_tol=1e-12)):
            raise ContractError('confirmation median disagrees with scores')
        if not self.all_passed and self.median_score is not None:
            raise ContractError('failed or incomplete confirmation cannot have a median')
        if not self.all_passed and self.meets_threshold:
            raise ContractError('failed confirmation cannot meet threshold')
        if self.speedup_threshold is not None and self.all_passed:
            expected = self.score_meets_threshold(self.median_score, self.speedup_threshold, self.direction)
            if self.meets_threshold != expected:
                raise ContractError('meets_threshold disagrees with median_score and speedup_threshold')


REQUIRED_PROSE_FIELDS = ('hypothesis', 'review_summary', 'next_direction', 'profile_bottleneck')


@dataclass(frozen=True)
class TokenUsage(Contract):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    def _check(self) -> None:
        if min(vars(self).values()) < 0:
            raise ContractError('negative token count')


@dataclass(frozen=True)
class RoundProse(Contract):
    hypothesis: str
    review_summary: str
    next_direction: str
    profile_bottleneck: str | None

    def validate(self, strict_commit: bool = True) -> None:
        super().validate()
        if strict_commit:
            for name in REQUIRED_PROSE_FIELDS:
                require_non_empty_str(getattr(self, name), name)


# This is the persisted digest preimage. Projection metadata is not a new evidence identity.
_RECEIPT_CORE = ('evaluator_manifest_sha256', 'candidate_sha256', 'raw_report_sha256', 'result_digest',
                 'all_passed', 'score', 'metric_name', 'direction', 'evaluated_at', 'isolated_judge',
                 'schema_version')


def round_evidence_digest(run_id: str, round_index: int, attempt: int, candidate_sha256: str,
                          prose: RoundProse, eval_receipt: EvalReceipt) -> str:
    eval_receipt.validate()
    core = {k: getattr(eval_receipt, k) for k in _RECEIPT_CORE}
    # Keep the preimage of previously committed rounds byte-for-byte unchanged.
    if eval_receipt.trial_digest is not None:
        core['trial_digest'] = eval_receipt.trial_digest
    return sha256_json({'run_id': run_id, 'round_index': round_index, 'attempt': attempt,
                        'candidate_sha256': candidate_sha256, 'prose': prose.to_dict(),
                        'eval_receipt': core})


@dataclass(frozen=True)
class RoundAttempt(Contract):
    run_id: str
    round_index: int
    attempt: int
    candidate_sha256: str
    candidate_relpath: str
    prose: RoundProse
    eval_receipt: EvalReceipt
    tokens: TokenUsage
    status: str
    started_at: str
    finished_at: str | None
    evidence_digest: str
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.eval_receipt.trial_digest is None:
            data['eval_receipt'].pop('trial_digest')
        return data

    def _check(self) -> None:
        require_non_empty_str(self.run_id, 'run_id')
        if min(self.round_index, self.attempt) < 1:
            raise ContractError('round and attempt start at one')
        if self.status not in ('staged', 'committed', 'aborted', 'failed'):
            raise ContractError('unknown attempt status')
        relative_path(self.candidate_relpath, 'candidate_relpath')
        require_sha256(self.candidate_sha256, 'candidate_sha256')
        if self.eval_receipt.candidate_sha256 != self.candidate_sha256:
            raise ContractError('receipt belongs to another candidate')
        require_non_empty_str(self.started_at, 'started_at')
        if self.finished_at is not None or self.status != 'staged':
            require_non_empty_str(self.finished_at, 'finished_at')
        # Existing ledger rows can predate the required profile observation.
        if self.status == 'committed':
            for name in ('hypothesis', 'review_summary', 'next_direction'):
                require_non_empty_str(getattr(self.prose, name), name)
        expected = round_evidence_digest(self.run_id, self.round_index, self.attempt, self.candidate_sha256,
                                         self.prose, self.eval_receipt)
        if self.evidence_digest != expected:
            raise ContractError('round evidence digest mismatch')


@dataclass(frozen=True)
class RoundRecord(RoundAttempt):
    parent_round: int | None = None
    parent_label: str | None = None
    language: str | None = None
    passed_cases: int | None = None
    total_cases: int | None = None
    cases: tuple[dict[str, Any], ...] = ()
    metrics: dict[str, Any] | None = None

    def _check(self) -> None:
        super()._check()
        if self.status != 'committed':
            raise ContractError('only committed attempts belong in rounds.jsonl')
        if self.metrics is not None and not isinstance(self.metrics, dict):
            raise ContractError('metrics must be an object')
        trials = (self.metrics or {}).get('trial_receipts')
        if trials is not None or self.eval_receipt.trial_digest is not None:
            if not isinstance(trials, list) or len(trials) != 3 or sha256_json(trials) != self.eval_receipt.trial_digest:
                raise ContractError('round trial evidence digest mismatch')
        if self.parent_round is not None and self.parent_round < 0:
            raise ContractError('negative parent_round')
        for name in ('parent_label', 'language'):
            value = getattr(self, name)
            if value is not None:
                require_non_empty_str(value, name)
        _case_counts(self.passed_cases, self.total_cases)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if data.get('metrics') is None:
            data.pop('metrics', None)
        return data


def verify_round_record(record: RoundRecord) -> None:
    if not isinstance(record, RoundRecord):
        raise ContractError('expected committed round record')
    record.validate()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ContractError('duplicate JSON field')
    return obj


def load_committed_rounds(path: Path) -> list[RoundRecord]:
    records: list[RoundRecord] = []
    seen: set[tuple[str, int]] = set()
    try:
        stream = path.open(encoding='utf-8')
    except FileNotFoundError:
        return records
    with stream:
        for i, line in enumerate(stream, 1):
            try:
                record = RoundRecord.from_dict(json.loads(line, object_pairs_hook=_unique_object))
                key = (record.run_id, record.round_index)
                if key in seen:
                    raise ContractError('duplicate committed round')
            except ValueError as exc:
                raise ContractError(f'{path}:{i}: {exc}') from exc
            seen.add(key)
            records.append(record)
    return records


_LEDGER_LOCKS_GUARD = threading.Lock()
_LEDGER_LOCKS: dict[Path, tuple[LockType, int]] = {}


@contextmanager
def _ledger_lock(path: Path):
    key = path.resolve()
    with _LEDGER_LOCKS_GUARD:
        lock, users = _LEDGER_LOCKS.get(key, (None, 0))
        if lock is None:
            lock = threading.Lock()
        # Count waiters before releasing the guard so they all use the same lock.
        _LEDGER_LOCKS[key] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _LEDGER_LOCKS_GUARD:
            _, users = _LEDGER_LOCKS[key]
            if users == 1:
                del _LEDGER_LOCKS[key]
            else:
                _LEDGER_LOCKS[key] = (lock, users - 1)


def commit_round_record(path: Path, record: RoundRecord) -> None:
    '''Publish a complete ledger snapshot under a stable sibling lock.'''
    verify_round_record(record)
    record.prose.validate(strict_commit=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _ledger_lock(path), path.with_name(path.name + '.lock').open('a+b') as lock:
        os.lockf(lock.fileno(), os.F_LOCK, 0)
        records = load_committed_rounds(path)
        if any((r.run_id, r.round_index) == (record.run_id, record.round_index) for r in records):
            raise ContractError('round already committed')
        records.append(record)
        atomic_write_text(path, ''.join(canonical_json(r.to_dict()) + '\n' for r in records))


@dataclass(frozen=True)
class TensorConstraint(Contract):
    name: str
    dtype: str
    shape: tuple[int | str, ...]
    layout: str = 'contiguous'
    dynamic_dims: dict[str, tuple[int, int]] | None = None

    def _check(self) -> None:
        for name in ('name', 'dtype', 'layout'):
            require_non_empty_str(getattr(self, name), name)
        symbols = set()
        for dim in self.shape:
            if isinstance(dim, str):
                symbols.add(require_non_empty_str(dim, 'shape symbol'))
            elif dim < 0:
                raise ContractError('use a bounded symbol for a dynamic dimension')
        bounds = self.dynamic_dims or {}
        if symbols != bounds.keys():
            raise ContractError('dynamic_dims must bound exactly the shape symbols')
        for low, high in bounds.values():
            if not 0 <= low <= high:
                raise ContractError('invalid dynamic dimension bounds')


def _version_key(value: str) -> tuple[int, ...]:
    parts = parse_sdk_version(value)
    while len(parts) > 1 and parts[-1] == 0:
        parts = parts[:-1]
    return parts


@dataclass(frozen=True)
class ChipCannCompat(Contract):
    chip: str
    cann_min: str
    cann_max: str | None = None
    arch: str = 'x86_64'

    def _check(self) -> None:
        require_non_empty_str(self.chip, 'chip')
        require_non_empty_str(self.arch, 'arch')
        low = _version_key(self.cann_min)
        if not low:
            raise ContractError('expected numeric SDK lower bound')
        if self.cann_max is not None:
            high = _version_key(self.cann_max)
            if not high or low > high:
                raise ContractError('invalid SDK upper bound')

    def compatibility_key(self) -> tuple[str, tuple[int, ...], tuple[int, ...] | None, str]:
        return (normalize_chip_name(self.chip), _version_key(self.cann_min),
                None if self.cann_max is None else _version_key(self.cann_max), self.arch)

    def matches(self, chip: str, sdk_version: str, arch: str | None = None) -> bool:
        version = _version_key(sdk_version)
        return (normalize_chip_name(chip) == normalize_chip_name(self.chip)
                and (arch is None or self.arch == arch) and version >= _version_key(self.cann_min)
                and (self.cann_max is None or version <= _version_key(self.cann_max)))


@dataclass(frozen=True)
class OpContract(Contract):
    contract_id: str
    operator_name: str
    aten_target: str
    inputs: tuple[TensorConstraint, ...]
    outputs: tuple[TensorConstraint, ...]
    attrs: dict[str, Any]
    compat: ChipCannCompat
    tolerance: dict[str, float]
    candidate_sha256: str | None = None
    fallback_policy: str = 'fail_closed_in_verify'
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        for name in ('contract_id', 'operator_name', 'aten_target'):
            require_non_empty_str(getattr(self, name), name)
        for tensors in (self.inputs, self.outputs):
            if not tensors or len({t.name for t in tensors}) != len(tensors):
                raise ContractError('expected nonempty, uniquely named tensors')
        check_tolerance(self.tolerance)
        if self.candidate_sha256 is not None:
            require_sha256(self.candidate_sha256, 'candidate_sha256')
        if self.fallback_policy != 'fail_closed_in_verify':
            raise ContractError('unsafe fallback policy')


@dataclass(frozen=True)
class ApplyRuntimeReport(Contract):
    contract_id: str
    worker_pid: int
    loaded_candidate_sha256: str
    hit_count: int
    fallback_count: int
    fallback_reasons: tuple[str, ...]
    verified_at: str
    schema_version: int = SCHEMA_VERSION
    capturing_calls: int = 0
    outputs_verified: bool = False

    def _check(self) -> None:
        require_non_empty_str(self.contract_id, 'contract_id')
        require_sha256(self.loaded_candidate_sha256, 'loaded_candidate_sha256')
        require_non_empty_str(self.verified_at, 'verified_at')
        if self.worker_pid <= 0 or min(self.hit_count, self.fallback_count, self.capturing_calls) < 0:
            raise ContractError('invalid worker identity or counters')
        if bool(self.fallback_count) != bool(self.fallback_reasons):
            raise ContractError('fallback count and reasons disagree')
        for reason in self.fallback_reasons:
            require_non_empty_str(reason, 'fallback reason')

    def validate_certification(self, expected_candidate_sha256: str) -> None:
        self.validate()
        require_sha256(expected_candidate_sha256, 'expected_candidate_sha256')
        if self.loaded_candidate_sha256 != expected_candidate_sha256:
            raise ContractError('worker loaded a different candidate')
        if not self.outputs_verified:
            raise ContractError('certification requires verify_outputs=True')
        if self.hit_count + self.capturing_calls <= 0 or self.fallback_count != 0:
            raise ContractError('certification requires actual candidate hits and zero fallbacks')


BOARD_TYPES = frozenset({'suite_progress', 'comparison_matrix', 'ablation_diff', 'kdist_heatmap',
                         'hotspot_hub', 'e2e_hub', 'e2e_eval', 'vllm_profile'})
OPTIMIZATION_BOARD_TYPES = frozenset({'suite_progress', 'comparison_matrix', 'ablation_diff', 'hotspot_hub'})
EXPERIMENT_STATUSES = frozenset({'planned', 'running', 'paused', 'stale', 'completed', 'failed',
                                 'interrupted', 'cancelled', 'archived'})
EXPERIMENT_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{2,95}$')
_RESERVED_SUFFIX = re.compile(r'-(?:v\d+(?:\.\d+)?|a\d+|retry\d*)$', re.I)


def _experiment_id(value: str) -> None:
    if not EXPERIMENT_ID_RE.fullmatch(value) or _RESERVED_SUFFIX.search(value):
        raise ContractError('invalid or attempt-specific experiment_id')


def _projection(experiment_id: str, revision: int, updated_at: str) -> None:
    _experiment_id(experiment_id)
    if revision < 0:
        raise ContractError('negative revision')
    require_non_empty_str(updated_at, 'updated_at')


@dataclass(frozen=True)
class RoundEvidenceSpec(Contract):
    required: bool
    carrier: str | None = None
    exempt_reason: str | None = None

    def _check(self) -> None:
        if self.required:
            require_non_empty_str(self.carrier, 'carrier')
            if self.exempt_reason is not None:
                raise ContractError('required evidence cannot be exempt')
        else:
            require_non_empty_str(self.exempt_reason, 'exempt_reason')
            if self.carrier is not None:
                raise ContractError('exempt evidence cannot declare a carrier')

    def validate_for(self, board_type: str, sync_adapter: str, budget_rounds: int,
                     detail_tables: Mapping[str, Any]) -> None:
        self.validate()
        if board_type not in BOARD_TYPES or type(budget_rounds) is not int or budget_rounds < 0:
            raise ContractError('invalid board type or budget_rounds')
        if not self.required:
            snapshot = (board_type, sync_adapter) == ('kdist_heatmap', 'kdist_snapshot')
            if board_type in OPTIMIZATION_BOARD_TYPES or (budget_rounds > 0 and not snapshot):
                raise ContractError('board may not opt out of round evidence')
            return
        if self.carrier == 'primary_rows' and board_type != 'hotspot_hub':
            return
        if self.carrier == 'child_pages' and board_type == 'hotspot_hub':
            return
        prefix = 'detail_tables:'
        if self.carrier and self.carrier.startswith(prefix):
            table = self.carrier[len(prefix):]
            if table.strip() and table in detail_tables:
                return
        raise ContractError('unsupported or undeclared round evidence carrier')


@dataclass(frozen=True)
class ExperimentSpec(Contract):
    experiment_id: str
    visibility: str
    sync_adapter: str
    created_at: str
    header: dict[str, Any]
    motivation: dict[str, Any]
    config: dict[str, Any]
    body: dict[str, Any]
    schema_version: int = SCHEMA_VERSION

    @property
    def round_evidence(self) -> RoundEvidenceSpec:
        return RoundEvidenceSpec.from_dict(self.body.get('round_evidence'))

    def _check(self) -> None:
        _experiment_id(self.experiment_id)
        if self.visibility not in ('official', 'scratch'):
            raise ContractError('invalid visibility')
        require_non_empty_str(self.sync_adapter, 'sync_adapter')
        require_non_empty_str(self.created_at, 'created_at')
        if not self.header or not self.motivation:
            raise ContractError('header and motivation must not be empty')
        tables = self.body.get('detail_tables', {})
        if not isinstance(tables, dict):
            raise ContractError('detail_tables must declare tables by id')
        board = require_non_empty_str(self.body.get('board_type'), 'board_type')
        self.round_evidence.validate_for(board, self.sync_adapter, self.config.get('budget_rounds'), tables)


def _completed_e2e_ops(config, items):
    # Designated operators can use control keys distinct from their sealed contract IDs.
    aliases = {}
    for op in config.get('ops') or ():
        contract = (op.get('discovery_result') or {}).get('contract', {})
        options = op.get('workload', {}).get('contract_options', {})
        cid = (contract.get('contract_id') or op.get('contract_options', {}).get('contract_id')
               or options.get('contract_id'))
        if op.get('item_key') and cid:
            aliases[op['item_key']] = cid
    return {aliases.get(item['item_key'], item['item_key']) for item in items
            if item['status'] in ('completed', 'settled', 'done')}


def _e2e_workload_ids(config, workload):
    ids = config.get('workload_ids')
    windows = config.get('workloads') or workload.get('workloads')
    if not ids and windows:
        if not isinstance(windows, list) or not all(isinstance(w, dict) for w in windows):
            raise ContractError('expected workload objects')
        ids = [w.get('workload_id') for w in windows]
    ids = ids or workload.get('workload_ids') or []
    if not isinstance(ids, list):
        raise ContractError('expected workload_ids list')
    return {require_non_empty_str(wid, 'workload_id') for wid in ids}


def _check_e2e_metrics(config, row, automatic):
    for metric in ('e2e_speedup', 'tpot_speedup', 'ttft_speedup'):
        key = 'min_' + metric
        minimum = config.get(key)
        if minimum is None and not (metric == 'e2e_speedup' and (automatic or metric in row)):
            continue
        speedup = require_finite_number(row.get(metric), metric)
        if metric == 'e2e_speedup' and speedup <= (1 if automatic else 0):
            raise ContractError('insufficient e2e_speedup')
        if minimum is not None and speedup < require_finite_number(minimum, key) - 1e-9:
            raise ContractError(f'{metric} below {key}')

    def pass_ratios(name):
        key = 'pass_' + name + 's'
        if key not in row:
            return []
        values = row[key]
        if not isinstance(values, list) or not values:
            raise ContractError(f'expected nonempty {key}')
        return [require_finite_number(value, key) for value in values]

    def ratios(name):
        values = [require_finite_number(row[k], k) for k in (name, 'worst_pass_' + name) if k in row]
        if not values:
            raise ContractError(f'missing {name}')
        return values + pass_ratios(name)

    min_tp = config.get('min_throughput_ratio', 1.0 if automatic else None)
    max_tail = config.get('max_tail_regression_ratio', 1.15 if automatic else None)
    if (min_tp is not None and
            min(ratios('throughput_ratio')) < require_finite_number(min_tp, 'min_throughput_ratio') - 1e-9):
        raise ContractError('throughput_ratio below min_throughput_ratio')
    if (max_tail is not None and
            max(ratios('tail_regression_ratio')) > require_finite_number(max_tail, 'max_tail_regression_ratio') + 1e-9):
        raise ContractError('tail_regression_ratio above max_tail_regression_ratio')

    limit = config.get('max_fallback_overhead_ratio')
    if limit is not None:
        limit = require_finite_number(limit, 'max_fallback_overhead_ratio')
        costs = pass_ratios('fallback_overhead_ratio')
        if 'fallback_overhead_ratio' in row:
            costs.append(require_finite_number(row['fallback_overhead_ratio'], 'fallback_overhead_ratio'))
        if any(abs(cost) > limit + 1e-9 for cost in costs):
            raise ContractError('fallback_overhead_ratio exceeds max_fallback_overhead_ratio')
    for key in ('paired_gain', 'paired_over_fallback'):
        evidence = row.get(key, {})
        if not isinstance(evidence, dict) or any(
                not isinstance(entry, dict) or entry.get('passed') is not True for entry in evidence.values()):
            raise ContractError(f'invalid or failed {key}')

    g1_allowed = config.get('accuracy_gate') == 'g1_or_g2' and row.get('g1_pass') is True
    if (automatic or config.get('accuracy_gate') is not None or 'bit_exact' in row) and not (
            row.get('bit_exact') is True or g1_allowed):
        raise ContractError('workload accuracy gate failed')


def validate_e2e_completion(spec: ExperimentSpec, conclusions: Any, items: Sequence[Mapping[str, Any]]) -> None:
    """Bind a successful three-arm verdict to the frozen experiment and its completed operators."""
    if spec.body['board_type'] != 'e2e_eval':
        return
    if not isinstance(conclusions, dict) or not isinstance(conclusions.get('three_arm'), dict):
        raise ContractError('completed E2E experiment requires a three_arm verdict')
    arms = conclusions['three_arm']
    bundle = conclusions.get('patch_bundle')
    evidence = spec.round_evidence
    config = spec.config
    workload = config.get('workload') or {}
    if not isinstance(workload, dict):
        raise ContractError('expected workload object')
    frozen_workloads = _e2e_workload_ids(config, workload)
    frozen_matrices = [source['matrix_sha256'] for source in (config, workload)
                       if source.get('matrix_sha256') is not None]
    automatic = bool(config.get('auto') or config.get('final_serving_confirm') is True
                     or frozen_matrices or 'matrix_sha256' in conclusions)
    bundle_required = automatic or bool(config.get('ops'))
    # Certification-only reports for pre-sealed bundles originally omitted both fields.
    presealed = (evidence.exempt_reason == 'pre-sealed bundle certification' and not items
                 and not bundle_required and isinstance(bundle, dict)
                 and 'manifest_sha256' not in bundle and 'rejection_reasons' not in arms
                 and 'result_sha256' not in conclusions)
    if arms.get('certified') is not True or (not presealed and arms.get('rejection_reasons') != []):
        raise ContractError('three_arm must be certified with no rejection_reasons')
    if conclusions.get('failed_ops'):
        raise ContractError('completed E2E experiment cannot contain failed_ops')

    limit = config.get('max_fallback_overhead_ratio')
    if 'fallback_overhead_pct' in arms or (not presealed and limit is not None):
        overhead = require_finite_number(arms.get('fallback_overhead_pct'), 'fallback_overhead_pct')
        if (limit is not None and
                abs(overhead) > require_finite_number(limit, 'max_fallback_overhead_ratio') * 100 + 1e-4):
            raise ContractError('fallback_overhead_pct exceeds max_fallback_overhead_ratio')

    if automatic:
        matrix = require_sha256(conclusions.get('matrix_sha256'), 'matrix_sha256')
        if any(matrix != frozen for frozen in frozen_matrices):
            raise ContractError('matrix_sha256 differs from frozen workload')
    if automatic or 'result_sha256' in conclusions:
        require_sha256(conclusions.get('result_sha256'), 'result_sha256')
    if config.get('final_serving_confirm') is True:
        if conclusions.get('final_serving_confirm') is not True:
            raise ContractError('final_serving_confirm required')
        final = require_sha256(conclusions.get('final_confirmation_digest'), 'final_confirmation_digest')
        selection = require_sha256(conclusions.get('selection_comparison_digest'), 'selection_comparison_digest')
        if final == selection:
            raise ContractError('final_confirmation_digest must differ from selection_comparison_digest')

    if evidence.carrier != 'primary_rows' or frozen_workloads or 'workload_rows' in conclusions:
        rows = conclusions.get('workload_rows')
        if not isinstance(rows, list) or not rows:
            raise ContractError('completed E2E experiment requires nonempty workload_rows')
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or row.get('passed') is not True or row.get('rejection_reasons', []) != []:
                raise ContractError('all workload_rows must pass with no rejection_reasons')
            if frozen_workloads:
                seen.add(require_non_empty_str(row.get('workload_id'), 'workload_id'))
            _check_e2e_metrics(config, row, automatic)
        if frozen_workloads and (seen != frozen_workloads or len(seen) != len(rows)):
            raise ContractError('workload_rows must cover each frozen workload_id exactly once')

    if bundle_required or 'patch_bundle' in conclusions:
        if not isinstance(bundle, dict):
            raise ContractError('patch_bundle must be an object')
        require_sha256(bundle.get('bundle_sha256'), 'bundle_sha256')
        if not presealed:
            require_sha256(bundle.get('manifest_sha256'), 'manifest_sha256')
        ops = bundle.get('ops')
        if not isinstance(ops, list) or not ops or not all(isinstance(op, str) and op.strip() for op in ops):
            raise ContractError('patch_bundle requires nonempty operator names')
        if len(set(ops)) != len(ops):
            raise ContractError('duplicate patch_bundle operator')
        if not presealed and not set(ops) <= _completed_e2e_ops(config, items):
            raise ContractError('patch_bundle operator lacks a completed item')


@dataclass(frozen=True)
class ExperimentState(Contract):
    experiment_id: str
    revision: int
    lease_epoch: int
    status: str
    status_reason: str | None
    active_attempt_id: str | None
    attempt_count: int
    heartbeat_at: str | None
    heartbeat_ttl_seconds: int
    updated_at: str
    kpis: dict[str, Any]
    headline_metric: dict[str, Any] | None
    schema_version: int = SCHEMA_VERSION
    progress: dict[str, Any] | None = None
    confirmation: dict[str, Any] | None = None

    def _check(self) -> None:
        _projection(self.experiment_id, self.revision, self.updated_at)
        if self.status not in EXPERIMENT_STATUSES:
            raise ContractError('unknown experiment status')
        if min(self.lease_epoch, self.attempt_count) < 0 or self.heartbeat_ttl_seconds < 1:
            raise ContractError('invalid lease, attempt count or heartbeat TTL')


def _resume_settings(features: Mapping[str, bool | int]) -> tuple[dict[str, bool], int]:
    '''Separate the confirmation count (absent means disabled) from strictly boolean flags.'''
    if not isinstance(features, Mapping):
        raise ContractError('expected a feature mapping')
    flags: dict[str, bool] = {}
    runs = 0
    for key, value in features.items():
        require_non_empty_str(key, 'feature name')
        if key == 'confirmation_runs':
            if type(value) is not int or value < 0:
                raise ContractError('confirmation_runs must be a nonnegative integer')
            runs = value
        elif type(value) is bool:
            flags[key] = value
        else:
            raise ContractError(f'{key}: expected a boolean feature')
    return flags, runs


@dataclass(frozen=True)
class ExperimentCheckpoint(Contract):
    experiment_id: str
    revision: int
    lease_epoch: int
    kop_features: dict[str, bool | int]
    knowledge_pack_digest: str | None
    updated_at: str
    items: dict[str, dict[str, Any]]
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        _projection(self.experiment_id, self.revision, self.updated_at)
        if self.lease_epoch < 0:
            raise ContractError('negative lease epoch')
        _resume_settings(self.kop_features)
        if self.knowledge_pack_digest is not None:
            require_sha256(self.knowledge_pack_digest, 'knowledge_pack_digest')

    def assert_compatible_resume(self, requested_features: Mapping[str, bool | int],
                                 requested_knowledge_digest: str | None) -> None:
        self.validate()
        locked, runs = _resume_settings(self.kop_features)
        requested, requested_runs = _resume_settings(requested_features)
        if requested != locked or requested_knowledge_digest != self.knowledge_pack_digest:
            raise ContractError('resume would change locked features or knowledge pack')
        if runs != 0 and requested_runs != runs:
            raise ContractError('resume would change an enabled confirmation count')


@dataclass(frozen=True)
class ExperimentBody(Contract):
    experiment_id: str
    revision: int
    updated_at: str
    primary_rows: tuple[dict[str, Any], ...]
    detail_tables: dict[str, tuple[dict[str, Any], ...]]
    conclusions: tuple[str, ...]
    schema_version: int = SCHEMA_VERSION

    def _check(self) -> None:
        _projection(self.experiment_id, self.revision, self.updated_at)

    def validate_against_spec(self, spec: ExperimentSpec, strict_terminal: bool = False) -> None:
        self.validate()
        spec.validate()
        if self.experiment_id != spec.experiment_id:
            raise ContractError('body belongs to another experiment')
        if self.detail_tables.keys() - spec.body.get('detail_tables', {}).keys():
            raise ContractError('body contains undeclared detail table')
        evidence = spec.round_evidence
        if not evidence.required:
            return
        rows = list(self.primary_rows)
        if evidence.carrier == 'child_pages':
            rows = []
            for hub_row in self.primary_rows:
                child = hub_row.get('child_page')
                child_rows = child.get('primary_rows') if isinstance(child, dict) else None
                if not isinstance(child_rows, list) or (strict_terminal and not child_rows):
                    raise ContractError('missing child page rows')
                rows.extend(child_rows)
        elif evidence.carrier and evidence.carrier.startswith('detail_tables:'):
            table = evidence.carrier.split(':', 1)[1]
            rows = list(self.detail_tables.get(table, ()))
        if strict_terminal and not rows:
            raise ContractError('empty terminal evidence carrier')
        seen: set[tuple[str, int]] = set()
        for row in rows:
            rounds = row.get('rounds') if isinstance(row, dict) else None
            if not isinstance(rounds, list) or (strict_terminal and not rounds):
                raise ContractError('carrier row missing round evidence')
            for expected_index, data in enumerate(rounds, 1):
                record = RoundRecord.from_dict(data)
                key = (record.run_id, record.round_index)
                if key in seen:
                    raise ContractError('duplicate projected round')
                if strict_terminal and (record.round_index != expected_index or record.run_id != rounds[0]['run_id']):
                    raise ContractError('nonconsecutive or mixed terminal rounds')
                seen.add(key)


def assert_projection_revision_consistent(state: ExperimentState, checkpoint: ExperimentCheckpoint,
                                          body: ExperimentBody) -> None:
    for projection in (state, checkpoint, body):
        projection.validate()
        if (projection.experiment_id, projection.revision) != (state.experiment_id, state.revision):
            raise ContractError('mixed experiment or revision in projection')
