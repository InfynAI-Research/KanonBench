"""Manifest verification, chip catalog, and subset/stratum queries."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.common.hardware import normalize_chip_name
from kanon_bench.paths import manifests_dir

SUPPORTED_CHIPS = ('ascend910b', 'ascend910c', 'ascend950')
SUPPORTED_SUBSETS = ('smoke', 'lite', 'core', 'full')
STRATA = ('L1', 'L2', 'L3', 'L4')


@dataclass(frozen=True)
class OperatorInfo:
    operator: str
    chip: str
    suite_id: str
    rank: int
    stratum: str
    stratum_label: str
    category: str
    global_time_pct: float
    num_cases: int
    median_case_us: float | None
    regime: str
    schema: str
    in_place: bool


def canonical_chip(chip: str) -> str:
    norm = normalize_chip_name(chip)
    if norm not in SUPPORTED_CHIPS:
        raise ContractError(
            f'Unsupported chip {chip!r}. Expected one of: {", ".join(SUPPORTED_CHIPS)} '
            '(aliases like 910b, 910c, 950pr are also accepted).'
        )
    return norm


def load_chips_index(base_dir: Path | None = None) -> dict[str, Any]:
    directory = Path(base_dir).resolve() if base_dir else manifests_dir()
    return json.loads((directory / 'chips.json').read_text(encoding='utf-8'))


def load_subsets(base_dir: Path | None = None) -> dict[str, Any]:
    directory = Path(base_dir).resolve() if base_dir else manifests_dir()
    return json.loads((directory / 'subsets.json').read_text(encoding='utf-8'))


def verify_manifests(base_dir: Path | None = None) -> dict[str, Any]:
    """Verify SHA256SUMS and chips.json manifest digests."""
    directory = Path(base_dir).resolve() if base_dir else manifests_dir()
    sums_path = directory / 'SHA256SUMS'
    if not sums_path.is_file():
        raise EvalError(f'Missing SHA256SUMS in {directory}')
    verified: dict[str, str] = {}
    for line in sums_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        expected, name = line.split(None, 1)
        name = name.strip()
        target = (directory / name).resolve()
        if target.parent != directory or not target.is_file():
            raise EvalError(f'Manifest listed in SHA256SUMS not found: {name}')
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise EvalError(f'Checksum mismatch for {name}: expected {expected}, got {actual}')
        verified[name] = actual
    chips = load_chips_index(directory)['chips']
    for chip_name, entry in chips.items():
        fname = Path(entry['manifest_relpath']).name
        if fname not in verified or verified[fname] != entry['manifest_sha256']:
            raise EvalError(f'chips.json digest mismatch for {chip_name} ({fname})')
    return {'manifests_dir': str(directory), 'verified_files': verified, 'ok': True}


def load_manifest(chip: str, base_dir: Path | None = None) -> dict[str, Any]:
    """Load and SHA-256-verify the workload manifest bound to ``chip``."""
    directory = Path(base_dir).resolve() if base_dir else manifests_dir()
    key = canonical_chip(chip)
    entry = load_chips_index(directory)['chips'][key]
    path = (directory / Path(entry['manifest_relpath']).name).resolve()
    if path.parent != directory or not path.is_file():
        raise EvalError(f'Missing manifest file for {key}: {path.name}')
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != entry['manifest_sha256']:
        raise EvalError(f'Manifest checksum mismatch for {key}: {path.name}')
    return json.loads(raw.decode('utf-8'))


def subset_operators(chip: str, subset: str, base_dir: Path | None = None) -> set[str] | None:
    """Use the chip's diagnostic smoke list or a locked scoring subset."""
    if subset not in SUPPORTED_SUBSETS:
        raise ContractError(f'Unknown subset {subset!r}')
    if subset == 'full':
        return None
    if subset == 'smoke':
        return set(load_chips_index(base_dir)['chips'][canonical_chip(chip)]['smoke_ops'])
    return set(load_subsets(base_dir)['subsets'][subset]['operators'])


def list_operators(
    chip: str,
    *,
    subset: str = 'full',
    stratum: str | None = None,
    regime: str | None = None,
    base_dir: Path | None = None,
) -> list[OperatorInfo]:
    """List operators for a chip, optionally filtered by subset, stratum, or regime."""
    if subset not in SUPPORTED_SUBSETS:
        raise ContractError(f'Unknown subset {subset!r}. Expected one of: {", ".join(SUPPORTED_SUBSETS)}')
    if stratum is not None and stratum not in STRATA:
        raise ContractError(f'Unknown stratum {stratum!r}. Expected one of: {", ".join(STRATA)}')
    if regime is not None and regime not in ('launch_bound_micro', 'compute_or_bw_bound'):
        raise ContractError(f'Unknown regime {regime!r}.')
    key = canonical_chip(chip)
    manifest = load_manifest(key, base_dir)
    allowed = subset_operators(key, subset, base_dir)
    from kanon_bench.eval.suites.aten_bench.suite import INPLACE_OPS

    rows: list[OperatorInfo] = []
    for k in manifest['kernels']:
        op = k['operator']
        if allowed is not None and op not in allowed:
            continue
        if stratum is not None and k.get('stratum') != stratum:
            continue
        if regime is not None and k.get('regime') != regime:
            continue
        op_base = op.split('.')[1]
        rows.append(OperatorInfo(
            operator=op,
            chip=key,
            suite_id=manifest['suite_id'],
            rank=int(k['rank']),
            stratum=str(k['stratum']),
            stratum_label=str(k.get('stratum_short_label') or k['stratum']),
            category=str(k.get('category', '')),
            global_time_pct=float(k['global_time_pct']),
            num_cases=len(k['golden_cases']),
            median_case_us=k.get('median_case_us'),
            regime=str(k.get('regime', 'compute_or_bw_bound')),
            schema=str(k.get('schema', '')),
            in_place=op_base in INPLACE_OPS or op_base.endswith('_'),
        ))
    return rows


def get_operator_entry(chip: str, operator: str, base_dir: Path | None = None) -> dict[str, Any]:
    manifest = load_manifest(chip, base_dir)
    for k in manifest['kernels']:
        if k['operator'] == operator:
            return k
    raise ContractError(f'Operator {operator!r} not found in {canonical_chip(chip)} manifest.')
