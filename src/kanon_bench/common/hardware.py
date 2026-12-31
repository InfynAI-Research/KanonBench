'''Hardware identities, read-only inventory parsing, and machine configuration.'''
from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
from typing import Any

from .errors import ContractError
from .io import require_non_empty_str, require_schema_version, require_sha256
from .storage import STORAGE_KINDS, storage_path

__all__ = ('normalize_chip_name', 'physical_device', 'parse_sdk_version', 'detect_cann_version',
           'parse_ascend_smi_map', 'parse_npu_smi_info', 'is_ub_interconnect_only_health',
           'ascend_smi_env', 'load_chips_config', 'load_chip_config')


def physical_device(device: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve one logical ordinal in the parent process before narrowing a child mask."""
    if device == 'cpu':
        return device
    match = re.fullmatch(r'(npu|cuda):([0-9]+)', device)
    if not match:
        raise ContractError('expected cpu, npu:N or cuda:N')
    backend, ordinal = match[1], int(match[2])
    key = 'ASCEND_RT_VISIBLE_DEVICES' if backend == 'npu' else 'CUDA_VISIBLE_DEVICES'
    mask = (os.environ if env is None else env).get(key)
    if mask is not None:
        ids = [s.strip() for s in mask.split(',')]
        if ordinal >= len(ids) or not all(re.fullmatch('[0-9]+', s) for s in ids):
            raise ContractError(f'invalid physical card selection in {key}')
        cards = list(map(int, ids))
        if len(set(cards)) != len(cards):
            raise ContractError(f'duplicate physical card in {key}')
        ordinal = cards[ordinal]
    return f'{backend}:{ordinal}'


def normalize_chip_name(raw: str) -> str:
    name = raw.strip().lower()
    gpu = re.match(r'(?:nvidia\s+)?(h200|h100|a100|b200)(?![0-9])', name)
    if gpu:
        return gpu[1]
    biren = re.match(r'(?:biren|br)[\s_-]*([0-9]{3}[a-z]?)(?![0-9])', name)
    if biren:
        return f'biren{biren[1]}'
    soc = re.sub(r'^ascend[\s_-]*', '', name)
    for pattern, family in ((r'910b(?:[0-9]+[a-z]?)?', 'ascend910b'),
                            (r'910(?:c(?:[_-]?[0-9]+)?|[_-]93[0-9]{2})', 'ascend910c'),
                            (r'(?:950(?:pr)?(?:[_-][0-9]+)?|dav[_-]3510)', 'ascend950'),
                            (r'310p[0-9]*', 'ascend310p')):
        if re.fullmatch(pattern, soc):
            return family
    return name


def parse_sdk_version(raw: str) -> tuple[int, ...]:
    match = re.match(r'[0-9]+(?:\.[0-9]+)*', raw.strip()) if isinstance(raw, str) else None
    return tuple(int(p) for p in match[0].split('.')) if match else ()


def _version_from_file(path: Path) -> str | None:
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except (FileNotFoundError, NotADirectoryError):
        return None
    versions: dict[str, str] = {}
    for line in lines:
        key, sep, value = line.partition('=')
        key = key.strip().lower()
        if sep and key in ('version', 'version_dirname'):
            value = value.partition('#')[0].strip().strip('\"\'')
            if parse_sdk_version(value):
                versions[key] = value
    return versions.get('version') or versions.get('version_dirname')


def detect_cann_version(cann_root: Path | str | None = None) -> str | None:
    roots = [Path(p) for p in (cann_root, os.getenv('ASCEND_TOOLKIT_HOME'),
                               os.getenv('ASCEND_HOME_PATH')) if p]
    ascend = Path('/usr/local/Ascend')
    roots.append(ascend / 'ascend-toolkit' / 'latest')
    roots.extend(sorted(ascend.glob('cann*'), reverse=True))
    for root in dict.fromkeys(roots):
        for base in (root, root / 'latest'):
            for directory in (base, *sorted(base.glob('*-linux'))):
                for name in ('version.cfg', 'ascend_cann_install.info', 'compiler/version.info',
                             'opp/version.info', 'version.info'):
                    version = _version_from_file(directory / name)
                    if version is not None:
                        return version
    return None


# Column labels, not the number of columns, distinguish Slot ID from Chip Logic ID.
_MAP_LABEL = re.compile(r'\b(?:chip\s+(?:logic(?:al)?|phy(?:sical)?)[ -]+id|chip\s+name|'
                        r'(?:npu|slot|chip|logic(?:al)?|phy(?:sical)?|device)(?:[ -]+id)?|name)\b', re.I)


def parse_ascend_smi_map(output: str, card: int | str) -> tuple[str, str | None]:
    '''Resolve a logical device to (NPU ID, Chip ID) for npu-smi -i / -c queries.'''
    wanted = str(card).strip()
    columns = ['npu', 'chip', 'logic', 'name']
    physical_match: tuple[str, str] | None = None
    for line in output.splitlines():
        words = line.replace('|', ' ').split()
        if not words:
            continue
        if words[0].lower() == 'npu':
            labels = _MAP_LABEL.findall(line.lower())
            columns = ['logic' if 'logic' in s or 'device' in s else 'phy' if 'phy' in s
                       else 'name' if 'name' in s else s.split()[0] for s in labels]
            continue
        row = dict(zip(columns, words))
        npu, chip = row.get('npu', ''), row.get('chip', '')
        if not npu.isdigit() or not chip.isdigit():
            continue
        if 'logic' in row:
            if row['logic'] == wanted:
                return npu, chip
        elif npu == wanted:
            return npu, chip
        elif row.get('phy') == wanted:
            physical_match = npu, chip
    return physical_match or (wanted, None)


def ascend_smi_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    result = dict(os.environ if env is None else env)
    lib = Path('/usr/local/Ascend/driver/lib64')
    paths = [str(p) for p in (lib / 'driver', lib / 'common') if p.is_dir()]
    if paths:
        existing = result.get('LD_LIBRARY_PATH', '')
        if existing:
            paths.extend(existing.split(os.pathsep))
        result['LD_LIBRARY_PATH'] = os.pathsep.join(dict.fromkeys(paths))
    return result


_PID = re.compile(r'process[ -]id|pid', re.I)
_EMPTY = re.compile(r'No running processes found(?: in NPU\s*:?\s*([0-9]+)'
                    r'(?:\s*[,;:]?\s*Chip\s*:?\s*([0-9]+))?)?\.?', re.I)
_RULE = re.compile(r'\+(?:[-=]+\+)+')


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip('|').split('|')]


def _reading(tokens: list[str], index: int) -> float | None:
    if index >= len(tokens):
        return None
    match = re.fullmatch(r'([-+]?[0-9]+(?:\.[0-9]+)?)(?:%|W|C)?', tokens[index], re.I)
    if not match:
        return None
    number = float(match[1])
    return number if math.isfinite(number) else None


def _attach_processes(dies: dict[tuple[int, int], dict[str, Any]], lines: list[str]) -> None:
    processes: dict[tuple[int, int | None], dict[int, int | None]] = {}
    empty: set[tuple[int | None, int | None]] = set()
    pid_col = mem_col = None
    valid, complete = True, False
    for line in lines:
        cells = _cells(line)
        if _RULE.fullmatch(line):
            complete = bool(processes or empty)
            continue
        complete = False
        column = next((i for i, cell in enumerate(cells) if _PID.fullmatch(cell)), None)
        if column is not None:
            pid_col = column
            mem_col = next((i for i, cell in enumerate(cells) if re.search(r'process[ -]memory', cell, re.I)), None)
            continue
        message = _EMPTY.fullmatch(cells[0])
        if message:
            empty.add((int(message[1]) if message[1] else None, int(message[2]) if message[2] else None))
            continue
        if pid_col is None or pid_col >= len(cells) or not cells[pid_col].isdigit():
            valid = False
            continue
        ids = ' '.join(cells[:pid_col]).split()
        if len(ids) not in (1, 2) or not all(s.isdigit() for s in ids):
            valid = False
            continue
        location = (int(ids[0]), int(ids[1]) if len(ids) == 2 else None)
        mem = None
        if mem_col is not None and mem_col < len(cells):
            value = re.search(r'(?<!\S)([0-9]+)(?:\s*MB)?$', cells[mem_col], re.I)
            if value:
                mem = int(value[1])
        processes.setdefault(location, {})[int(cells[pid_col])] = mem

    active_npus = {npu for npu, _ in processes}
    counts = Counter(npu for npu, _ in dies)
    for (npu, chip), die in dies.items():
        if die['logical_id'] is None and counts[npu] == 1:
            die['logical_id'] = npu
        # A process row without a chip coordinate cannot clear a sibling die.
        busy = {**processes.get((npu, None), {}), **processes.get((npu, chip), {})}
        covered = ((None, None) in empty or (npu, None) in empty or (npu, chip) in empty
                   or (complete and (not empty or npu in active_npus)))
        used, total = die['hbm_used_mb'], die['hbm_total_mb']
        die['busy_pids'] = sorted(busy)
        die['process_mem_mb'] = (sum(v for v in busy.values() if v is not None)
                                 if (busy or (valid and covered)) and None not in busy.values() else None)
        die['idle'] = (valid and covered and not busy and die['health'].upper() == 'OK'
                       and die['aicore_pct'] == 0 and used is not None and total is not None
                       and total > 0 and 0 <= used <= total)


def parse_npu_smi_info(output: str) -> list[dict[str, Any]]:
    '''Join board, die and process lines without collapsing sibling dies into one card.'''
    lines = [s.strip() for s in output.splitlines() if s.strip()]
    dies: dict[tuple[int, int], dict[str, Any]] = {}
    board: dict[str, Any] | None = None
    for i, line in enumerate(lines):
        cells = _cells(line)
        if any(_PID.fullmatch(c) for c in cells) or _EMPTY.fullmatch(cells[0]):
            break
        if len(cells) < 3:
            continue
        # The split NPU ID / Name layout leaves both fields blank on its die row.
        if len(cells) == 4 and cells[0].isdigit() and re.match(r'[A-Za-z]', cells[1]):
            cells = [f'{cells[0]} {cells[1]}', cells[2], cells[3]]
        single_die = len(cells) == 4 and cells[:2] == ['', '']
        tokens = ' '.join(cells[3:] if single_die else cells[2:]).split()
        coords = re.fullmatch(r'([0-9]+)(?:\s+([0-9]+|N/A|-))?', cells[0], re.I)
        if single_die or coords:
            if board is None:
                continue
            chip = 0 if single_die else int(coords[1])
            logical = board['npu_id'] if single_die else (int(coords[2]) if coords[2] and coords[2].isdigit() else None)
            memory = re.findall(r'(-?[0-9]+)\s*/\s*(-?[0-9]+)', ' '.join(tokens))
            used, total = map(int, memory[-1]) if memory else (None, None)
            dies[board['npu_id'], chip] = {
                **board, 'chip_id': chip,
                'logical_id': logical,
                'aicore_pct': _reading(tokens, 0), 'hbm_used_mb': used, 'hbm_total_mb': total,
            }
            continue
        header = re.fullmatch(r'([0-9]+)\s+(?:[0-9]+\s+)?((?:Ascend\s*)?[\w.-]+)', cells[0], re.I)
        if header:
            board = {'npu_id': int(header[1]), 'name': header[2], 'canonical_chip': normalize_chip_name(header[2]),
                     'health': cells[1], 'power_w': _reading(tokens, 0), 'temp_c': _reading(tokens, 1)}
    else:
        i = len(lines)
    _attach_processes(dies, lines[i:])
    return [dies[key] for key in sorted(dies)]


def is_ub_interconnect_only_health(output: str) -> bool:
    '''Clear only Warning or Alarm reports with one UB fabric entry per error code.'''
    fields = {}
    infos = []
    in_info = False
    for line in output.splitlines():
        if not line.strip():
            continue
        label = re.fullmatch(r'\s*([A-Za-z][A-Za-z0-9 _-]*)\s*:\s*(.*)', line)
        if label:
            key, value = label[1].strip().lower(), label[2].strip()
            in_info = key == 'error information'
            if in_info:
                infos.append(value)
            elif key in ('health status', 'error code'):
                if key in fields:
                    return False
                fields[key] = value
            continue
        continuation = re.fullmatch(r'\s*:\s*(.+)', line)
        if not in_info or not continuation:
            return False
        infos.append(continuation[1].strip())

    if fields.get('health status', '').upper() not in ('WARNING', 'ALARM'):
        return False
    codes = re.split(r'[\s,]+', fields.get('error code', ''))
    if not infos or len(infos) != len(codes):
        return False
    if any(code.upper() == 'NA' or not re.fullmatch(r'[A-Za-z0-9]+', code) for code in codes):
        return False
    for entry in infos:
        if re.search(r'\b(?:HBM|AI[ _-]*CORE|THERMAL|SOC|POWER)\b', entry, re.I):
            return False
        nodes = re.findall(r'\bnode\s+type\s*=\s*([^,\s]*)', entry, re.I)
        if len(nodes) != 1 or nodes[0].upper() not in ('UB', 'UB_PORT'):
            return False
    return True


def _load_config(repo_root: Path, section: str) -> dict[str, Any]:
    path = repo_root / 'configs' / f'{section}.json'
    data = json.loads(path.read_bytes())
    require_schema_version(data)
    entries = data.get(section)
    if not isinstance(entries, dict) or not all(isinstance(entry, dict) for entry in entries.values()):
        raise ContractError(f'{path}: expected {section} keyed by identifier')
    return data


def load_chips_config(repo_root: Path | None = None) -> dict[str, Any]:
    if repo_root is not None:
        direct = Path(repo_root) / 'manifests' / 'chips.json'
        if direct.is_file():
            return json.loads(direct.read_text(encoding='utf-8'))
        legacy = Path(repo_root) / 'configs' / 'chips.json'
        if legacy.is_file():
            return json.loads(legacy.read_text(encoding='utf-8'))
    from kanon_bench.paths import manifests_dir
    return json.loads((manifests_dir() / 'chips.json').read_text(encoding='utf-8'))


def load_chip_config(repo_root: Path | None, chip: str) -> dict[str, Any]:
    chips = load_chips_config(repo_root)['chips']
    key = normalize_chip_name(chip)
    if key not in chips:
        raise ContractError(f'unknown chip: {chip}')
    return chips[key]
