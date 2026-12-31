'''Deterministic encodings, durable file operations, and JSON boundary checks.'''
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from types import MappingProxyType
from typing import Any

from .errors import ContractError

__all__ = ('SCHEMA_VERSION', 'canonical_json', 'canonical_json_bytes', 'sha256_bytes',
           'sha256_file', 'sha256_json', 'tree_digest', 'hash_source_tree', 'open_directory',
           'sync_directory', 'read_regular_at', 'atomic_write_bytes', 'atomic_write_text',
           'atomic_write_json', 'utc_now', 'utc_now_iso', 'require_schema_version',
           'require_non_empty_str', 'require_finite_number', 'require_sha256',
           'require_hex_sha256', 'require_timestamp', 'require_identifier', 'relative_path',
           'freeze_value', 'unfreeze_value', 'check_tolerance')

SCHEMA_VERSION = 1
_TREE_METADATA = ('.git', '__pycache__')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


utc_now_iso = utc_now


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def canonical_json_bytes(data: Any) -> bytes:
    return canonical_json(data).encode('utf-8')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(data: Any) -> str:
    return sha256_bytes(canonical_json_bytes(data))


def _tree_files(root: Path, ignored: frozenset[str]) -> Iterator[Path]:
    if root.is_symlink() or not root.is_dir():
        raise ContractError(f'expected a real directory: {root}')
    name = root.absolute().name
    if name in _TREE_METADATA:
        if name in ignored:
            return
        raise ContractError(f'forbidden content directory: {root}')
    for path in sorted(root.iterdir()):
        if path.name in ignored:
            continue
        if path.name in _TREE_METADATA or path.is_symlink():
            raise ContractError(f'forbidden content entry: {path}')
        if path.is_dir():
            yield from _tree_files(path, ignored)
        elif path.is_file():
            yield path
        else:
            raise ContractError(f'non-regular content: {path}')


def tree_digest(root: Path, *, ignore_names: Iterable[str] = _TREE_METADATA) -> str:
    '''Digest of the canonical path-to-file-hash manifest (independent of mode).'''
    return sha256_json({p.relative_to(root).as_posix(): sha256_file(p)
                        for p in _tree_files(root, frozenset(ignore_names))})


def hash_source_tree(src_dir: Path) -> str:
    '''Build key input: path, executable bit, byte length, and bytes, each NUL-terminated.'''
    digest = hashlib.sha256()
    for path in _tree_files(src_dir, frozenset()):
        digest.update(path.relative_to(src_dir).as_posix().encode('utf-8') + b'\0')
        digest.update(b'1\0' if path.stat().st_mode & 0o111 else b'0\0')
        data = path.read_bytes()
        digest.update(str(len(data)).encode('ascii') + b'\0')
        digest.update(data)
        digest.update(b'\0')
    return digest.hexdigest()


def open_directory(path: Path) -> int:
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def sync_directory(path: Path) -> None:
    fd = open_directory(path)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_regular_at(dir_fd: int, rel: str, *, max_bytes: int | None = None) -> bytes:
    '''Walk from the caller's directory fd without following links at any component.'''
    parts = relative_path(rel, 'rel').parts
    if not parts:
        raise ContractError('expected a relative file name')
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
        raise ContractError('max_bytes must be a nonnegative integer')
    with ExitStack() as owned:
        parent = dir_fd
        for part in parts[:-1]:
            parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            owned.callback(os.close, parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        owned.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ContractError(f'not a regular file: {rel}')
        if max_bytes is not None and info.st_size > max_bytes:
            raise ContractError(f'file exceeds max_bytes: {rel}')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
        if max_bytes is not None and len(data) > max_bytes:
            raise ContractError(f'file exceeds max_bytes: {rel}')
        return data


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    atomic_write_bytes(path, text.encode('utf-8'), mode=0o600 if mode is None else mode)


def atomic_write_json(path: Path, payload: Mapping[str, Any], *, require_version: bool = True,
                      mode: int = 0o600) -> None:
    if require_version:
        require_schema_version(payload)
    text = json.dumps(dict(payload), indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
    atomic_write_text(path, text + '\n', mode)


def require_schema_version(data: Mapping[str, Any], expected: int = SCHEMA_VERSION) -> None:
    version = data.get('schema_version') if isinstance(data, Mapping) else None
    if type(version) is not int or version != expected:
        raise ContractError(f'expected integer schema_version {expected}')


def require_non_empty_str(val: Any, field_name: str, max_len: int | None = None) -> str:
    if not isinstance(val, str) or not val.strip() or (max_len is not None and len(val) > max_len):
        raise ContractError(f'{field_name}: expected nonblank string within length limit')
    return val


def require_finite_number(val: Any, field_name: str) -> float:
    if type(val) not in (int, float):
        raise ContractError(f'{field_name}: expected a number')
    try:
        number = float(val)
    except OverflowError as exc:
        raise ContractError(f'{field_name}: number out of range') from exc
    if not math.isfinite(number):
        raise ContractError(f'{field_name}: expected a finite number')
    return number


def require_sha256(val: Any, field_name: str = 'sha256') -> str:
    if not isinstance(val, str) or not re.fullmatch(r'[0-9a-f]{64}', val):
        raise ContractError(f'{field_name}: expected a lowercase SHA-256 digest')
    return val


require_hex_sha256 = require_sha256


def require_timestamp(val: Any, field_name: str = 'timestamp') -> str:
    value = require_non_empty_str(val, field_name)
    try:
        stamp = datetime.fromisoformat(value[:-1] + '+00:00' if value.endswith('Z') else value)
    except ValueError as exc:
        raise ContractError(f'{field_name}: expected an ISO 8601 timestamp') from exc
    if stamp.utcoffset() is None:
        raise ContractError(f'{field_name}: expected a timezone offset')
    return value


def require_identifier(val: Any, field_name: str = 'identifier') -> str:
    value = require_non_empty_str(val, field_name)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', value):
        raise ContractError(f'{field_name}: invalid identifier')
    return value


def relative_path(value: str, name: str) -> Path:
    path = Path(require_non_empty_str(value, name))
    if path.is_absolute() or '..' in path.parts or '\x00' in value:
        raise ContractError(f'{name}: expected a path beneath the root')
    return path


def _copy_value(value: Any, frozen: bool) -> Any:
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ContractError('expected JSON object with string keys')
        obj = {k: _copy_value(v, frozen) for k, v in value.items()}
        return MappingProxyType(obj) if frozen else obj
    if isinstance(value, (list, tuple)):
        items = (_copy_value(item, frozen) for item in value)
        return tuple(items) if frozen else list(items)
    if type(value) is float:
        require_finite_number(value, 'value')
    elif value is not None and type(value) not in (str, int, bool):
        raise ContractError('expected JSON data')
    return value


def freeze_value(value: Any) -> Any:
    '''Return a detached, recursively immutable JSON value.'''
    return _copy_value(value, True)


def unfreeze_value(value: Any) -> Any:
    return _copy_value(value, False)


def check_tolerance(raw: Mapping[str, Any], *, require_ratio: bool = False) -> dict[str, float]:
    if not isinstance(raw, Mapping) or raw.keys() - {'max_atol', 'max_rtol', 'required_match_ratio'}:
        raise ContractError('expected a tolerance object without extra fields')
    values = {key: require_finite_number(raw.get(key), key) for key in ('max_atol', 'max_rtol')}
    for key, value in values.items():
        if value < 0:
            raise ContractError(f'{key} must be nonnegative')
    if require_ratio or 'required_match_ratio' in raw:
        ratio = require_finite_number(raw.get('required_match_ratio'), 'required_match_ratio')
        if not 0 < ratio <= 1:
            raise ContractError('required_match_ratio must be in (0, 1]')
        values['required_match_ratio'] = ratio
    return values
