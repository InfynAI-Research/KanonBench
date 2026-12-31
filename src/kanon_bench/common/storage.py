"""Resolve paths in an executor's filesystem namespace without inspecting the local disk."""
from pathlib import Path

from kanon_bench.common.errors import ContractError
from kanon_bench.common.io import require_identifier, require_sha256


STORAGE_KINDS = ('work', 'profiling', 'e2e', 'reeval', 'artifacts', 'archive', 'cache', 'logs', 'runtime', 'scratch')


def _directory(value, field):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ContractError(f'{field} must be a nonempty directory path')
    path = Path(value)
    if not path.name or '..' in path.parts:
        raise ContractError(f'{field} must name a directory without parent traversal')
    return path


def _project_root(machine):
    root = _directory(machine.get('root'), 'root')
    if not root.is_absolute():
        raise ContractError('machine root must be absolute')
    return root


def storage_path(machine: dict, kind: str) -> Path:
    """Return a durable data directory independent of the active code release."""
    if kind not in STORAGE_KINDS:
        raise ContractError('unknown storage kind')
    storage = machine.get('storage', {})
    if not isinstance(storage, dict) or any(key not in STORAGE_KINDS for key in storage):
        raise ContractError('storage must be an object keyed by storage kind')
    root = _project_root(machine)
    return root / _directory(storage.get(kind, f'var/{kind}'), f'storage.{kind}')


def release_root(machine: dict) -> Path:
    """Select the configured immutable release or the original checkout."""
    root = _project_root(machine)
    digest = machine.get('release_digest')
    return root if digest is None else root / 'releases' / require_sha256(digest, 'release_digest')


def executor_storage(kind: str, *, root=None, override=None, checkout=None) -> Path:
    """Resolve an executor-local store without requiring the scheduler topology."""
    checkout = Path(checkout or Path(__file__).resolve().parents[1]).absolute()
    installed = checkout.parent.name == 'releases' and (checkout / 'worker-release.json').is_file()
    if installed:
        require_sha256(checkout.name, 'release digest')
    base = checkout.parent.parent if installed else checkout
    machine = {'root': str(base if root is None else root)}
    if override is not None:
        machine['storage'] = {kind: str(override)}
    directory = storage_path(machine, kind)
    if (directory.resolve() != directory or directory.is_relative_to(Path(machine['root']) / 'releases')
            or installed and directory.is_relative_to(checkout)):
        raise ContractError('store cannot redirect or write into a worker release')
    return directory


def profiling_directory(target: dict, batch: str, **options) -> Path:
    engine = require_identifier(target['framework'], 'framework')
    tp = target['tensor_parallel_size']
    if type(tp) is not int or tp < 1:
        raise ContractError('tensor_parallel_size must be positive')
    root = executor_storage('profiling', **options)
    directory = root / engine / f'tp{tp}' / require_identifier(batch, 'batch')
    if directory.resolve() != directory:
        raise ContractError('redirected profiling batch')
    return directory
