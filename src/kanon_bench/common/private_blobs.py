"""Content-addressed immutable storage for private capture weights."""
from collections.abc import Mapping
import hashlib
import os
from pathlib import Path
import stat
import tempfile

from .errors import ContractError
from .io import require_sha256


IMMUTABLE_BLOB_BUDGET = 512 << 20
IMMUTABLE_PACKET_BUDGET = 1 << 30
BLOB_SUBDIR = 'blobs'
_CHUNK_BYTES = 4 << 20


def blob_dir(root: Path, *, create: bool = False) -> Path:
    root = Path(root)
    directory = root / BLOB_SUBDIR
    if os.path.islink(root) or os.path.islink(directory):
        raise ContractError('symlinked private blob directory')
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.mkdir(mode=0o700, exist_ok=True)
    return directory


def blob_path(root: Path, digest: str) -> Path:
    require_sha256(digest, 'blob_sha256')
    directory = blob_dir(root)
    path = directory / (digest + '.bin')
    if os.path.islink(path) or path.resolve().parent != directory.resolve():
        raise ContractError('invalid private blob path')
    return path


def validate_blob_ref(ref) -> tuple[str, int]:
    if not isinstance(ref, Mapping) or set(ref) != {'sha256', 'nbytes'}:
        raise ContractError('invalid private blob reference')
    size = ref['nbytes']
    if type(size) is not int or not 0 < size <= IMMUTABLE_BLOB_BUDGET:
        raise ContractError('invalid private blob size')
    return require_sha256(ref['sha256'], 'blob_sha256'), size


def validate_blob_refs_budget(refs, *, max_total_bytes: int = IMMUTABLE_PACKET_BUDGET) -> dict:
    if not isinstance(refs, Mapping):
        raise ContractError('invalid private blob reference table')
    if type(max_total_bytes) is not int or not 0 <= max_total_bytes <= IMMUTABLE_PACKET_BUDGET:
        raise ContractError('invalid aggregate private blob budget')
    validated = {group: validate_blob_ref(ref) for group, ref in refs.items()}
    if sum(size for _, size in validated.values()) > max_total_bytes:
        raise ContractError('private blobs exceed aggregate packet budget')
    return validated


def write_blob_chunks(root: Path, chunks, *, max_bytes: int = IMMUTABLE_BLOB_BUDGET) -> dict:
    hasher, size = hashlib.sha256(), 0
    fd, tmp = tempfile.mkstemp(dir=blob_dir(root, create=True))
    try:
        with os.fdopen(fd, 'wb') as stream:
            for chunk in chunks:
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise ContractError('invalid private blob chunk')
                chunk = memoryview(chunk).cast('B')
                size += len(chunk)
                if size > min(max_bytes, IMMUTABLE_BLOB_BUDGET):
                    raise ContractError('private blob exceeds byte budget')
                stream.write(chunk)
                hasher.update(chunk)
            if not size:
                raise ContractError('empty private blob')
            stream.flush()
            os.fchmod(fd, 0o400)
            os.fsync(fd)
        digest = hasher.hexdigest()
        try:
            os.link(tmp, blob_path(root, digest))
        except FileExistsError:
            verify_blob(root, digest, expected_nbytes=size)
        return {'sha256': digest, 'nbytes': size}
    finally:
        os.unlink(tmp)


def _verified_chunks(path, digest, expected_nbytes, target=None):
    """Check the opened file and hash exactly the bytes delivered to the caller."""
    try:
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        with os.fdopen(os.open(path, flags), 'rb', buffering=0) as stream:
            st = os.fstat(stream.fileno())
            size = st.st_size
            if not stat.S_ISREG(st.st_mode) or not 0 < size <= IMMUTABLE_BLOB_BUDGET:
                raise ContractError('invalid private blob file')
            if expected_nbytes is not None and (type(expected_nbytes) is not int or size != expected_nbytes):
                raise ContractError('private blob size mismatch')
            if target is not None and len(target) != size:
                raise ContractError('private blob buffer size mismatch')
            hasher, offset = hashlib.sha256(), 0
            while offset < size:
                end = min(offset + _CHUNK_BYTES, size)
                if target is None:
                    chunk = stream.read(end - offset)
                else:
                    view = target[offset:end]
                    chunk = view[:stream.readinto(view)]
                if not chunk:
                    raise ContractError('truncated private blob')
                hasher.update(chunk)
                offset += len(chunk)
                yield chunk
            if stream.read(1) or hasher.hexdigest() != digest:
                raise ContractError('private blob digest mismatch')
    except OSError:
        raise ContractError('cannot read private blob') from None


def verify_blob(root: Path, digest: str, *, expected_nbytes: int | None = None) -> Path:
    path = blob_path(root, digest)
    for _ in _verified_chunks(path, digest, expected_nbytes):
        pass
    return path


def copy_blob(src_root: Path, dst_root: Path, digest: str, *, expected_nbytes: int | None = None) -> dict:
    path = verify_blob(src_root, digest, expected_nbytes=expected_nbytes)
    # Recheck the stream before publication even if the source was replaced after verification.
    return write_blob_chunks(dst_root, _verified_chunks(path, digest, expected_nbytes))


def read_blob_into(root: Path, digest: str, buffer, *, expected_nbytes: int | None = None) -> int:
    try:
        target = memoryview(buffer).cast('B')
    except (TypeError, ValueError):
        raise ContractError('invalid private blob buffer') from None
    if target.readonly:
        raise ContractError('private blob buffer must be writable')
    for _ in _verified_chunks(blob_path(root, digest), digest, expected_nbytes, target):
        pass
    return len(target)
