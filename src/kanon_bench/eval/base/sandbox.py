"""Linux process boundary used for both builds and numerical workers."""
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
import ctypes as ct
import ctypes.util
import errno
from functools import cache
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import pwd
import re
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

_LIMIT = 64 * 1024
_MASK = {'npu': 'ASCEND_RT_VISIBLE_DEVICES', 'cuda': 'CUDA_VISIBLE_DEVICES'}
_ENV = set('PATH LANG LC_ALL HOME TMPDIR TRITON_CACHE_DIR PYTHONPATH LD_LIBRARY_PATH LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH CC CXX CUDACXX CMAKE_PREFIX_PATH CUDA_HOME CUDA_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH TOOLCHAIN_HOME OMP_NUM_THREADS MKL_NUM_THREADS'.split()) | set(_MASK.values())
_SENSITIVE = re.compile(r'secret|password|credential|authorization|bearer|api[_ -]?key|access[_ -]?token|'
                        r'(?:raw|private|hidden)[_ -]?inputs?|hidden[_-]?eval|judge[_-]?(?:private|hidden)|'
                        r'sk-[\w-]+|-----BEGIN [A-Z ]+-----', re.I)
_PATH = re.compile(r'''(["'])/[^/'"\r\n]+(?:/[^/'"\r\n]*)*\1|'''
                   r'(?:^|(?<=[\s(\[{<=:,])|(?<=-[ILFB]))/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]*', re.M)


def _private_cache(path):
    if not path.parent.exists():
        _private_cache(path.parent)
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise PermissionError('unsafe cache directory')


def ensure_ascend_device_filter(cache_dir: Path | None = None) -> Path | None:
    if cache_dir is None:
        cache_dir = Path(os.getenv('XDG_CACHE_HOME', Path.home() / '.cache')) / 'kanon-bench' / 'filters'
    source = Path(__file__).with_name('ascend_device_filter.c')
    root = cache_dir / hashlib.sha256(platform.machine().encode() + b'\0' + source.read_bytes()).hexdigest()
    _private_cache(cache_dir)
    _private_cache(root)
    dest = root / 'ascend_device_filter.so'
    if dest.is_file() and not dest.is_symlink():
        return dest
    # This preload library targets the host libc. The toolkit or Conda compiler
    # can be a cross compiler or require specs unrelated to the host loader.
    system = shutil.which('gcc', path=os.defpath) or shutil.which('cc', path=os.defpath)
    gcc = system or shutil.which('gcc') or shutil.which('cc')
    if not gcc:
        return None
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / dest.name
        env = dict(PATH=os.defpath, HOME=tmp, TMPDIR=tmp, LANG='C') if system else None
        try:
            subprocess.run([gcc, '-shared', '-fPIC', '-O2', '-o', str(out), str(source), '-ldl'],
                           check=True, capture_output=True, timeout=60, env=env)
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError('Ascend device filter compilation failed. Check the host compiler and libc headers.') from None
        out.chmod(0o555)
        os.replace(out, dest)
    return dest


def parse_device(device: str) -> tuple[str, int]:
    if device in ('cpu', 'auto'):
        return device, 0
    m = re.fullmatch(r'(npu|cuda):([0-9]+)', device)
    if not m:
        raise ValueError('expected cpu, auto, npu:N or cuda:N')
    return m[1], int(m[2])


def narrow_visible_devices(backend: str, ordinal: int, env: Mapping[str, str]) -> tuple[dict[str, str], int]:
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError('invalid logical ordinal')
    child = dict(env)
    backend = 'npu' if backend == 'ascend' else backend
    if backend == 'cpu':
        child.update(dict.fromkeys(_MASK.values(), ''))
        return child, 0
    # The isolated bootstrap also runs this file as a standalone script.
    # Only the parent selecting a device has the repository on its import path.
    from kanon_bench.common.hardware import physical_device
    key = _MASK[backend]
    card = int(physical_device(f'{backend}:{ordinal}', env).split(':')[1])
    child.update(dict.fromkeys(_MASK.values(), ''))
    child[key] = str(card)
    return child, card


@cache
def detect_bwrap() -> str | None:
    path = shutil.which('bwrap')
    if path:
        try:
            probe = subprocess.run([path, '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-uts',
                                    '--unshare-net', '--proc', '/proc', '--dev', '/dev', '--ro-bind', '/', '/', 'true'],
                                   capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if probe.returncode == 0:
            return path
    return None


def uses_bwrap(kind: str) -> bool:
    # The Ascend driver rejects ioctls from user/PID namespaces.
    return bool(detect_bwrap()) and kind != 'npu'


def _nodes(backend, card):
    if backend in ('ascend', 'npu'):
        names = [f'davinci{card}', 'davinci_manager', 'devmm_svm', 'hisi_hdc']
    elif backend == 'cuda':
        names = [f'nvidia{card}', 'nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools']
    else:
        return []
    nodes = [Path('/dev') / name for name in names]
    return [nodes[0], *(p for p in nodes[1:] if p.exists())]


def select_unprivileged_account(backend: str, physical_card: int | None) -> tuple[int, int, list[int]] | None:
    if os.geteuid() != 0:
        return None
    nodes = _nodes(backend, physical_card) if physical_card is not None else []
    info = [p.stat() for p in nodes]
    kind = 'npu' if backend == 'ascend' else backend
    names = [f'kanon-worker-{kind}-{physical_card}', f'kanon-worker-{physical_card}', f'kanon-worker-{kind}']
    for name in names:
        try:
            account = pwd.getpwnam(name)
        except KeyError:
            continue
        uid, gid = account.pw_uid, account.pw_gid
        break
    else:
        if info and info[0].st_uid:
            uid, gid = info[0].st_uid, info[0].st_gid
            if gid == 0:
                gid = pwd.getpwnam('nobody').pw_gid
        else:
            account = pwd.getpwnam('nobody')
            uid, gid = account.pw_uid, account.pw_gid
    if uid <= 0 or gid <= 0:
        raise PermissionError('invalid worker credentials')
    groups = {s.st_gid for s in info if s.st_uid != uid and s.st_mode & 0o006 != 0o006 and s.st_gid != gid}
    if 0 in groups:
        raise PermissionError('refusing supplementary root group')
    return uid, gid, sorted(groups)


def prepare_rw_dir(path: Path, kind: str, card: int | None = None, *, recursive: bool = False):
    account = None if uses_bwrap(kind) else select_unprivileged_account(kind, card if kind != 'cpu' else None)
    if not recursive:
        if account:
            os.chown(path, *account[:2], follow_symlinks=False)
        return
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise NotADirectoryError(path)

    def onerror(exc):
        raise exc

    for _, dirs, files, dirfd in os.fwalk(path, topdown=False, follow_symlinks=False, onerror=onerror):
        for name in dirs + files:
            info = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise PermissionError('refusing hard-linked file in writable tree')
                if not account:
                    continue
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dirfd)
                try:
                    opened = os.fstat(fd)
                    if opened.st_nlink != 1:
                        raise PermissionError('refusing hard-linked file in writable tree')
                    if not os.path.samestat(info, opened):
                        raise PermissionError('replaced file in writable tree')
                    os.fchown(fd, *account[:2])
                finally:
                    os.close(fd)
            elif account and stat.S_ISLNK(info.st_mode):
                os.chown(name, *account[:2], dir_fd=dirfd, follow_symlinks=False)
        if account:
            os.fchown(dirfd, *account[:2])


def _syscheck(value, operation):
    if value < 0:
        raise OSError(ct.get_errno(), operation)
    return value


@cache
def detect_landlock_abi() -> int:
    if platform.machine() not in ('aarch64', 'x86_64') or platform.system() != 'Linux':
        raise RuntimeError('unsupported Landlock syscall ABI')
    abi = ct.CDLL(None, use_errno=True).syscall(444, 0, 0, 1)
    if abi < 0:
        error = ct.get_errno()
        if error in (errno.ENOSYS, errno.EOPNOTSUPP):
            return 0
        raise OSError(error, 'landlock_create_ruleset version query')
    if abi == 0:
        raise RuntimeError('invalid Landlock ABI')
    return abi


def _landlock_disabled_in_lsm() -> bool:
    try:
        active = Path('/sys/kernel/security/lsm').read_text(encoding='ascii')
    except (OSError, UnicodeError):
        return False
    return 'landlock' not in (name.strip() for name in active.split(','))


def resolve_isolation_mode(kind: str, *, allow_dac_fallback: bool | None = None) -> str:
    if uses_bwrap(kind):
        return 'bwrap'
    prefix = 'os_user_jail' if os.geteuid() == 0 else 'unprivileged'
    if detect_landlock_abi() > 0:
        return f'{prefix}+landlock+seccomp'
    if allow_dac_fallback is None:
        setting = os.getenv('KANON_ALLOW_DAC_FALLBACK')
        if setting is not None:
            allow_dac_fallback = setting == '1'
        elif platform.system() == 'Linux':
            release = re.match(r'^(\d+)\.(\d+)', platform.release())
            predates_landlock = release is not None and tuple(map(int, release.groups())) < (5, 13)
            allow_dac_fallback = predates_landlock or _landlock_disabled_in_lsm()
    if not allow_dac_fallback:
        raise PermissionError('Landlock unavailable and DAC fallback disabled')
    logging.getLogger(__name__).warning('Landlock unavailable: using DAC and seccomp for %s', kind)
    return f'{prefix}+dac+seccomp'


def _landlock(libc, ro, rw, devices, list_only=()):
    abi = detect_landlock_abi()
    if not abi:
        raise PermissionError('requested Landlock isolation unavailable')
    syscall = libc.syscall
    # ABI 1 has 13 filesystem rights; ABIs 2 and 3 add REFER and TRUNCATE.
    rights = (1 << (12 + min(abi, 3))) - 1
    mask = ct.c_uint64(rights)
    rules = _syscheck(syscall(444, ct.byref(mask), ct.sizeof(mask), 0), 'landlock_create_ruleset')
    class Rule(ct.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ct.c_uint64), ('parent_fd', ct.c_int32)]
    try:
        for paths, allowed in ((ro, 1 | 4 | 8), (rw, rights), (devices, 2 | 4 | (1 << 14)), (list_only, 1 << 3)):
            for path in paths:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    access = allowed & rights
                    if not stat.S_ISDIR(os.fstat(fd).st_mode):
                        access &= 1 | 2 | 4 | (1 << 14)
                    _syscheck(syscall(445, rules, 1, ct.byref(Rule(access, fd)), 0), 'landlock_add_rule')
                finally:
                    os.close(fd)
        _syscheck(syscall(446, rules, 0), 'landlock_restrict_self')
    finally:
        os.close(rules)


def _seccomp(allow_network, allow_child_sessions=False):
    lib = ct.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    class ScmpArgCmp(ct.Structure):
        _fields_ = [('arg', ct.c_uint), ('op', ct.c_int), ('datum_a', ct.c_uint64), ('datum_b', ct.c_uint64)]

    lib.seccomp_rule_add_array.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint, ct.POINTER(ScmpArgCmp)]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [ct.c_void_p]
    rules = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not rules:
        raise MemoryError('seccomp_init')
    deny = [] if allow_child_sessions else ['setsid', 'setpgid']
    deny += ('unshare setns mount ptrace process_vm_readv process_vm_writev pidfd_getfd bpf perf_event_open '
             'io_uring_setup open_by_handle_at keyctl add_key request_key').split()
    if not allow_network:
        deny += ['bind', 'accept', 'accept4', 'listen']
    try:
        for name in deny:
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add_array(rules, 0x00050001, nr, 0, None):  # EPERM
                raise RuntimeError('seccomp_rule_add failed')
        if not allow_network:
            nr = lib.seccomp_syscall_resolve_name(b'socket')
            if nr < 0:
                raise RuntimeError('cannot resolve socket syscall')
            allowed = {socket.AF_UNIX, socket.AF_NETLINK}
            upper = max(allowed)
            # libseccomp rejects two comparisons on the same argument in one rule.
            # EQ for the gaps, unsigned GT for the entire tail (including dirty high bits).
            comparisons = [(4, n) for n in range(upper) if n not in allowed] + [(6, upper)]
            for op, family in comparisons:
                cmp = ScmpArgCmp(0, op, family, 0)
                if lib.seccomp_rule_add_array(rules, 0x00050001, nr, 1, ct.byref(cmp)):
                    raise RuntimeError('seccomp socket rule failed')
        if lib.seccomp_load(rules):
            raise RuntimeError('seccomp_load failed')
    finally:
        lib.seccomp_release(rules)


def _descendants(root_pid):
    parents = {}
    for name in os.listdir('/proc'):
        if name.isdecimal():
            with suppress(OSError, IndexError, ValueError):
                data = Path('/proc', name, 'stat').read_text(errors='replace')
                parents[int(name)] = int(data.rpartition(')')[2].split(None, 2)[1])
    tree = {root_pid}
    while children := {pid for pid, parent in parents.items() if parent in tree} - tree:
        tree.update(children)
    return tree - {root_pid}


def _reap_subtree(root_pid, first_sig=signal.SIGTERM, grace=0.3):
    for sig, timeout in ((first_sig, grace), (signal.SIGKILL, 0.7)):
        deadline = time.monotonic() + timeout
        while True:
            for pid in _descendants(root_pid):
                with suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, sig)
            try:
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                return
            except PermissionError:
                pass  # Retry within the bounded reap window.
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
    raise RuntimeError('failed to reap child sessions')


def _supervise_child(libc):
    """Only the forked worker returns to the launcher for exec."""
    _syscheck(libc.prctl(36, 1, 0, 0, 0), 'PR_SET_CHILD_SUBREAPER')
    root_pid = os.getpid()
    stop_sig = None
    waiting = False

    def stop(sig, frame):
        nonlocal stop_sig
        if stop_sig is None:
            stop_sig = sig
            if waiting:  # Python restarts waitpid if the handler returns normally.
                raise InterruptedError

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    pid = os.fork()
    if pid == 0:
        _syscheck(libc.prctl(1, signal.SIGKILL, 0, 0, 0), 'PR_SET_PDEATHSIG')
        if os.getppid() != root_pid:
            raise RuntimeError('supervisor exited')
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        return
    try:
        waiting = True
        while stop_sig is None:
            done, status = os.waitpid(-1, 0)
            if done == pid:
                break
        waiting = False
    except InterruptedError:
        pass
    finally:
        _reap_subtree(root_pid)
    raise SystemExit(128 + stop_sig if stop_sig else os.waitstatus_to_exitcode(status))


def _launcher(config, cmd):
    libc = ct.CDLL(None, use_errno=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    limit = config['limit']
    if limit is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    if config['fallback']:
        if config['account'] is not None:
            uid, gid, groups = config['account']
            os.setgroups(groups)
            os.setgid(gid)
            os.setuid(uid)
        elif os.geteuid() == 0:
            raise PermissionError('refusing root fallback worker execution')
        for option, value in ((38, 1), (4, 0), (1, signal.SIGKILL)):
            _syscheck(libc.prctl(option, value, 0, 0, 0), 'prctl')
        if os.getppid() != config['parent']:
            raise RuntimeError('judge exited')
        allow_child_sessions = config.get('allow_child_sessions', False)
        _seccomp(config['network'], allow_child_sessions=allow_child_sessions)
        if config['isolation_mode'].endswith('+landlock+seccomp'):
            _landlock(libc, config['ro'], config['rw'], config['nodes'], list_only=config.get('list_only', ()))
        else:
            # Stock Ascend cards can share a non-root owner or group across all slots.
            assigned_ids = set()
            if config.get('kind') == 'npu' and config.get('preload_filter'):
                for node in config['nodes']:
                    if not re.fullmatch(r'/dev/davinci\d+', node):
                        continue
                    try:
                        st = os.stat(node)
                    except OSError:
                        continue
                    if st.st_mode & 0o006:
                        continue
                    if st.st_uid > 0:
                        assigned_ids.add(('uid', st.st_uid))
                    if st.st_gid > 0:
                        assigned_ids.add(('gid', st.st_gid))
            for name in os.listdir('/dev'):
                if config.get('kind') == 'cpu' and name.startswith('davinci'):
                    continue
                if re.fullmatch(r'(?:davinci|nvidia)\d+', name):
                    path = '/dev/' + name
                    if path not in config['nodes'] and (os.access(path, os.R_OK) or os.access(path, os.W_OK)):
                        if assigned_ids and name.startswith('davinci'):
                            with suppress(OSError):
                                st = os.stat(path)
                                if not (st.st_mode & 0o006) and (('uid', st.st_uid) in assigned_ids
                                                                or ('gid', st.st_gid) in assigned_ids):
                                    continue
                        raise PermissionError('DAC permits access to an unassigned device')
        if allow_child_sessions:
            _supervise_child(libc)
    executable = cmd[0] if os.path.dirname(cmd[0]) else shutil.which(cmd[0])
    if executable is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), cmd[0])
    env = os.environ.copy()
    if config.get('preload_filter'):
        card = str(config['allowed_davinci_id'])
        env.update(LD_PRELOAD=config['preload_filter'], KANON_ALLOWED_DAVINCI_ID=card,
                   ASCEND_RT_VISIBLE_DEVICES=card)
    os.execve(executable, cmd, env)


def _redact_env_values(text, env):
    for key, value in env.items():
        if len(value) >= 8 and (_SENSITIVE.search(key) or re.search(r'token|hidden', key, re.I)):
            text = text.replace(value, '<redacted>')
    return text


def _scrub(text, env):
    for source in (os.environ, env):
        text = _redact_env_values(text, source)
    text = _PATH.sub('<path>', text)
    return '\n'.join('<redacted>' if _SENSITIVE.search(line) else ''.join(c if c.isprintable() else ' ' for c in line)
                     for line in text.splitlines())


class _Log(threading.Thread):
    def __init__(self, stream):
        super().__init__(daemon=True)
        self.stream = stream
        self.data = bytearray()

    def run(self):
        error = False
        truncated = False
        head_cap = _LIMIT // 2
        marker = b'\n...[truncated]...\n'
        tail_cap = _LIMIT - head_cap - len(marker)
        with self.stream:
            while chunk := os.read(self.stream.fileno(), 8192):
                self.data.extend(chunk)
                if not error:
                    where = self.data.lower().find(b'error:', max(0, len(self.data) - len(chunk) - 6))
                    if where >= 0:
                        del self.data[:max(0, where - 1024)]
                        error = True
                    else:
                        del self.data[:-_LIMIT]
                if error and len(self.data) > head_cap + tail_cap:
                    del self.data[head_cap:-tail_cap]
                    truncated = True
        if error and truncated:
            self.data[head_cap:head_cap] = marker


def _kill(pid):
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def _auto_device(env):
    for kind, key in _MASK.items():
        if key in env:
            if env[key].strip():
                return f'{kind}:0'
        elif kind == 'npu':
            cards = (int(p.name[7:]) for p in Path('/dev').glob('davinci[0-9]*')
                     if re.fullmatch(r'davinci[0-9]+', p.name) and p.exists())
            card = min(cards, default=None)
            if card is not None:
                return f'npu:{card}'
        elif _nodes(kind, 0)[0].exists():
            return f'{kind}:0'
    return 'cpu'


@contextmanager
def _session(cmd, *, cwd, env, ro_binds, rw_binds, device, timeout, allow_network=False,
             fsize_limit_bytes=None, preload_filter=True, pass_fds=(), allow_child_sessions: bool = False):
    if timeout <= 0 or not cmd or (fsize_limit_bytes is not None and fsize_limit_bytes < 0):
        raise ValueError('invalid subprocess parameters')
    kind, index = parse_device(device)
    if kind == 'auto':
        kind, index = parse_device(_auto_device(env))
    child, card = narrow_visible_devices(kind, index, {k: v for k, v in env.items() if k in _ENV})
    child.setdefault('PATH', os.defpath)
    child.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    isolation_mode = resolve_isolation_mode(kind)
    use_bwrap = isolation_mode == 'bwrap'
    account = select_unprivileged_account(kind, card if kind != 'cpu' else None)
    if not use_bwrap and account is None and os.geteuid() == 0:
        raise PermissionError('execution as root without bubblewrap requires a non-root worker account')
    nodes = _nodes(kind, card)
    cwd = Path(cwd).resolve(strict=True)
    prefixes = (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
    extra_site = [p for p in map(Path, filter(None, sys.path)) if p.name in ('site-packages', 'dist-packages')
                  and p.is_dir() and (any(p.resolve().is_relative_to(root) for root in prefixes)
                                      or (p / 'torch').exists() or (p / 'numpy').exists())]
    system = ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/sys', '/etc/alternatives', '/etc/ld.so.cache', '/etc/ascend_install.info', sys.prefix, sys.base_prefix, *extra_site)
    if not use_bwrap:
        system += ('/etc', '/proc', '/usr/local/Ascend')
    ro = [Path(p).absolute() for p in system if Path(p).exists()]
    ro += [Path(p).resolve(strict=True) for p in ro_binds]
    rw = [Path(p).resolve(strict=True) for p in rw_binds]
    if not use_bwrap and kind == 'npu' and Path('/dev/shm').exists():
        rw.append(Path('/dev/shm'))
    if use_bwrap and not any(cwd.is_relative_to(p) for p in ro + rw):
        raise ValueError('cwd not declared in bind list')
    hidden = env.get('KANON_JUDGE_HIDDEN_DIR') or os.getenv('KANON_JUDGE_HIDDEN_DIR')
    local_cfg = (Path(__file__).resolve().parents[2] / 'configs/local').resolve()
    private = [local_cfg] if local_cfg.exists() else []
    if hidden:
        private.append(Path(hidden).resolve())
    if any(cwd.is_relative_to(p) for p in private):
        raise PermissionError('cwd overlaps judge data')
    for path in ro + rw:
        p = path.resolve()
        if p == Path('/') or any(d.is_relative_to(p) or p.is_relative_to(d) for d in private):
            raise PermissionError('mount overlaps judge data')
    with tempfile.TemporaryDirectory(prefix='kanon-filter-', dir='/tmp') as tmp:
        preload_path = None
        if kind == 'npu' and preload_filter:
            compiled = ensure_ascend_device_filter()
            if compiled is None:
                raise RuntimeError('Ascend enumeration filter unavailable')
            dest = Path(tmp) / compiled.name
            shutil.copyfile(compiled, dest)
            dest.chmod(0o555)
            Path(tmp).chmod(0o711)
            ro.append(dest)
            preload_path = str(dest)
        command = list(cmd)
        if use_bwrap:
            wrap = [detect_bwrap(), '--die-with-parent', '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-uts',
                    '--cap-drop', 'ALL', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
            if not allow_network:
                wrap.append('--unshare-net')
            if account:
                uid, gid, groups = account
                wrap.extend(['--uid', str(uid), '--gid', str(groups[0] if groups else gid)])
            for paths, option in ((ro, '--ro-bind'), (rw, '--bind'), (nodes, '--dev-bind')):
                for path in sorted(set(paths), key=lambda p: (len(p.parts), str(p))):
                    wrap.extend((option, str(path), str(path)))
            command = [*wrap, '--chdir', str(cwd), '--', *command]
        else:
            nodes.extend(map(Path, ('/dev/null', '/dev/zero', '/dev/random', '/dev/urandom')))
        config = dict(kind=kind, fallback=not use_bwrap, isolation_mode=isolation_mode, account=account,
                      parent=os.getpid(), network=allow_network, preload_filter=preload_path,
                      allow_child_sessions=allow_child_sessions,
                      allowed_davinci_id=card if preload_path else None,
                      list_only=['/dev'] if not use_bwrap and kind == 'npu' and Path('/dev').is_dir() else (),
                      ro=list(map(str, ro)), rw=list(map(str, rw)), nodes=list(map(str, nodes)), limit=fsize_limit_bytes)
        child.setdefault('USER', 'kanon')
        child.setdefault('LOGNAME', 'kanon')
        if kind == 'cpu':
            child.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
        if child.get('TMPDIR'):
            child.setdefault('TORCHINDUCTOR_CACHE_DIR', str(Path(child['TMPDIR']) / 'inductor'))
        launch = [sys.executable, '-I', '-S', '-B', str(Path(__file__).resolve()), json.dumps(config), *command]
        proc = subprocess.Popen(launch, cwd=cwd, env=child, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, pass_fds=pass_fds, start_new_session=True, umask=0o077)
        proc.isolation_mode = isolation_mode
        logs = [_Log(proc.stdout), _Log(proc.stderr)]
        deadline = time.monotonic() + timeout
        # The watchdog also covers callers blocked on worker I/O inside the session.
        watchdog_fired = False
        supervised = allow_child_sessions and not use_bwrap

        def terminate_group():
            nonlocal watchdog_fired
            watchdog_fired = True
            try:
                if supervised:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=1.5)
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=0.5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            finally:
                _kill(proc.pid)  # Stop descendants even if the supervisor already exited.

        timer = threading.Timer(timeout, terminate_group)
        timer.daemon = True
        timer.start()
        for log in logs:
            log.start()
        timed_out = False
        try:
            yield proc, deadline, logs
            proc.wait(timeout=max(0, deadline - time.monotonic()))
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd, timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            raise
        finally:
            timer.cancel()
            timer.join()
            if not watchdog_fired:
                if timed_out or supervised:
                    terminate_group()
                else:
                    _kill(proc.pid)
            proc.wait()
            for log in logs:
                log.join(timeout=1)


def _log_text(log, env):
    return _scrub(bytes(log.data).decode(errors='replace'), env).encode()[:_LIMIT].decode(errors='ignore')


def run_isolated_subprocess(cmd: Sequence[str], *, cwd: Path, env: Mapping[str, str], ro_binds: Sequence[Path],
                            rw_binds: Sequence[Path], device: str = 'cpu', timeout: float = 120.0,
                            allow_network: bool = False, fsize_limit_bytes: int | None = None,
                            preload_filter: bool = True, allow_child_sessions: bool = False) -> subprocess.CompletedProcess:
    with _session(cmd, cwd=cwd, env=env, ro_binds=ro_binds, rw_binds=rw_binds, device=device, timeout=timeout,
                  allow_network=allow_network, fsize_limit_bytes=fsize_limit_bytes, preload_filter=preload_filter,
                  allow_child_sessions=allow_child_sessions) as (proc, _, logs):
        pass  # _session waits, drains both streams, and reaps the process group.
    result = subprocess.CompletedProcess(list(cmd), proc.returncode, *(_log_text(log, env) for log in logs))
    result.isolation_mode = proc.isolation_mode
    return result


if __name__ == '__main__':
    _launcher(json.loads(sys.argv[1]), sys.argv[2:])
