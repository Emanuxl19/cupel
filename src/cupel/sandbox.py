"""Execution isolation backends for CUPEL Layer 2 (L2).

Provides three explicitly distinct isolation levels using 100% Python 3.11+ stdlib:

1. ``run_isolated_python`` (``subprocess`` mode — **NOT a security sandbox for hostile code**):
   Runs a child Python process with an allowlisted minimal environment (strips user API keys),
   an isolated temporary working directory, strict timeout + process-tree termination, and
   bounded O(1)-RAM stdout/stderr draining. Does NOT isolate host filesystem, network, or
   kernel syscalls.

2. ``run_isolated_python_bwrap`` (``bwrap`` mode — **Linux-only rootless namespace sandbox**):
   Executes untrusted code inside non-setuid Bubblewrap (``bwrap >= 0.8.0``) as an unprivileged
   non-root user, launched with an empty host environment (``env={}``, preventing
   ``/proc/1/environ`` host secret leakage), explicit mandatory namespaces (``--unshare-user``,
   ``--unshare-ipc``, ``--unshare-pid``, ``--unshare-net``, ``--unshare-uts``,
   ``--unshare-cgroup``), ``--disable-userns``, ``--as-pid-1`` (eliminating any separate PID 1
   reaper with inherited host limits), ``--die-with-parent``, ``--new-session``,
   ``--cap-drop ALL``, ``--clearenv`` + minimal ``--setenv``, allowlist-only read-only system &
   verified Python runtime binds (never ``--ro-bind / /``), fresh ``/proc``, read-only ``/dev``,
   ``--ro-bind`` ``/cupel_in``, zero writable host filesystem inodes (bounded anonymous pipe IPC),
   byte-capped ``--size <bytes> --tmpfs /tmp``, ``--remount-ro /``, ``--json-status-fd``
   setup/exec verification, and ``python -I -S -B -X utf8``. Paired in ``cupel.runner`` with
   session keyring isolation (``KEYCTL_JOIN_SESSION_KEYRING``) and lowered soft/hard
   ``RLIMIT_AS``, ``RLIMIT_NPROC``, ``RLIMIT_FSIZE``, and ``RLIMIT_CPU`` applied before loading
   candidate code. Fails closed with ``SandboxUnavailableError`` on non-Linux, host UID 0,
   setuid ``bwrap``, missing binary, or sandbox setup/exec failure — never silently downgrades
   to ``subprocess``.

3. ``run_isolated_python_container`` (``container`` mode — **OS-level OCI sandbox**):
   Executes untrusted code inside a Docker or Podman container with ``--network=none``,
   ``--read-only`` rootfs, ``--cap-drop=ALL``, ``--security-opt=no-new-privileges:true``,
   non-root ``--user=65534:65534``, ``--memory`` + equal ``--memory-swap``, ``--pids-limit``,
   ``--cpus``, ``noexec,nosuid,nodev`` tmpfs ``/tmp``, split ``:readonly`` input mount
   (``/cupel_in``) and separate output mount (``/cupel_out``), and ``python3 -I``.
   Fails closed with ``SandboxUnavailableError`` if no OCI runtime is installed — never
   silently downgrades to ``subprocess`` mode.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

from cupel._primitives import has_control_chars, is_strict_finite_number, is_strict_int

_DEFAULT_MAX_CAPTURE_BYTES = 65_536
_READ_CHUNK_BYTES = 8_192
_DEFAULT_CONTAINER_IMAGE = "python:3.13-slim"
_ALLOWED_CONTAINER_RUNTIMES = frozenset({"docker", "podman"})
_CONTAINER_IMAGE_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._/@:-]{0,255}\Z")
_CONTAINER_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SCRIPT_NAME_RE = re.compile(r"\A[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\Z")
_MIN_CONTAINER_MEM_MB = 32
_MAX_CONTAINER_MEM_MB = 65_536
_MIN_PIDS_LIMIT = 8
_MAX_PIDS_LIMIT = 4_096
_MIN_CPUS = 0.1
_MAX_CPUS = 64.0
_MIN_TMPFS_MB = 4
_MAX_TMPFS_MB = 4_096
_BWRAP_SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32")
_BWRAP_FORBIDDEN_ROOTS = frozenset(
    {
        "/",
        "/home",
        "/root",
        "/etc",
        "/var",
        "/tmp",
        "/proc",
        "/dev",
        "/sys",
        "/run",
        "/opt",
        "/mnt",
        "/media",
        "/boot",
        "/srv",
    }
)
_BWRAP_FORBIDDEN_SUBTREES = frozenset(
    {"proc", "dev", "sys", "run", "etc", "tmp", "var", "root", "cupel_in", "cupel_out"}
)
_BWRAP_SENSITIVE_DIR_NAMES = frozenset(
    {".ssh", ".aws", ".gnupg", ".kube", ".docker", ".config", ".git", ".env"}
)
_BWRAP_PROJECT_SENTINELS = frozenset({".git", ".env", "pyproject.toml", "problem.toml", "setup.py", ".ssh"})
_BWRAP_VALID_BIN_PARENTS = frozenset({"bin", "sbin"})
_BWRAP_MASKED_PROC_FILES = ("/proc/keys", "/proc/key-users")

_BwrapHostProbes = tuple[
    Callable[[Path], bool],
    Callable[[Path], bool],
    Callable[[Path], bool],
    Callable[[Path], str],
]


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when a requested OS-level sandbox backend is unavailable."""


@dataclass(slots=True)
class SandboxRunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    ipc_output: bytes | None = None
    ipc_overflow: bool = False


def build_clean_env(
    work_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal environment dict that never leaks user credentials."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "TEMP": str(work_dir),
        "TMP": str(work_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
            val = os.environ.get(key)
            if val:
                env[key] = val
    else:
        env["HOME"] = str(work_dir)

    if extra_env:
        env.update(extra_env)
    return env


def _trim_tail_chunks(chunks: deque[bytes], kept: int, max_bytes: int) -> int:
    """Drop only the excess leading bytes so the exact last ``max_bytes`` remain."""
    excess = kept - max_bytes
    while excess > 0 and chunks:
        head = chunks[0]
        if len(head) <= excess:
            chunks.popleft()
            excess -= len(head)
            kept -= len(head)
        else:
            chunks[0] = head[excess:]
            kept -= excess
            excess = 0
    return kept


def _drain_stream_bounded(stream: IO[bytes] | None, max_bytes: int, sink: list[bytes]) -> None:
    """Drain a pipe in fixed chunks, retaining the exact last ``max_bytes`` bytes in O(1) RAM."""
    if stream is None:
        return
    chunks: deque[bytes] = deque()
    kept = 0
    try:
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            chunks.append(chunk)
            kept += len(chunk)
            if kept > max_bytes:
                kept = _trim_tail_chunks(chunks, kept, max_bytes)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            stream.close()
    sink.append(b"".join(chunks))


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Best-effort termination of the child process and any spawned process group."""
    if proc.poll() is not None:
        return
    try:
        killpg = getattr(os, "killpg", None)
        sigkill = getattr(signal, "SIGKILL", None)
        if os.name != "nt" and callable(killpg) and sigkill is not None:
            killpg(proc.pid, sigkill)
        else:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
            if proc.poll() is None:
                proc.kill()
    except (OSError, subprocess.SubprocessError):
        with contextlib.suppress(OSError):
            proc.kill()


def _drain_ipc_fd_bounded(fd: int, max_bytes: int, sink: list[tuple[bytes, bool]]) -> None:
    """Drain an anonymous IPC pipe up to ``max_bytes`` bytes, breaking early on overflow."""
    chunks: list[bytes] = []
    total = 0
    overflow = False
    try:
        while True:
            chunk = os.read(fd, _READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                overflow = True
                break
            chunks.append(chunk)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    sink.append((b"".join(chunks), overflow))


def _close_fds_quietly(fds: Sequence[int]) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


class _BwrapStatusTracker:
    """Single-owner bounded reader for ``bwrap --json-status-fd`` (PID 1 kill handle + exit-code)."""

    def __init__(self, status_r: int) -> None:
        self._lock = threading.Lock()
        self._status_r: int | None = status_r
        self._child_pid: int | None = None
        self._pidfd: int | None = None
        self._thread: threading.Thread | None = None
        self.has_exit_code = False

    def _parse_line(self, line: str) -> None:
        text = line.strip()
        if not text:
            return
        try:
            obj = json.loads(text)
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        if "exit-code" in obj and is_strict_int(obj["exit-code"]):
            self.has_exit_code = True
        raw_pid = obj.get("child-pid")
        if is_strict_int(raw_pid) and raw_pid > 0:
            self._record_child_pid(raw_pid)

    def _record_child_pid(self, child_pid: int) -> None:
        pidfd_open = getattr(os, "pidfd_open", None)
        opened_fd: int | None = None
        if callable(pidfd_open):
            with contextlib.suppress(OSError):
                opened_fd = int(pidfd_open(child_pid, 0))
        with self._lock:
            if self._child_pid is None:
                self._child_pid = child_pid
                self._pidfd = opened_fd
                opened_fd = None
        if opened_fd is not None:
            _close_fds_quietly([opened_fd])

    def _drain(self, fd: int) -> None:
        buf = bytearray()
        total = 0
        try:
            while total < 4096:
                chunk = os.read(fd, 4096 - total)
                if not chunk:
                    break
                total += len(chunk)
                buf.extend(chunk)
                while b"\n" in buf:
                    raw_line, _, rest = buf.partition(b"\n")
                    buf = bytearray(rest)
                    self._parse_line(raw_line.decode("utf-8", errors="replace"))
            if buf:
                self._parse_line(buf.decode("utf-8", errors="replace"))
        except OSError:
            pass
        finally:
            _close_fds_quietly([fd])

    def start(self) -> None:
        if self._status_r is None:
            return
        fd = self._status_r
        t = threading.Thread(target=self._drain, args=(fd,), daemon=True)
        t.start()
        self._status_r = None  # ownership transferred to _drain thread only after start() succeeds
        self._thread = t

    def join(self, timeout: float) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def kill_child(self) -> None:
        with self._lock:
            pidfd = self._pidfd
            child_pid = self._child_pid
        sigkill = getattr(signal, "SIGKILL", None)
        if sigkill is None:
            return
        pidfd_send = getattr(signal, "pidfd_send_signal", None)
        if pidfd is not None and callable(pidfd_send):
            with contextlib.suppress(OSError):
                pidfd_send(pidfd, sigkill)
                return
        if child_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(child_pid, sigkill)

    def close(self) -> None:
        with self._lock:
            pidfd = self._pidfd
            self._pidfd = None
            status_r = self._status_r
            self._status_r = None
        to_close = [fd for fd in (pidfd, status_r) if fd is not None]
        if to_close:
            _close_fds_quietly(to_close)


def _stop_child_proc(proc: subprocess.Popen[bytes], on_timeout: Callable[[], None] | None) -> None:
    if on_timeout is not None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            on_timeout()
    _terminate_process_tree(proc)


def _run_popen_bounded(
    cmd: Sequence[str],
    *,
    cwd: Path | None,
    env: dict[str, str] | None,
    timeout_seconds: float,
    max_capture_bytes: int,
    on_timeout: Callable[[], None] | None = None,
    pass_fds: tuple[int, ...] = (),
    close_parent_fds: tuple[int, ...] = (),
    ipc_read_fd: int | None = None,
    max_ipc_bytes: int = 1_048_576,
    status_tracker: _BwrapStatusTracker | None = None,
) -> SandboxRunResult:
    cap = max(1024, int(max_capture_bytes))
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if cwd is not None:
        popen_kwargs["cwd"] = str(cwd)
    if env is not None:
        popen_kwargs["env"] = env
    if pass_fds:
        popen_kwargs["pass_fds"] = pass_fds
    if os.name == "nt":
        popen_kwargs["creationflags"] = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True

    t0 = time.perf_counter()
    pending_ipc_fd = ipc_read_fd
    try:
        proc: subprocess.Popen[bytes] = subprocess.Popen(list(cmd), **popen_kwargs)
    except BaseException:
        _close_fds_quietly(close_parent_fds)
        if pending_ipc_fd is not None:
            _close_fds_quietly([pending_ipc_fd])
        raise
    _close_fds_quietly(close_parent_fds)

    out_sink: list[bytes] = []
    err_sink: list[bytes] = []
    ipc_sink: list[tuple[bytes, bool]] = []
    t_out = threading.Thread(target=_drain_stream_bounded, args=(proc.stdout, cap, out_sink), daemon=True)
    t_err = threading.Thread(target=_drain_stream_bounded, args=(proc.stderr, cap, err_sink), daemon=True)
    t_ipc: threading.Thread | None = None
    timed_out = False
    try:
        t_out.start()
        t_err.start()
        if status_tracker is not None:
            status_tracker.start()
        if pending_ipc_fd is not None:
            t_ipc = threading.Thread(
                target=_drain_ipc_fd_bounded,
                args=(pending_ipc_fd, max(16, int(max_ipc_bytes)), ipc_sink),
                daemon=True,
            )
            t_ipc.start()
            pending_ipc_fd = None  # ownership transferred to t_ipc only after start() succeeds
        returncode = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _stop_child_proc(proc, on_timeout)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        returncode = -1
    except BaseException:
        if pending_ipc_fd is not None:
            _close_fds_quietly([pending_ipc_fd])
            pending_ipc_fd = None
        _stop_child_proc(proc, on_timeout)
        raise

    join_timeout = 0.5 if timed_out else 2.0
    t_out.join(timeout=join_timeout)
    t_err.join(timeout=join_timeout)
    if t_ipc is not None:
        t_ipc.join(timeout=join_timeout)
    if status_tracker is not None:
        status_tracker.join(join_timeout)

    stdout_text = (out_sink[0] if out_sink else b"").decode("utf-8", errors="replace")
    stderr_text = (err_sink[0] if err_sink else b"").decode("utf-8", errors="replace")
    ipc_bytes, ipc_over = ipc_sink[0] if ipc_sink else (None, False)
    return SandboxRunResult(
        returncode=returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        duration_seconds=time.perf_counter() - t0,
        ipc_output=ipc_bytes,
        ipc_overflow=ipc_over,
    )


def run_isolated_python(
    script_path: Path,
    *,
    cwd: Path,
    timeout_seconds: float = 15.0,
    extra_env: dict[str, str] | None = None,
    python_executable: str | None = None,
    script_args: Sequence[str] = (),
    max_capture_bytes: int = _DEFAULT_MAX_CAPTURE_BYTES,
) -> SandboxRunResult:
    """Execute a Python script in an isolated subprocess (NOT an OS security sandbox)."""
    py_exe = python_executable or sys.executable
    env = build_clean_env(cwd, extra_env=extra_env)
    cmd = [py_exe, str(script_path), *[str(a) for a in script_args]]
    return _run_popen_bounded(
        cmd,
        cwd=cwd,
        env=env,
        timeout_seconds=timeout_seconds,
        max_capture_bytes=max_capture_bytes,
    )


def resolve_container_runtime(preferred: str | None = None) -> str:
    """Resolve an OCI container runtime executable (``docker`` or ``podman``), failing closed."""
    if preferred is not None:
        if preferred not in _ALLOWED_CONTAINER_RUNTIMES:
            raise ValueError(
                f"Unsupported container runtime {preferred!r}; allowed: {sorted(_ALLOWED_CONTAINER_RUNTIMES)}"
            )
        candidates: tuple[str, ...] = (preferred,)
    else:
        candidates = ("docker", "podman")
    for name in candidates:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise SandboxUnavailableError(
        f"No OCI container runtime ({'/'.join(candidates)}) found on PATH. "
        "Install Docker/Podman or explicitly choose sandbox_mode='subprocess' (non-hostile code only)."
    )


def _validate_bind_dir(path: Path, label: str) -> str:
    resolved = path.resolve()
    raw = str(resolved)
    if not raw or "," in raw or '"' in raw or has_control_chars(raw):
        raise ValueError(f"Unsafe {label} bind mount path: {raw!r}")
    return raw


def validate_bwrap_options(*, memory_mb: int, pids_limit: int, tmpfs_mb: int = 64) -> None:
    """Validate rootless Bubblewrap resource parameters eagerly (fail-closed)."""
    if not is_strict_int(memory_mb) or not (_MIN_CONTAINER_MEM_MB <= memory_mb <= _MAX_CONTAINER_MEM_MB):
        raise ValueError(f"memory_mb must be an int in [{_MIN_CONTAINER_MEM_MB}, {_MAX_CONTAINER_MEM_MB}]")
    if not is_strict_int(pids_limit) or not (_MIN_PIDS_LIMIT <= pids_limit <= _MAX_PIDS_LIMIT):
        raise ValueError(f"pids_limit must be an int in [{_MIN_PIDS_LIMIT}, {_MAX_PIDS_LIMIT}]")
    if not is_strict_int(tmpfs_mb) or not (_MIN_TMPFS_MB <= tmpfs_mb <= _MAX_TMPFS_MB):
        raise ValueError(f"tmpfs_mb must be an int in [{_MIN_TMPFS_MB}, {_MAX_TMPFS_MB}]")


def validate_container_options(
    *,
    image: str,
    memory_mb: int,
    pids_limit: int,
    cpus: float = 1.0,
    tmpfs_mb: int = 64,
) -> None:
    """Validate OCI container security and resource parameters eagerly (fail-closed)."""
    if (
        not isinstance(image, str)
        or not _CONTAINER_IMAGE_RE.match(image)
        or ".." in image
        or has_control_chars(image)
    ):
        raise ValueError(f"Invalid container image reference: {image!r}")
    validate_bwrap_options(memory_mb=memory_mb, pids_limit=pids_limit, tmpfs_mb=tmpfs_mb)
    if not is_strict_finite_number(cpus) or not (_MIN_CPUS <= float(cpus) <= _MAX_CPUS):
        raise ValueError(f"cpus must be a finite number in [{_MIN_CPUS}, {_MAX_CPUS}]")


def build_container_command(
    *,
    runtime: str,
    image: str,
    container_name: str,
    in_dir: Path,
    out_dir: Path,
    script_name: str,
    script_args: Sequence[str] = (),
    memory_mb: int = 256,
    pids_limit: int = 64,
    cpus: float = 1.0,
    tmpfs_mb: int = 64,
) -> list[str]:
    """Build a hardened OCI ``run`` argv with strict validation of every security parameter."""
    runtime_base = Path(runtime).stem.lower()
    if runtime_base not in _ALLOWED_CONTAINER_RUNTIMES:
        raise ValueError(f"Unsupported container runtime binary: {runtime!r}")
    validate_container_options(
        image=image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        cpus=cpus,
        tmpfs_mb=tmpfs_mb,
    )
    if not isinstance(container_name, str) or not _CONTAINER_NAME_RE.match(container_name):
        raise ValueError(f"Invalid container_name: {container_name!r}")
    if not isinstance(script_name, str) or not _SCRIPT_NAME_RE.match(script_name) or ".." in script_name:
        raise ValueError(f"Invalid container script_name: {script_name!r}")

    in_src = _validate_bind_dir(in_dir, "in_dir")
    out_src = _validate_bind_dir(out_dir, "out_dir")
    return [
        runtime,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        f"--pids-limit={pids_limit}",
        f"--memory={memory_mb}m",
        f"--memory-swap={memory_mb}m",
        f"--cpus={float(cpus):.2f}",
        "--user=65534:65534",
        f"--tmpfs=/tmp:rw,noexec,nosuid,nodev,size={tmpfs_mb}m",
        "--mount",
        f"type=bind,source={in_src},target=/cupel_in,readonly",
        "--mount",
        f"type=bind,source={out_src},target=/cupel_out",
        "--workdir=/tmp",
        "--env",
        "HOME=/tmp",
        "--env",
        "TMPDIR=/tmp",
        "--env",
        "PYTHONNOUSERSITE=1",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUTF8=1",
        image,
        "python3",
        "-I",
        f"/cupel_in/{script_name}",
        *[str(a) for a in script_args],
    ]


def run_isolated_python_container(
    script_name: str,
    *,
    in_dir: Path,
    out_dir: Path,
    timeout_seconds: float = 15.0,
    script_args: Sequence[str] = (),
    image: str = _DEFAULT_CONTAINER_IMAGE,
    memory_mb: int = 256,
    pids_limit: int = 64,
    cpus: float = 1.0,
    tmpfs_mb: int = 64,
    preferred_runtime: str | None = None,
    max_capture_bytes: int = _DEFAULT_MAX_CAPTURE_BYTES,
) -> SandboxRunResult:
    """Execute a staged Python script inside a hardened OCI container (fail-closed)."""
    validate_container_options(
        image=image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        cpus=cpus,
        tmpfs_mb=tmpfs_mb,
    )
    runtime_path = resolve_container_runtime(preferred_runtime)
    container_name = f"cupel-run-{secrets.token_hex(8)}"
    cmd = build_container_command(
        runtime=runtime_path,
        image=image,
        container_name=container_name,
        in_dir=in_dir,
        out_dir=out_dir,
        script_name=script_name,
        script_args=script_args,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        cpus=cpus,
        tmpfs_mb=tmpfs_mb,
    )

    def _force_rm_container() -> None:
        subprocess.run(
            [runtime_path, "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )

    try:
        return _run_popen_bounded(
            cmd,
            cwd=None,
            env=None,
            timeout_seconds=timeout_seconds,
            max_capture_bytes=max_capture_bytes,
            on_timeout=_force_rm_container,
        )
    except OSError as exc:
        raise SandboxUnavailableError(f"Failed to launch container runtime {runtime_path!r}: {exc}") from exc


def _validate_bwrap_binary_ref(raw: str) -> str:
    if not isinstance(raw, str) or not raw or has_control_chars(raw) or "\\" in raw or "//" in raw:
        raise ValueError(f"Invalid bwrap runtime path: {raw!r}")
    posix = PurePosixPath(raw)
    if ".." in posix.parts or posix.name != "bwrap":
        raise ValueError(f"Unsupported bwrap runtime binary: {raw!r}")
    if raw != "bwrap" and not raw.startswith("/"):
        raise ValueError(f"bwrap runtime must be 'bwrap' or an absolute POSIX path, got {raw!r}")
    return raw


def _is_posix() -> bool:
    return os.name != "nt"


def _check_bwrap_binary_rootless(resolved: str) -> None:
    if not _is_posix():
        return
    try:
        st = os.stat(resolved)
    except OSError as exc:
        raise SandboxUnavailableError(f"Unable to stat bwrap binary {resolved!r}: {exc}") from exc
    if st.st_mode & (stat.S_ISUID | stat.S_ISGID):
        raise SandboxUnavailableError(
            f"Refusing setuid/setgid bwrap binary {resolved!r} for rootless sandbox backend"
        )


def _check_bwrap_caller_unprivileged() -> None:
    if not _is_posix():
        return
    getuid = getattr(os, "getuid", None)
    geteuid = getattr(os, "geteuid", None)
    if (callable(getuid) and getuid() == 0) or (callable(geteuid) and geteuid() == 0):
        raise SandboxUnavailableError(
            "sandbox_mode='bwrap' requires an unprivileged non-root caller "
            "(host UID 0 is exempt from Linux RLIMIT_NPROC enforcement)"
        )


def resolve_bwrap_runtime(preferred: str | None = None) -> str:
    """Resolve the Linux rootless Bubblewrap (``bwrap``) executable, failing closed."""
    target = _validate_bwrap_binary_ref(preferred) if preferred is not None else "bwrap"
    if not sys.platform.startswith("linux"):
        raise SandboxUnavailableError(
            f"sandbox_mode='bwrap' requires Linux namespaces (current platform: {sys.platform!r}). "
            "Use sandbox_mode='container' or explicitly choose sandbox_mode='subprocess' (non-hostile code only)."
        )
    _check_bwrap_caller_unprivileged()
    resolved = shutil.which(target)
    if resolved:
        _check_bwrap_binary_rootless(resolved)
        return resolved
    raise SandboxUnavailableError(
        f"Bubblewrap binary ({target!r}) not found on PATH. "
        "Install bubblewrap (e.g. `apt install bubblewrap`) or use sandbox_mode='container'."
    )


def _validate_bwrap_posix_path(raw: str, label: str) -> str:
    if (
        not isinstance(raw, str)
        or not raw
        or has_control_chars(raw)
        or "\\" in raw
        or "," in raw
        or '"' in raw
        or ":" in raw
        or "$" in raw
        or "//" in raw
    ):
        raise ValueError(f"Unsafe {label} path: {raw!r}")
    if not raw.startswith("/"):
        raise ValueError(f"{label} must be an absolute POSIX path, got {raw!r}")
    if any(seg in {".", ".."} for seg in raw.split("/")):
        raise ValueError(f"{label} must not contain dot segments: {raw!r}")
    return str(PurePosixPath(raw))


def _validate_bwrap_ro_bind_path(raw: str) -> str:
    norm = _validate_bwrap_posix_path(raw, "extra_ro_binds entry")
    if norm in _BWRAP_FORBIDDEN_ROOTS:
        raise ValueError(f"Refusing overly broad bwrap bind mount: {norm!r}")
    parts = PurePosixPath(norm).parts
    if len(parts) >= 2 and parts[1] in _BWRAP_FORBIDDEN_SUBTREES:
        raise ValueError(f"Refusing sensitive bwrap bind mount subtree: {norm!r}")
    if any(seg in _BWRAP_SENSITIVE_DIR_NAMES for seg in parts[1:]):
        raise ValueError(f"Refusing sensitive directory segment in bwrap bind mount: {norm!r}")
    if len(parts) >= 2 and parts[1] == "home":
        if len(parts) <= 3:
            raise ValueError(f"Refusing user home directory bwrap bind mount: {norm!r}")
        if len(parts) == 4 and parts[3].startswith("."):
            raise ValueError(f"Refusing top-level home dot-directory bwrap bind mount: {norm!r}")
    return norm


def _validate_bwrap_staging_dir(path: Path, label: str) -> str:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked bwrap {label}: {path!r}")
    raw = _validate_bind_dir(path, label)
    if not path.is_dir():
        raise ValueError(f"bwrap {label} must be an existing directory: {raw!r}")
    posix_raw = raw.replace("\\", "/")
    if posix_raw in _BWRAP_FORBIDDEN_ROOTS:
        raise ValueError(f"Refusing overly broad bwrap {label}: {raw!r}")
    parts = PurePosixPath(posix_raw).parts
    if len(parts) == 3 and parts[1] == "home":
        raise ValueError(f"Refusing user home directory as bwrap {label}: {raw!r}")
    if len(parts) >= 2 and parts[1] in {"proc", "dev", "sys", "run", "etc", "root"}:
        raise ValueError(f"Refusing sensitive subtree as bwrap {label}: {raw!r}")
    return raw


def _is_verified_python_prefix(prefix: str) -> bool:
    """Confirm ``prefix`` looks like a dedicated Python runtime root, not a user project tree."""
    for sentinel in _BWRAP_PROJECT_SENTINELS:
        if os.path.exists(f"{prefix}/{sentinel}"):
            return False
    for lib_name in ("lib", "lib64"):
        lib_dir = f"{prefix}/{lib_name}"
        if not os.path.isdir(lib_dir):
            continue
        try:
            entries = os.listdir(lib_dir)
        except OSError:
            continue
        for entry in entries:
            if entry.startswith("python") and os.path.isfile(f"{lib_dir}/{entry}/os.py"):
                return True
    return False


def _is_safe_usr_symlink_target(target: str) -> bool:
    if not target or has_control_chars(target) or "\\" in target or "//" in target:
        return False
    if ".." in PurePosixPath(target).parts:
        return False
    stripped = target.lstrip("/")
    return stripped in {"usr", "lib"} or stripped.startswith(("usr/", "lib/"))


def _is_covered_by_system_binds(posix_path: str) -> bool:
    if posix_path == "/":
        return True
    return any(posix_path == base or posix_path.startswith(f"{base}/") for base in _BWRAP_SYSTEM_DIRS)


def _resolve_bwrap_python_and_binds(python_executable: str | None) -> tuple[str, tuple[str, ...]]:
    """Resolve the host Python executable and minimal verified read-only prefix(es) outside /usr."""
    if python_executable is not None:
        _validate_bwrap_posix_path(python_executable, "python_executable")
    if not _is_posix():
        return (python_executable or "/usr/bin/python3"), ()

    raw_py = python_executable or sys.executable
    real_py = os.path.realpath(raw_py)
    py_norm = _validate_bwrap_posix_path(real_py, "python_executable")
    py_path = PurePosixPath(py_norm)
    if len(py_path.parts) >= 2 and py_path.parts[1] in _BWRAP_FORBIDDEN_SUBTREES:
        raise ValueError(f"Refusing python_executable inside sensitive subtree: {py_norm!r}")
    if not (os.path.isfile(py_norm) and os.access(py_norm, os.X_OK)):
        raise ValueError(f"python_executable does not resolve to an executable regular file: {py_norm!r}")

    prefix_candidates: list[str] = []
    if py_path.parent.name in _BWRAP_VALID_BIN_PARENTS:
        prefix_candidates.append(str(py_path.parent.parent))
    elif not _is_covered_by_system_binds(py_norm):
        raise ValueError(
            f"Cannot infer safe Python installation prefix for {py_norm!r} (expected .../bin/<python>)"
        )
    if python_executable is None and sys.base_prefix:
        prefix_candidates.append(os.path.realpath(sys.base_prefix))

    extra_binds: list[str] = []
    for cand in prefix_candidates:
        if not cand.startswith("/"):
            continue
        real_cand = os.path.realpath(cand)
        if _is_covered_by_system_binds(real_cand):
            continue
        validated = _validate_bwrap_ro_bind_path(real_cand)
        if not _is_verified_python_prefix(validated):
            raise ValueError(
                f"Refusing unverified Python prefix {validated!r} "
                "(missing stdlib layout or contains project files)"
            )
        if validated not in extra_binds:
            extra_binds.append(validated)
    return py_norm, tuple(extra_binds)


def _append_bwrap_system_binds(cmd: list[str], probes: _BwrapHostProbes) -> None:
    is_symlink, is_dir, is_file, readlink = probes
    for entry in _BWRAP_SYSTEM_DIRS:
        host_path = Path(entry)
        if entry != "/usr" and is_symlink(host_path):
            try:
                target = readlink(host_path)
            except OSError:
                continue
            if _is_safe_usr_symlink_target(target):
                cmd.extend(["--symlink", target, entry])
        elif is_dir(host_path):
            cmd.extend(["--ro-bind", entry, entry])
    if is_file(Path("/etc/ld.so.cache")):
        cmd.extend(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])


def _collect_bwrap_lib_dirs(extra_binds: Sequence[str], is_dir: Callable[[Path], bool]) -> list[str]:
    lib_dirs: list[str] = []
    for bind in extra_binds:
        for sub in ("lib", "lib64"):
            cand = f"{bind}/{sub}"
            if cand not in lib_dirs and is_dir(Path(cand)):
                lib_dirs.append(cand)
    return lib_dirs


def build_bwrap_command(
    *,
    runtime: str,
    in_dir: Path,
    script_name: str,
    script_args: Sequence[str] = (),
    python_executable: str | None = None,
    extra_ro_binds: Sequence[str] = (),
    tmpfs_mb: int = 64,
    json_status_fd: int | None = None,
    _host_probes: _BwrapHostProbes | None = None,
) -> list[str]:
    """Build a hardened, allowlist-only Bubblewrap (``bwrap >= 0.8.0``) command argv.

    Enforces OS-level namespace and read-only mount containment (zero writable host filesystem
    inodes; bounded ``/tmp`` via ``--size <bytes> --tmpfs /tmp``; ``--as-pid-1`` eliminating any
    separate PID 1 reaper). Session keyring isolation and POSIX rlimits (``RLIMIT_AS``,
    ``RLIMIT_NPROC``, ``RLIMIT_CPU``, ``RLIMIT_FSIZE``) are enforced inside the trusted
    ``cupel.runner`` PID 1 driver before loading untrusted candidate code.
    """
    _validate_bwrap_binary_ref(runtime)
    if not is_strict_int(tmpfs_mb) or not (_MIN_TMPFS_MB <= tmpfs_mb <= _MAX_TMPFS_MB):
        raise ValueError(f"tmpfs_mb must be an int in [{_MIN_TMPFS_MB}, {_MAX_TMPFS_MB}]")
    if json_status_fd is not None and (not is_strict_int(json_status_fd) or json_status_fd < 3):
        raise ValueError(f"json_status_fd must be an int >= 3, got {json_status_fd!r}")
    if not isinstance(script_name, str) or not _SCRIPT_NAME_RE.match(script_name) or ".." in script_name:
        raise ValueError(f"Invalid bwrap script_name: {script_name!r}")

    py_exe = (
        _validate_bwrap_posix_path(python_executable, "python_executable")
        if python_executable is not None
        else "/usr/bin/python3"
    )
    py_parts = PurePosixPath(py_exe).parts
    if len(py_parts) >= 2 and py_parts[1] in _BWRAP_FORBIDDEN_SUBTREES:
        raise ValueError(f"Refusing python_executable inside sensitive subtree: {py_exe!r}")

    validated_extra: list[str] = []
    for bind in extra_ro_binds:
        raw_bind = _validate_bwrap_ro_bind_path(bind)
        canon_bind = os.path.realpath(raw_bind) if _is_posix() and _host_probes is None else raw_bind
        norm_bind = _validate_bwrap_ro_bind_path(canon_bind)
        if norm_bind not in validated_extra:
            validated_extra.append(norm_bind)

    in_src = _validate_bwrap_staging_dir(in_dir, "in_dir")
    probes: _BwrapHostProbes = _host_probes or (Path.is_symlink, Path.is_dir, Path.is_file, os.readlink)
    lib_dirs = _collect_bwrap_lib_dirs(validated_extra, probes[1])

    cmd: list[str] = [
        runtime,
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-uts",
        "--unshare-cgroup",
        "--disable-userns",
        "--as-pid-1",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
    ]
    if lib_dirs:
        cmd.extend(["--setenv", "LD_LIBRARY_PATH", ":".join(lib_dirs)])
    _append_bwrap_system_binds(cmd, probes)
    for bind_path in validated_extra:
        cmd.extend(["--ro-bind", bind_path, bind_path])
    cmd.extend(["--proc", "/proc"])
    for masked_proc in _BWRAP_MASKED_PROC_FILES:
        if probes[2](Path(masked_proc)):
            cmd.extend(["--ro-bind", "/dev/null", masked_proc])
    cmd.extend(
        [
            "--dev",
            "/dev",
            "--remount-ro",
            "/dev",
            "--ro-bind",
            in_src,
            "/cupel_in",
            "--size",
            str(tmpfs_mb * 1024 * 1024),
            "--tmpfs",
            "/tmp",
            "--remount-ro",
            "/",
            "--chdir",
            "/tmp",
        ]
    )
    if json_status_fd is not None:
        cmd.extend(["--json-status-fd", str(json_status_fd)])
    cmd.extend(
        [
            "--",
            py_exe,
            "-I",
            "-S",
            "-B",
            "-X",
            "utf8",
            f"/cupel_in/{script_name}",
            *[str(a) for a in script_args],
        ]
    )
    return cmd


def run_isolated_python_bwrap(
    script_name: str,
    *,
    in_dir: Path,
    timeout_seconds: float = 15.0,
    script_args: Sequence[str] = (),
    python_executable: str | None = None,
    tmpfs_mb: int = 64,
    ipc_arg_index: int | None = None,
    max_ipc_bytes: int = 1_048_576,
    preferred_runtime: str | None = None,
    max_capture_bytes: int = _DEFAULT_MAX_CAPTURE_BYTES,
) -> SandboxRunResult:
    """Execute a staged Python script inside a rootless Linux Bubblewrap sandbox (fail-closed)."""
    if not is_strict_int(tmpfs_mb) or not (_MIN_TMPFS_MB <= tmpfs_mb <= _MAX_TMPFS_MB):
        raise ValueError(f"tmpfs_mb must be an int in [{_MIN_TMPFS_MB}, {_MAX_TMPFS_MB}]")
    if not is_strict_int(max_ipc_bytes) or max_ipc_bytes < 16:
        raise ValueError(f"max_ipc_bytes must be an int >= 16, got {max_ipc_bytes!r}")
    if ipc_arg_index is not None and (
        not is_strict_int(ipc_arg_index) or not (0 <= ipc_arg_index < len(script_args))
    ):
        raise ValueError(f"ipc_arg_index out of range for script_args: {ipc_arg_index!r}")
    runtime_path = resolve_bwrap_runtime(preferred_runtime)
    py_exe, extra_binds = _resolve_bwrap_python_and_binds(python_executable)

    status_r: int | None = None
    status_w: int | None = None
    ipc_r: int | None = None
    ipc_w: int | None = None
    tracker: _BwrapStatusTracker | None = None
    try:
        if _is_posix():
            status_r, status_w = os.pipe()
            if ipc_arg_index is not None:
                ipc_r, ipc_w = os.pipe()
        resolved_args = [str(a) for a in script_args]
        if ipc_arg_index is not None and ipc_w is not None:
            resolved_args[ipc_arg_index] = f"fd:{ipc_w}"
        cmd = build_bwrap_command(
            runtime=runtime_path,
            in_dir=in_dir,
            script_name=script_name,
            script_args=resolved_args,
            python_executable=py_exe,
            extra_ro_binds=extra_binds,
            tmpfs_mb=tmpfs_mb,
            json_status_fd=status_w,
        )
        if status_r is not None:
            tracker = _BwrapStatusTracker(status_r)
            status_r = None  # owned by tracker now
        pass_fds = tuple(fd for fd in (status_w, ipc_w) if fd is not None)
        owned_ipc_r = ipc_r
        status_w = None  # ownership transferred to _run_popen_bounded
        ipc_w = None
        ipc_r = None
        try:
            res = _run_popen_bounded(
                cmd,
                cwd=None,
                env={},
                timeout_seconds=timeout_seconds,
                max_capture_bytes=max_capture_bytes,
                on_timeout=tracker.kill_child if tracker is not None else None,
                pass_fds=pass_fds,
                close_parent_fds=pass_fds,
                ipc_read_fd=owned_ipc_r,
                max_ipc_bytes=max_ipc_bytes,
                status_tracker=tracker,
            )
        except OSError as exc:
            raise SandboxUnavailableError(f"Failed to launch bwrap runtime {runtime_path!r}: {exc}") from exc
        if tracker is not None and not res.timed_out and res.returncode != 0 and not tracker.has_exit_code:
            detail = res.stderr.strip() or f"exit code {res.returncode}"
            raise SandboxUnavailableError(f"Bubblewrap sandbox setup failed: {detail}")
        return res
    finally:
        if tracker is not None:
            tracker.close()
        _close_fds_quietly([fd for fd in (status_w, status_r, ipc_w, ipc_r) if fd is not None])
