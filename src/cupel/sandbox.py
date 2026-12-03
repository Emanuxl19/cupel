"""Execution isolation backends for CUPEL Layer 2 (L2).

Provides two explicitly distinct isolation levels using 100% Python 3.11+ stdlib:

1. ``run_isolated_python`` (``subprocess`` mode — **NOT a security sandbox for hostile code**):
   Runs a child Python process with an allowlisted minimal environment (strips user API keys),
   an isolated temporary working directory, strict timeout + process-tree termination, and
   bounded O(1)-RAM stdout/stderr draining. Does NOT isolate host filesystem, network, or
   kernel syscalls.

2. ``run_isolated_python_container`` (``container`` mode — **OS-level OCI sandbox**):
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
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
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


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when a requested OS-level sandbox backend is unavailable."""


@dataclass(slots=True)
class SandboxRunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float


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


def _run_popen_bounded(
    cmd: Sequence[str],
    *,
    cwd: Path | None,
    env: dict[str, str] | None,
    timeout_seconds: float,
    max_capture_bytes: int,
    on_timeout: Callable[[], None] | None = None,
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
    if os.name == "nt":
        popen_kwargs["creationflags"] = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True

    t0 = time.perf_counter()
    proc: subprocess.Popen[bytes] = subprocess.Popen(list(cmd), **popen_kwargs)

    out_sink: list[bytes] = []
    err_sink: list[bytes] = []
    t_out = threading.Thread(target=_drain_stream_bounded, args=(proc.stdout, cap, out_sink), daemon=True)
    t_err = threading.Thread(target=_drain_stream_bounded, args=(proc.stderr, cap, err_sink), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        if on_timeout is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                on_timeout()
        _terminate_process_tree(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        returncode = -1
    except BaseException:
        if on_timeout is not None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                on_timeout()
        _terminate_process_tree(proc)
        raise

    join_timeout = 0.5 if timed_out else 2.0
    t_out.join(timeout=join_timeout)
    t_err.join(timeout=join_timeout)

    stdout_text = (out_sink[0] if out_sink else b"").decode("utf-8", errors="replace")
    stderr_text = (err_sink[0] if err_sink else b"").decode("utf-8", errors="replace")
    return SandboxRunResult(
        returncode=returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        duration_seconds=time.perf_counter() - t0,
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
    if not is_strict_int(memory_mb) or not (_MIN_CONTAINER_MEM_MB <= memory_mb <= _MAX_CONTAINER_MEM_MB):
        raise ValueError(f"memory_mb must be an int in [{_MIN_CONTAINER_MEM_MB}, {_MAX_CONTAINER_MEM_MB}]")
    if not is_strict_int(pids_limit) or not (_MIN_PIDS_LIMIT <= pids_limit <= _MAX_PIDS_LIMIT):
        raise ValueError(f"pids_limit must be an int in [{_MIN_PIDS_LIMIT}, {_MAX_PIDS_LIMIT}]")
    if not is_strict_finite_number(cpus) or not (_MIN_CPUS <= float(cpus) <= _MAX_CPUS):
        raise ValueError(f"cpus must be a finite number in [{_MIN_CPUS}, {_MAX_CPUS}]")
    if not is_strict_int(tmpfs_mb) or not (_MIN_TMPFS_MB <= tmpfs_mb <= _MAX_TMPFS_MB):
        raise ValueError(f"tmpfs_mb must be an int in [{_MIN_TMPFS_MB}, {_MAX_TMPFS_MB}]")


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
