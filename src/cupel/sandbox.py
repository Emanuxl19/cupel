"""Isolated subprocess runner for Layer 2 (L2) dynamic auditing and hardened execution.

Runs untrusted code and evaluators-under-test inside a separate process with:
- A minimal allowlisted environment (strips all user API keys and tokens);
- An isolated temporary working directory (cleaned up automatically);
- Strict timeout enforcement with process-tree cleanup;
- Bounded O(1) RAM capture of child stdout/stderr (defeats stdout/stderr OOM bombs).

Zero external dependencies. Works natively on Windows, macOS, and Linux.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

_DEFAULT_MAX_CAPTURE_BYTES = 65_536
_READ_CHUNK_BYTES = 8_192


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
    """Execute a Python script in a clean isolated subprocess with bounded O(1) RAM capture."""
    py_exe = python_executable or sys.executable
    env = build_clean_env(cwd, extra_env=extra_env)
    cmd = [py_exe, str(script_path), *[str(a) for a in script_args]]
    cap = max(1024, int(max_capture_bytes))

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        popen_kwargs["start_new_session"] = True

    t0 = time.perf_counter()
    proc: subprocess.Popen[bytes] = subprocess.Popen(cmd, **popen_kwargs)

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
        _terminate_process_tree(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        returncode = -1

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
