"""Isolated subprocess runner for Layer 2 (L2) dynamic auditing.

Runs untrusted code and evaluators-under-test inside a separate process with:
- A minimal allowlisted environment (strips all user API keys and tokens);
- An isolated temporary working directory (cleaned up automatically);
- Strict timeout enforcement (kills hanging processes).

Zero external dependencies. Works natively on Windows, macOS, and Linux.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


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


def run_isolated_python(
    script_path: Path,
    *,
    cwd: Path,
    timeout_seconds: float = 15.0,
    extra_env: dict[str, str] | None = None,
    python_executable: str | None = None,
) -> SandboxRunResult:
    """Execute a Python script in a clean isolated subprocess."""
    py_exe = python_executable or sys.executable
    env = build_clean_env(cwd, extra_env=extra_env)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py_exe, str(script_path)],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        return SandboxRunResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            duration_seconds=time.perf_counter() - t0,
        )
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return SandboxRunResult(
            returncode=-1,
            stdout=out,
            stderr=err,
            timed_out=True,
            duration_seconds=time.perf_counter() - t0,
        )
