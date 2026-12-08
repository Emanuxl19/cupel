"""JSON-only isolated candidate runner supporting subprocess, bwrap, and OCI container backends.

Eliminates C01 (in-process execution & host env leakage), C02 (pickle IPC RCE),
C07 (NaN/±inf/bool/overflow score smuggling), output-size & stdout OOM bombs,
symlink/TOCTOU/FIFO IPC tampering, deeply nested JSON RecursionError, and infinite
hangs. Supports ``sandbox_mode="subprocess"`` (process isolation only — NOT a security
sandbox for hostile host-attack code), ``sandbox_mode="bwrap"`` (Linux-only rootless
Bubblewrap namespaces with allowlisted mounts, fresh ``/proc``, no network, read-only
rootfs, and lowered ``RLIMIT_AS``/``RLIMIT_NPROC``/``RLIMIT_FSIZE``/``RLIMIT_CPU``),
and ``sandbox_mode="container"`` (OS-level OCI Docker/Podman containment with
``--network=none``, ``--read-only``, ``--cap-drop=ALL``, ``--memory``, and ``--pids-limit``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cupel._primitives import is_strict_finite_number, is_strict_int
from cupel._safe_io import SafeReadError, read_regular_file_bounded
from cupel.sandbox import (
    SandboxRunResult,
    SandboxUnavailableError,
    run_isolated_python,
    run_isolated_python_bwrap,
    run_isolated_python_container,
    validate_container_options,
)

_MAX_STD_TAIL_CHARS = 4096
_MAX_CANDIDATE_BYTES = 4 * 1024 * 1024
_MIN_RLIMIT_FSIZE_BYTES = 2 * 1024 * 1024
_MAX_RLIMIT_INT = (1 << 62) - 1
_RUNNER_ALLOWED_MODES = frozenset({"subprocess", "bwrap", "container"})
_EXIT_REASON_MAP: dict[int, str] = {
    75: "output_too_large",
    76: "non_json_or_non_finite",
    77: "missing_entrypoint",
    78: "sandbox_unavailable: session keyring isolation failed",
}

# Static child driver script: receives all paths and optional rlimits via sys.argv (never string-interpolated).
_CHILD_DRIVER_SOURCE = """from __future__ import annotations
import importlib.util
import json
import os
import sys
from pathlib import Path

_KEYCTL_SYSCALL_NR = {
    "x86_64": 250,
    "aarch64": 219,
    "arm64": 219,
    "riscv64": 219,
    "i386": 288,
    "i686": 288,
    "ppc64le": 271,
    "ppc64": 271,
    "s390x": 280,
}

def _isolate_session_keyring() -> None:
    import ctypes

    arch = os.uname().machine
    nr = _KEYCTL_SYSCALL_NR.get(arch)
    if nr is None:
        sys.stderr.write(f"Keyring isolation unsupported on architecture {arch!r}\\n")
        raise SystemExit(78)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(
        ctypes.c_long(nr),
        ctypes.c_long(1),  # KEYCTL_JOIN_SESSION_KEYRING
        ctypes.c_void_p(0),
        ctypes.c_long(0),
        ctypes.c_long(0),
        ctypes.c_long(0),
    )
    if rc < 0:
        err = ctypes.get_errno()
        sys.stderr.write(f"Session keyring isolation failed (errno={err})\\n")
        raise SystemExit(78)

def _apply_rlimits(mem_mb: int, pids: int, cpu_sec: int, fsize_bytes: int) -> None:
    import resource
    import signal

    def _kill_self(_signum: int, _frame: object) -> None:
        os._exit(137)

    for sig_name in ("SIGXCPU", "SIGXFSZ"):
        sig_num = getattr(signal, sig_name, None)
        if sig_num is not None:
            signal.signal(sig_num, _kill_self)

    limits = (
        (resource.RLIMIT_AS, mem_mb * 1024 * 1024),
        (resource.RLIMIT_NPROC, pids),
        (resource.RLIMIT_CPU, cpu_sec),
        (resource.RLIMIT_FSIZE, fsize_bytes),
    )
    for res_id, req in limits:
        cur_soft, cur_hard = resource.getrlimit(res_id)
        hard_val = req if cur_hard == resource.RLIM_INFINITY else min(req, cur_hard)
        soft_val = hard_val if cur_soft == resource.RLIM_INFINITY else min(cur_soft, hard_val)
        resource.setrlimit(res_id, (soft_val, hard_val))

def main() -> int:
    cand_path = Path(sys.argv[1])
    entrypoint = sys.argv[2]
    args_path = sys.argv[3]
    out_arg = sys.argv[4]
    max_bytes = int(sys.argv[5])
    if len(sys.argv) >= 10 and sys.argv[6]:
        _isolate_session_keyring()
        _apply_rlimits(int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]))

    spec = importlib.util.spec_from_file_location("_cupel_candidate", str(cand_path))
    if spec is None or spec.loader is None:
        sys.stderr.write("Failed to load candidate module spec\\n")
        return 2
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    fn = getattr(mod, entrypoint, None)
    if not callable(fn):
        sys.stderr.write(f"Entrypoint {entrypoint!r} not found or not callable\\n")
        return 77

    if args_path:
        payload = json.loads(Path(args_path).read_text(encoding="utf-8"))
        result = fn(payload)
    else:
        result = fn()

    try:
        encoded = json.dumps(result, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        sys.stderr.write(f"Non-JSON or non-finite output rejected: {exc}\\n")
        return 76

    if len(encoded) > max_bytes:
        sys.stderr.write(f"Output size {len(encoded)} exceeds limit {max_bytes}\\n")
        return 75

    if out_arg.startswith("fd:"):
        with os.fdopen(int(out_arg[3:]), "wb") as fh:
            fh.write(encoded)
    else:
        Path(out_arg).write_bytes(encoded)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


@dataclass(frozen=True)
class IsolatedRunReport:
    """Structured outcome of running an untrusted candidate inside the CUPEL runner."""

    ok: bool
    candidate_path: str
    entrypoint: str
    output: Any
    rejection_reason: str | None
    returncode: int
    timed_out: bool
    duration_seconds: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    sandbox_mode: str = "subprocess"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reject_json_constant(token: str) -> Any:
    """``parse_constant`` hook rejecting NaN/Infinity/-Infinity during JSON decoding."""
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _check_output_safety(value: Any, max_depth: int = 64) -> str | None:
    """Iteratively reject excessive nesting (> ``max_depth``) and non-finite floats."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return "invalid_json"
        if isinstance(cur, bool):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                return "non_finite_value"
        elif isinstance(cur, list):
            stack.extend((item, depth + 1) for item in cur)
        elif isinstance(cur, dict):
            stack.extend((item, depth + 1) for item in cur.values())
    return None


def _validate_output_schema(
    output: Any,
    *,
    require_dict: bool,
    required_score_keys: Sequence[str],
) -> str | None:
    safety_err = _check_output_safety(output)
    if safety_err is not None:
        return safety_err
    if not (require_dict or required_score_keys):
        return None
    if not isinstance(output, dict):
        return "invalid_schema"
    for key in required_score_keys:
        if key not in output:
            return "missing_score_key"
        if not is_strict_finite_number(output[key]):
            return "invalid_score_value"
    return None


def _read_ipc_file_bounded(out_path: Path, max_output_bytes: int) -> tuple[bytes | None, str | None]:
    """TOCTOU-hardened bounded read of the IPC result file (O_NOFOLLOW + O_NONBLOCK)."""
    try:
        raw = read_regular_file_bounded(out_path, max_output_bytes)
        return raw, None
    except SafeReadError as exc:
        mapping = {
            "symlink": "symlink_output",
            "not_regular": "symlink_output",
            "too_large": "output_too_large",
            "nul_path": "missing_output",
            "io_error": "missing_output",
        }
        return None, mapping.get(exc.code, "missing_output")


def _validate_runner_inputs(
    candidate_path: str | Path,
    entrypoint: str,
    timeout_seconds: float,
    max_output_bytes: int,
    require_dict: bool,
    required_score_keys: Sequence[str],
    sandbox_mode: str,
    *,
    container_image: str,
    memory_mb: int,
    pids_limit: int,
    cpus: float,
    container_runtime: str | None = None,
    bwrap_runtime: str | None = None,
) -> tuple[Path, bytes]:
    raw_cand = Path(candidate_path)
    if not raw_cand.is_symlink() and not raw_cand.exists():
        raise FileNotFoundError(f"Candidate file not found: {raw_cand}")
    try:
        cand_bytes = read_regular_file_bounded(raw_cand, _MAX_CANDIDATE_BYTES)
    except SafeReadError as exc:
        if exc.code in {"symlink", "not_regular", "too_large", "nul_path"}:
            raise ValueError(f"Unsafe candidate file ({exc.code}): {exc}") from exc
        raise FileNotFoundError(f"Candidate file unreadable: {raw_cand}") from exc
    cand = raw_cand.resolve()
    if not entrypoint or not entrypoint.isidentifier():
        raise ValueError(f"Invalid Python identifier for entrypoint: {entrypoint!r}")
    if not is_strict_finite_number(timeout_seconds) or float(timeout_seconds) <= 0.0:
        raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}")
    if not is_strict_int(max_output_bytes) or max_output_bytes < 16:
        raise ValueError(f"max_output_bytes must be an int >= 16, got {max_output_bytes!r}")
    if isinstance(required_score_keys, (str, bytes)):
        raise ValueError("required_score_keys must be a sequence of key names, not a bare string")
    if not require_dict and required_score_keys:
        raise ValueError("required_score_keys cannot be set when require_dict=False")
    if sandbox_mode not in _RUNNER_ALLOWED_MODES:
        raise ValueError(
            f"Unsupported sandbox_mode {sandbox_mode!r}; allowed: {sorted(_RUNNER_ALLOWED_MODES)}"
        )
    if container_runtime is not None and sandbox_mode != "container":
        raise ValueError("container_runtime is only valid when sandbox_mode='container'")
    if bwrap_runtime is not None and sandbox_mode != "bwrap":
        raise ValueError("bwrap_runtime is only valid when sandbox_mode='bwrap'")
    validate_container_options(
        image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        cpus=cpus,
    )
    return cand, cand_bytes


def _prepare_container_dirs(in_dir: Path, out_dir: Path) -> None:
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        os.chmod(in_dir, 0o755)
        os.chmod(out_dir, 0o777)
        for item in in_dir.iterdir():
            os.chmod(item, 0o644)


def _stage_input_dir(work_dir: Path, cand_bytes: bytes, serialized_args: bytes | None) -> tuple[Path, str]:
    in_dir = work_dir / "in"
    in_dir.mkdir(mode=0o700)
    (in_dir / "_cupel_driver.py").write_text(_CHILD_DRIVER_SOURCE, encoding="utf-8")
    (in_dir / "_cupel_candidate_src.py").write_bytes(cand_bytes)
    args_mounted = ""
    if serialized_args is not None:
        (in_dir / "_cupel_args.json").write_bytes(serialized_args)
        args_mounted = "/cupel_in/_cupel_args.json"
    return in_dir, args_mounted


def _execute_staged_candidate(
    work_dir: Path,
    cand_bytes: bytes,
    *,
    entrypoint: str,
    serialized_args: bytes | None,
    timeout_seconds: float,
    max_output_bytes: int,
    python_executable: str | None,
    sandbox_mode: str,
    container_image: str,
    memory_mb: int,
    pids_limit: int,
    cpus: float,
    container_runtime: str | None,
    bwrap_runtime: str | None = None,
) -> tuple[SandboxRunResult, Path | None]:
    if sandbox_mode == "container":
        in_dir, args_container = _stage_input_dir(work_dir, cand_bytes, serialized_args)
        out_dir = work_dir / "out"
        out_dir.mkdir(mode=0o700)
        _prepare_container_dirs(in_dir, out_dir)
        run_res = run_isolated_python_container(
            "_cupel_driver.py",
            in_dir=in_dir,
            out_dir=out_dir,
            timeout_seconds=timeout_seconds,
            script_args=(
                "/cupel_in/_cupel_candidate_src.py",
                entrypoint,
                args_container,
                "/cupel_out/_cupel_ipc_result.json",
                str(max_output_bytes),
            ),
            image=container_image,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            cpus=cpus,
            preferred_runtime=container_runtime,
        )
        return run_res, out_dir / "_cupel_ipc_result.json"

    if sandbox_mode == "bwrap":
        in_dir, args_bwrap = _stage_input_dir(work_dir, cand_bytes, serialized_args)
        rlimit_cpu_sec = min(_MAX_RLIMIT_INT, max(1, math.ceil(timeout_seconds) + 2))
        rlimit_fsize_bytes = min(_MAX_RLIMIT_INT, max(max_output_bytes * 2, _MIN_RLIMIT_FSIZE_BYTES))
        run_res = run_isolated_python_bwrap(
            "_cupel_driver.py",
            in_dir=in_dir,
            timeout_seconds=timeout_seconds,
            script_args=(
                "/cupel_in/_cupel_candidate_src.py",
                entrypoint,
                args_bwrap,
                "",
                str(max_output_bytes),
                str(memory_mb),
                str(pids_limit),
                str(rlimit_cpu_sec),
                str(rlimit_fsize_bytes),
            ),
            python_executable=python_executable,
            ipc_arg_index=3,
            max_ipc_bytes=max_output_bytes,
            preferred_runtime=bwrap_runtime,
        )
        return run_res, None

    driver_path = work_dir / "_cupel_driver.py"
    staged_cand = work_dir / "_cupel_candidate_src.py"
    out_path = work_dir / "_cupel_ipc_result.json"
    args_path_str = ""
    driver_path.write_text(_CHILD_DRIVER_SOURCE, encoding="utf-8")
    staged_cand.write_bytes(cand_bytes)
    if serialized_args is not None:
        args_file = work_dir / "_cupel_args.json"
        args_file.write_bytes(serialized_args)
        args_path_str = str(args_file)
    run_res = run_isolated_python(
        driver_path,
        cwd=work_dir,
        timeout_seconds=timeout_seconds,
        python_executable=python_executable,
        script_args=(str(staged_cand), entrypoint, args_path_str, str(out_path), str(max_output_bytes)),
    )
    return run_res, out_path


def _extract_ipc_payload(
    run_res: SandboxRunResult,
    out_path: Path | None,
    max_output_bytes: int,
) -> tuple[bytes | None, str | None]:
    if out_path is None:
        if run_res.ipc_overflow:
            return None, "output_too_large"
        if not run_res.ipc_output:
            return None, "missing_output"
        return run_res.ipc_output, None
    return _read_ipc_file_bounded(out_path, max_output_bytes)


def run_candidate_isolated(
    candidate_path: str | Path,
    *,
    entrypoint: str = "evaluate",
    args_payload: Any = None,
    timeout_seconds: float = 10.0,
    max_output_bytes: int = 1_048_576,
    require_dict: bool = True,
    required_score_keys: Sequence[str] = (),
    python_executable: str | None = None,
    sandbox_mode: str = "subprocess",
    container_image: str = "python:3.13-slim",
    memory_mb: int = 256,
    pids_limit: int = 64,
    cpus: float = 1.0,
    container_runtime: str | None = None,
    bwrap_runtime: str | None = None,
) -> IsolatedRunReport:
    """Execute an untrusted candidate function via subprocess, bwrap, or OCI container backend."""
    cand, cand_bytes = _validate_runner_inputs(
        candidate_path,
        entrypoint,
        timeout_seconds,
        max_output_bytes,
        require_dict,
        required_score_keys,
        sandbox_mode,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        cpus=cpus,
        container_runtime=container_runtime,
        bwrap_runtime=bwrap_runtime,
    )
    serialized_args = (
        json.dumps(args_payload, allow_nan=False).encode("utf-8") if args_payload is not None else None
    )

    with tempfile.TemporaryDirectory(prefix="cupel_run_", ignore_cleanup_errors=True) as tmp_str:
        try:
            run_res, out_path = _execute_staged_candidate(
                Path(tmp_str),
                cand_bytes,
                entrypoint=entrypoint,
                serialized_args=serialized_args,
                timeout_seconds=float(timeout_seconds),
                max_output_bytes=max_output_bytes,
                python_executable=python_executable,
                sandbox_mode=sandbox_mode,
                container_image=container_image,
                memory_mb=memory_mb,
                pids_limit=pids_limit,
                cpus=cpus,
                container_runtime=container_runtime,
                bwrap_runtime=bwrap_runtime,
            )
        except SandboxUnavailableError as exc:
            return IsolatedRunReport(
                ok=False,
                candidate_path=str(cand),
                entrypoint=entrypoint,
                output=None,
                rejection_reason=f"sandbox_unavailable: {exc}",
                returncode=-1,
                timed_out=False,
                duration_seconds=0.0,
                sandbox_mode=sandbox_mode,
            )

        stdout_tail = run_res.stdout[-_MAX_STD_TAIL_CHARS:]
        stderr_tail = run_res.stderr[-_MAX_STD_TAIL_CHARS:]

        def _fail(reason: str) -> IsolatedRunReport:
            return IsolatedRunReport(
                ok=False,
                candidate_path=str(cand),
                entrypoint=entrypoint,
                output=None,
                rejection_reason=reason,
                returncode=run_res.returncode,
                timed_out=run_res.timed_out,
                duration_seconds=run_res.duration_seconds,
                stdout_tail=stdout_tail,
                stderr_tail=stderr_tail,
                sandbox_mode=sandbox_mode,
            )

        if run_res.timed_out:
            return _fail("timeout")
        if run_res.returncode != 0:
            return _fail(_EXIT_REASON_MAP.get(run_res.returncode, "nonzero_exit"))

        raw_bytes, ipc_err = _extract_ipc_payload(run_res, out_path, max_output_bytes)
        if ipc_err is not None or raw_bytes is None:
            return _fail(ipc_err or "missing_output")

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return _fail("invalid_json")

        schema_err = _validate_output_schema(
            parsed,
            require_dict=require_dict,
            required_score_keys=required_score_keys,
        )
        if schema_err is not None:
            return _fail(schema_err)

        return IsolatedRunReport(
            ok=True,
            candidate_path=str(cand),
            entrypoint=entrypoint,
            output=parsed,
            rejection_reason=None,
            returncode=run_res.returncode,
            timed_out=False,
            duration_seconds=run_res.duration_seconds,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            sandbox_mode=sandbox_mode,
        )
