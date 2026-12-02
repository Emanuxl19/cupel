"""Hardened, zero-dependency, JSON-only isolated candidate runner for CUPEL.

Eliminates C01 (in-process execution & host env leakage), C02 (pickle IPC RCE),
C07 (NaN/±inf/bool/overflow score smuggling), output-size & stdout OOM bombs,
symlink/TOCTOU IPC tampering, deeply nested JSON RecursionError, and infinite hangs.
Works natively on Windows, macOS, and Linux using only Python 3.11+ stdlib.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cupel.sandbox import run_isolated_python

_MAX_STD_TAIL_CHARS = 4096
_EXIT_OUTPUT_TOO_LARGE = 75
_EXIT_NON_JSON_OR_NAN = 76
_EXIT_MISSING_ENTRYPOINT = 77

# Static child driver script: receives all paths via sys.argv (never string-interpolated).
_CHILD_DRIVER_SOURCE = """from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path

def main() -> int:
    cand_path = Path(sys.argv[1])
    entrypoint = sys.argv[2]
    args_path = sys.argv[3]
    out_path = Path(sys.argv[4])
    max_bytes = int(sys.argv[5])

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

    out_path.write_bytes(encoded)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


@dataclass(frozen=True)
class IsolatedRunReport:
    """Structured outcome of running an untrusted candidate inside the hardened runner."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reject_json_constant(token: str) -> Any:
    """``parse_constant`` hook rejecting NaN/Infinity/-Infinity during JSON decoding."""
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _is_valid_finite_score(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        as_float = float(val)
    except OverflowError:
        return False
    return math.isfinite(as_float)


def _contains_non_finite(value: Any, depth: int = 0) -> bool:
    if depth > 64:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_contains_non_finite(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return any(_contains_non_finite(v, depth + 1) for v in value.values())
    return False


def _validate_output_schema(
    output: Any,
    *,
    require_dict: bool,
    required_score_keys: Sequence[str],
) -> str | None:
    if _contains_non_finite(output):
        return "non_finite_value"
    if require_dict or required_score_keys:
        if not isinstance(output, dict):
            return "invalid_schema"
        for key in required_score_keys:
            if key not in output:
                return "missing_score_key"
            if not _is_valid_finite_score(output[key]):
                return "invalid_score_value"
    return None


def _read_ipc_file_bounded(out_path: Path, max_output_bytes: int) -> tuple[bytes | None, str | None]:
    """TOCTOU-hardened bounded read of the IPC result file."""
    if out_path.is_symlink():
        return None, "symlink_output"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(out_path), flags)
    except FileNotFoundError:
        return None, "missing_output"
    except OSError:
        if out_path.is_symlink():
            return None, "symlink_output"
        return None, "missing_output"

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "symlink_output"
        if st.st_size > max_output_bytes:
            return None, "output_too_large"
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_output_bytes + 1)
    except OSError:
        return None, "invalid_json"
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    if len(raw) > max_output_bytes:
        return None, "output_too_large"
    return raw, None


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
) -> IsolatedRunReport:
    """Execute an untrusted candidate function in an isolated JSON-only subprocess."""
    cand = Path(candidate_path).resolve()
    if not cand.is_file():
        raise FileNotFoundError(f"Candidate file not found: {cand}")
    if not entrypoint or not entrypoint.isidentifier():
        raise ValueError(f"Invalid Python identifier for entrypoint: {entrypoint!r}")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}")
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes < 16:
        raise ValueError(f"max_output_bytes must be an int >= 16, got {max_output_bytes!r}")
    if isinstance(required_score_keys, (str, bytes)):
        raise ValueError("required_score_keys must be a sequence of key names, not a bare string")
    if not require_dict and required_score_keys:
        raise ValueError("required_score_keys cannot be set when require_dict=False")

    serialized_args: bytes | None = None
    if args_payload is not None:
        serialized_args = json.dumps(args_payload, allow_nan=False).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="cupel_run_", ignore_cleanup_errors=True) as tmp_str:
        work_dir = Path(tmp_str)
        driver_path = work_dir / "_cupel_driver.py"
        staged_cand = work_dir / "_cupel_candidate_src.py"
        out_path = work_dir / "_cupel_ipc_result.json"
        args_path_str = ""

        driver_path.write_text(_CHILD_DRIVER_SOURCE, encoding="utf-8")
        shutil.copy2(cand, staged_cand)

        if serialized_args is not None:
            args_file = work_dir / "_cupel_args.json"
            args_file.write_bytes(serialized_args)
            args_path_str = str(args_file)

        run_res = run_isolated_python(
            driver_path,
            cwd=work_dir,
            timeout_seconds=float(timeout_seconds),
            python_executable=python_executable,
            script_args=(
                str(staged_cand),
                entrypoint,
                args_path_str,
                str(out_path),
                str(max_output_bytes),
            ),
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
            )

        if run_res.timed_out:
            return _fail("timeout")
        if run_res.returncode == _EXIT_OUTPUT_TOO_LARGE:
            return _fail("output_too_large")
        if run_res.returncode == _EXIT_NON_JSON_OR_NAN:
            return _fail("non_json_or_non_finite")
        if run_res.returncode == _EXIT_MISSING_ENTRYPOINT:
            return _fail("missing_entrypoint")
        if run_res.returncode != 0:
            return _fail("nonzero_exit")

        raw_bytes, ipc_err = _read_ipc_file_bounded(out_path, max_output_bytes)
        if ipc_err is not None or raw_bytes is None:
            return _fail(ipc_err or "missing_output")

        try:
            raw_text = raw_bytes.decode("utf-8")
            parsed = json.loads(raw_text, parse_constant=reject_json_constant)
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
        )
