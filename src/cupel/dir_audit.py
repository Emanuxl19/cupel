"""Safe single-file and recursive directory L1 audit wrapper (SPEC-023).

Preserves ``cupel.static_audit`` (L1 v0.4) untouched while adding TOCTOU-hardened
bounded reads, POSIX ``dir_fd``-anchored tree & output-directory containment,
Windows NTFS junction refusal & selection-identity verification, deterministic
segment-based glob exclusions, explicit traversal/input budgets, atomic
``--out-json`` publication, invalid-escape warning suppression (Python 3.11–3.13),
and fail-closed CI gating.
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import os
import secrets
import stat
import sys
import time
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cupel._primitives import has_control_chars, is_windows_reserved_name
from cupel._safe_io import SafeReadError, read_regular_file_bounded
from cupel.models import AuditReport, Severity
from cupel.static_audit import L1_VERSION, audit_source

DEFAULT_AUDIT_MAX_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MiB
DEFAULT_AUDIT_MAX_FILES: int = 10_000
DEFAULT_AUDIT_MAX_DEPTH: int = 64
DEFAULT_AUDIT_MAX_ENTRIES: int = 100_000
DEFAULT_AUDIT_MAX_TOTAL_BYTES: int = 256 * 1024 * 1024  # 256 MiB

_MAX_AUDIT_FILE_BYTES_CAP: int = 100 * 1024 * 1024  # 100 MiB
_MAX_AUDIT_FILES_CAP: int = 100_000
_MAX_AUDIT_DEPTH_CAP: int = 128
_MAX_AUDIT_ENTRIES_CAP: int = 1_000_000
_MAX_AUDIT_TOTAL_BYTES_CAP: int = 2 * 1024 * 1024 * 1024  # 2 GiB
_MAX_AUDIT_SKIPPED_DETAILS: int = 256

_REPARSE_TAG_SYMLINK: int = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_REPARSE_TAG_MOUNT_POINT: int = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_REPARSE_LINK_TAGS: frozenset[int] = frozenset({_REPARSE_TAG_SYMLINK, _REPARSE_TAG_MOUNT_POINT})

_POSIX_DIR_FD_SUPPORTED: bool = (
    sys.platform != "win32"
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.scandir in os.supports_fd
    and all(fn in os.supports_dir_fd for fn in (os.open, os.stat, os.mkdir, os.rename, os.unlink))
)

DEFAULT_AUDIT_EXCLUDES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "build",
        "dist",
        ".eggs",
        ".cupel_cache",
    }
)


def _supports_dir_fd() -> bool:
    return _POSIX_DIR_FD_SUPPORTED


@dataclass(frozen=True, slots=True)
class SkippedEntry:
    path: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


@dataclass(slots=True)
class DirectoryAuditResult:
    root: str
    l1_version: str
    min_severity: str
    files_scanned: int = 0
    files_parsed_ok: int = 0
    files_with_findings: int = 0
    parse_errors: int = 0
    skipped_symlinks: int = 0
    skipped_too_large: int = 0
    skipped_errors: int = 0
    truncated: bool = False
    truncated_reason: str | None = None
    elapsed_ms: float = 0.0
    counts_by_severity: dict[str, int] = field(default_factory=dict)
    files_by_rule: dict[str, int] = field(default_factory=dict)
    files_by_taxonomy: dict[str, int] = field(default_factory=dict)
    reports: list[AuditReport] = field(default_factory=list)
    skipped_files: list[SkippedEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "l1_version": self.l1_version,
            "min_severity": self.min_severity,
            "files_scanned": self.files_scanned,
            "files_parsed_ok": self.files_parsed_ok,
            "files_with_findings": self.files_with_findings,
            "parse_errors": self.parse_errors,
            "skipped_symlinks": self.skipped_symlinks,
            "skipped_too_large": self.skipped_too_large,
            "skipped_errors": self.skipped_errors,
            "truncated": self.truncated,
            "truncated_reason": self.truncated_reason,
            "elapsed_ms": self.elapsed_ms,
            "counts_by_severity": dict(self.counts_by_severity),
            "files_by_rule": dict(self.files_by_rule),
            "files_by_taxonomy": dict(self.files_by_taxonomy),
            "reports": [r.to_dict() for r in self.reports],
            "skipped_files": [s.to_dict() for s in self.skipped_files],
        }


def is_link_or_junction_stat(st: os.stat_result) -> bool:
    """Return True if ``lstat`` metadata represents a POSIX/Windows symlink or NTFS junction."""
    if stat.S_ISLNK(st.st_mode):
        return True
    return getattr(st, "st_reparse_tag", 0) in _REPARSE_LINK_TAGS


def normalize_target_path_str(path: str | Path) -> str:
    """Validate no NUL/empty path and strip trailing path separators while preserving root anchors."""
    raw = str(os.fspath(path))
    if "\x00" in raw:
        raise ValueError("Path contains embedded NUL byte.")
    if not raw.strip():
        raise ValueError("Path must not be empty.")
    return str(Path(raw))


def classify_audit_extension(name: str) -> str | None:
    """Single extension classifier shared by directory discovery and parser dispatch."""
    suffix = Path(name).suffix.lower()
    if suffix == ".ipynb":
        return "ipynb"
    if suffix == ".py":
        return "py"
    return None


def _validate_int_range(name: str, value: int, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or value > high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return value


def validate_audit_severity_pair(min_severity: Severity, fail_on: Severity | None) -> None:
    """Validate ``Severity`` types and reject ``--fail-on`` weaker than ``--min-severity``."""
    if not isinstance(min_severity, Severity):
        raise ValueError(f"min_severity must be a Severity enum, got {min_severity!r}")
    if fail_on is not None and not isinstance(fail_on, Severity):
        raise ValueError(f"fail_on must be a Severity enum or None, got {fail_on!r}")
    if fail_on is not None and fail_on.rank < min_severity.rank:
        raise ValueError(
            f"--fail-on ({fail_on.value}) cannot be lower than --min-severity ({min_severity.value})."
        )


def _normalize_excludes(excludes: Sequence[str]) -> tuple[str, ...]:
    if isinstance(excludes, (str, bytes, bytearray)) or not isinstance(excludes, Sequence):
        raise ValueError("excludes must be a Sequence of pattern strings (e.g. tuple or list).")
    out: list[str] = []
    for raw in excludes:
        if not isinstance(raw, str) or has_control_chars(raw) or not raw.strip():
            raise ValueError(f"Invalid --exclude pattern: {raw!r}")
        norm = raw.replace("\\", "/")
        while "//" in norm:
            norm = norm.replace("//", "/")
        while norm.startswith(("./", "/")):
            norm = norm[2:] if norm.startswith("./") else norm[1:]
        norm = norm.rstrip("/")
        if not norm or norm == "**":
            raise ValueError(f"Invalid --exclude pattern: {raw!r}")
        parts = norm.split("/")
        if any(seg in ("", ".", "..") for seg in parts):
            raise ValueError(f"Invalid --exclude pattern: {raw!r}")
        out.append(norm)
    return tuple(out)


def validate_audit_options(
    *,
    min_severity: Severity,
    fail_on: Severity | None,
    excludes: Sequence[str],
    max_files: int,
    max_file_bytes: int,
    max_depth: int,
    max_entries: int = DEFAULT_AUDIT_MAX_ENTRIES,
    max_total_bytes: int = DEFAULT_AUDIT_MAX_TOTAL_BYTES,
) -> tuple[str, ...]:
    """Eagerly validate all audit options before touching the filesystem."""
    validate_audit_severity_pair(min_severity, fail_on)
    _validate_int_range("max_files", max_files, low=1, high=_MAX_AUDIT_FILES_CAP)
    _validate_int_range("max_file_bytes", max_file_bytes, low=1, high=_MAX_AUDIT_FILE_BYTES_CAP)
    _validate_int_range("max_depth", max_depth, low=0, high=_MAX_AUDIT_DEPTH_CAP)
    _validate_int_range("max_entries", max_entries, low=1, high=_MAX_AUDIT_ENTRIES_CAP)
    _validate_int_range("max_total_bytes", max_total_bytes, low=1, high=_MAX_AUDIT_TOTAL_BYTES_CAP)
    return _normalize_excludes(excludes)


def _match_segments(path_parts: tuple[str, ...], pat_parts: tuple[str, ...]) -> bool:
    """Segment-by-segment glob match: ``*`` never crosses ``/``; ``**`` matches 0+ segments."""
    m = len(pat_parts)
    dp = [False] * (m + 1)
    dp[0] = True
    for j in range(1, m + 1):
        if pat_parts[j - 1] == "**":
            dp[j] = dp[j - 1]
    for seg in path_parts:
        nxt = [False] * (m + 1)
        for j in range(1, m + 1):
            p = pat_parts[j - 1]
            if p == "**":
                nxt[j] = nxt[j - 1] or dp[j]
            elif dp[j - 1] and fnmatch.fnmatchcase(seg, p):
                nxt[j] = True
        dp = nxt
    return dp[m]


def _matches_exclude_pattern(parts: tuple[str, ...], is_dir: bool, pattern: str) -> bool:
    if "/" not in pattern:
        return any(fnmatch.fnmatchcase(seg, pattern) for seg in parts)
    pat_parts = tuple(pattern.split("/"))
    if pat_parts[-1] == "**":
        prefix_parts = pat_parts[:-1]
        limit = len(parts) if is_dir else len(parts) - 1
        return any(_match_segments(parts[:i], prefix_parts) for i in range(1, limit + 1))
    return _match_segments(parts, pat_parts)


def _is_excluded(
    rel_posix: str,
    is_dir: bool,
    user_excludes: tuple[str, ...],
    use_default_excludes: bool,
) -> bool:
    parts = tuple(rel_posix.split("/"))
    if use_default_excludes and any(seg in DEFAULT_AUDIT_EXCLUDES for seg in parts):
        return True
    return any(_matches_exclude_pattern(parts, is_dir, pat) for pat in user_excludes)


def _audit_bytes_quiet(
    raw: bytes,
    *,
    target: str,
    is_notebook: bool,
    min_severity: Severity,
    target_id: str | None = None,
    ecosystem: str | None = None,
) -> AuditReport:
    source = raw.decode("utf-8-sig", errors="replace")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        # Python 3.11 emits DeprecationWarning (3.12+ emits SyntaxWarning) for invalid escapes in ast.parse
        warnings.filterwarnings("ignore", message=r".*invalid escape sequence.*", category=DeprecationWarning)
        report = audit_source(
            source,
            target=target,
            target_id=target_id,
            ecosystem=ecosystem,
            is_notebook=is_notebook,
        )
    if min_severity.rank > Severity.INFO.rank and report.findings:
        report.findings = [f for f in report.findings if f.severity.rank >= min_severity.rank]
    return report


def audit_file_safe(
    path: str | Path,
    *,
    min_severity: Severity = Severity.INFO,
    max_file_bytes: int = DEFAULT_AUDIT_MAX_FILE_BYTES,
    target_id: str | None = None,
    ecosystem: str | None = None,
    display_target: str | None = None,
) -> AuditReport:
    """Safely read and L1-audit a single regular ``.py`` or ``.ipynb`` file."""
    validate_audit_severity_pair(min_severity, None)
    _validate_int_range("max_file_bytes", max_file_bytes, low=1, high=_MAX_AUDIT_FILE_BYTES_CAP)
    norm_str = normalize_target_path_str(path)
    try:
        st = os.lstat(norm_str)
    except OSError:
        st = None
    if st is not None and is_link_or_junction_stat(st):
        raise SafeReadError("symlink", f"Refusing to read symlink or junction: {norm_str}")
    raw = read_regular_file_bounded(norm_str, max_file_bytes)
    p = Path(norm_str)
    return _audit_bytes_quiet(
        raw,
        target=display_target if display_target is not None else norm_str,
        is_notebook=classify_audit_extension(p.name) == "ipynb",
        min_severity=min_severity,
        target_id=target_id,
        ecosystem=ecosystem,
    )


def _read_fd_unbuffered(fd: int, max_bytes: int, *, allow_probe_byte: bool) -> tuple[bytes, int]:
    """Read up to ``max_bytes`` via unbuffered ``os.read``; charges every chunk immediately on error."""
    chunks: list[bytes] = []
    bytes_read = 0
    try:
        while bytes_read < max_bytes:
            want = min(65536, max_bytes - bytes_read)
            chunk = os.read(fd, want)
            if not chunk:
                break
            chunks.append(chunk)
            bytes_read += len(chunk)
        if bytes_read == max_bytes:
            if allow_probe_byte:
                extra = os.read(fd, 1)
                if extra:
                    bytes_read += len(extra)
                    err = SafeReadError("too_large", f"File exceeds {max_bytes} bytes.")
                    err.bytes_read = bytes_read  # type: ignore[attr-defined]
                    raise err
            elif os.fstat(fd).st_size > max_bytes:
                err = SafeReadError("too_large", f"File exceeds {max_bytes} bytes.")
                err.bytes_read = bytes_read  # type: ignore[attr-defined]
                raise err
    except SafeReadError:
        raise
    except OSError as exc:
        err = SafeReadError("io_error", f"Failed reading file: {exc}")
        err.bytes_read = bytes_read  # type: ignore[attr-defined]
        raise err from exc
    return b"".join(chunks), bytes_read


def _read_bounded_checked(
    *,
    path_str: str | None,
    dir_fd: int | None,
    name: str,
    max_bytes: int,
    expected_identity: tuple[int, int] | None,
    selected_regular: bool,
    allow_probe_byte: bool = True,
) -> tuple[bytes, int]:
    """Read a regular file up to ``max_bytes``, checking identity continuity and charging bytes read."""
    flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    fd = -1
    try:
        if dir_fd is not None:
            fd = os.open(name, flags, dir_fd=dir_fd)
        else:
            assert path_str is not None
            st_pre = os.lstat(path_str)
            if is_link_or_junction_stat(st_pre):
                raise SafeReadError("toctou_changed", f"Refusing symlink/junction after selection: {name}")
            fd = os.open(path_str, flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            code = "toctou_changed" if selected_regular else "not_regular"
            raise SafeReadError(code, f"Path is not a regular file: {name}")
        if expected_identity is not None and (st.st_dev, st.st_ino) != expected_identity:
            raise SafeReadError("toctou_changed", f"File identity changed after selection: {name}")
        if st.st_size > max_bytes:
            raise SafeReadError(
                "too_large", f"File size ({st.st_size} bytes) exceeds limit ({max_bytes} bytes)."
            )
        return _read_fd_unbuffered(fd, max_bytes, allow_probe_byte=allow_probe_byte)
    except SafeReadError as exc:
        if not hasattr(exc, "bytes_read"):
            exc.bytes_read = 0  # type: ignore[attr-defined]
        raise
    except OSError as exc:
        code = "toctou_changed" if exc.errno == errno.ELOOP else "io_error"
        err = SafeReadError(code, f"Cannot read file: {exc}")
        err.bytes_read = 0  # type: ignore[attr-defined]
        raise err from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _is_macos_system_link(path: Path) -> bool:
    return sys.platform == "darwin" and path.parts in {("/", "var"), ("/", "tmp"), ("/", "etc")}


def _check_path_segments_safe(path: Path) -> None:
    saw_non_dotdot = False
    for seg in path.parts:
        if seg in ("", "/", "\\") or seg.endswith((":\\", ":/")):
            continue
        if seg == "..":
            if saw_non_dotdot:
                raise ValueError(f"Refusing non-leading '..' traversal in output path: {path}")
            continue
        saw_non_dotdot = True
        if has_control_chars(seg) or is_windows_reserved_name(seg):
            raise ValueError(f"Refusing unsafe path component: {seg!r}")


def _check_existing_ancestors_not_links(parent: Path) -> None:
    """Verify no existing ancestor along ``parent`` is a symlink/junction (preserving macOS system links)."""
    chain: list[Path] = []
    cur = parent
    while True:
        chain.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent

    for anc in reversed(chain):
        if _is_macos_system_link(anc):
            continue
        try:
            st = os.lstat(anc)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SafeReadError("symlink", f"Refusing symlinked parent directory: {anc}") from exc
            raise
        if is_link_or_junction_stat(st):
            raise SafeReadError("symlink", f"Refusing symlinked/junctioned parent directory: {anc}")
        if not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(f"Output parent is not a directory: {anc}")


def validate_output_json_path(path: str | Path) -> Path:
    """Eagerly validate ``--out-json`` against NUL, dir/dot endings, reserved devices, FIFOs, and links."""
    raw = str(os.fspath(path))
    if "\x00" in raw or not raw.strip():
        raise ValueError("Output JSON path is empty or contains NUL byte.")
    if raw.endswith(("/", "\\")):
        raise ValueError(f"Output JSON path must name a file, not a directory: {raw!r}")
    raw_tail = raw.replace("\\", "/").rsplit("/", 1)[-1]
    if raw_tail in ("", ".", ".."):
        raise ValueError(f"Output JSON path must name a regular file: {raw!r}")
    norm = Path(normalize_target_path_str(raw))
    if norm.name in ("", ".", ".."):
        raise ValueError(f"Output JSON path must name a regular file: {raw!r}")
    _check_path_segments_safe(norm)
    _check_existing_ancestors_not_links(norm.parent)
    try:
        st = os.lstat(norm)
    except FileNotFoundError:
        return norm
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SafeReadError("symlink", f"Refusing to write JSON through symlink: {norm}") from exc
        raise
    if is_link_or_junction_stat(st):
        raise SafeReadError("symlink", f"Refusing to write JSON through symlink or junction: {norm}")
    if not stat.S_ISREG(st.st_mode):
        raise SafeReadError("not_regular", f"Refusing to write JSON to non-regular destination: {norm}")
    return norm


def _ensure_parent_dirs_no_links_windows(parent: Path) -> None:
    _check_existing_ancestors_not_links(parent)
    missing: list[Path] = []
    cur = parent
    while cur != cur.parent and not os.path.lexists(cur):
        missing.append(cur)
        cur = cur.parent
    for d in reversed(missing):
        try:
            os.mkdir(d)
        except FileExistsError:
            st = os.lstat(d)
            if is_link_or_junction_stat(st):
                raise SafeReadError("symlink", f"Refusing symlinked/junctioned directory: {d}") from None
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(f"Parent path is not a directory: {d}") from None


def _classify_parent_step_error(cur_fd: int, seg: str, exc: OSError) -> Exception:
    if exc.errno == errno.ELOOP:
        return SafeReadError("symlink", f"Refusing symlinked output parent segment: {seg}")
    if exc.errno == errno.ENOTDIR:
        try:
            if is_link_or_junction_stat(os.stat(seg, dir_fd=cur_fd, follow_symlinks=False)):
                return SafeReadError("symlink", f"Refusing symlinked output parent segment: {seg}")
        except OSError:
            pass
    return exc


def _open_parent_segment_posix(cur_fd: int, seg: str, step_flags: int) -> int:
    try:
        try:
            return os.open(seg, step_flags, dir_fd=cur_fd)
        except FileNotFoundError:
            with contextlib.suppress(FileExistsError):
                os.mkdir(seg, dir_fd=cur_fd)
            return os.open(seg, step_flags, dir_fd=cur_fd)
    except OSError as exc:
        raise _classify_parent_step_error(cur_fd, seg, exc) from exc


def _open_or_create_parent_fd_posix(parent: Path) -> int:
    """Walk/create ``parent`` segment-by-segment anchored to open ``dir_fd``s (zero intermediate race)."""
    o_dir = getattr(os, "O_DIRECTORY", 0)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    is_abs = parent.is_absolute()
    anchor = "/" if is_abs else "."
    segments = [p for p in parent.parts if p not in ("", "/", "\\", ".")]
    cur_fd = os.open(anchor, os.O_RDONLY | o_dir)
    try:
        for idx, seg in enumerate(segments):
            allow_macos_top = (
                is_abs and idx == 0 and sys.platform == "darwin" and seg in ("var", "tmp", "etc")
            )
            step_flags = os.O_RDONLY | o_dir | (0 if allow_macos_top else o_nofollow)
            nxt_fd = _open_parent_segment_posix(cur_fd, seg, step_flags)
            old_fd, cur_fd = cur_fd, nxt_fd
            with contextlib.suppress(OSError):
                os.close(old_fd)
        ret_fd, cur_fd = cur_fd, -1
        return ret_fd
    finally:
        if cur_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(cur_fd)


def _atomic_publish_posix(parent: Path, leaf: str, data: bytes) -> None:
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    dir_fd = _open_or_create_parent_fd_posix(parent)
    tmp_name: str | None = None
    try:
        try:
            st = os.stat(leaf, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None:
            if is_link_or_junction_stat(st):
                raise SafeReadError("symlink", f"Refusing to overwrite symlink: {parent / leaf}")
            if not stat.S_ISREG(st.st_mode):
                raise SafeReadError("not_regular", f"Refusing to overwrite non-regular file: {parent / leaf}")
        cand = f".cupel-audit-{os.getpid()}-{secrets.token_hex(8)}.tmp"
        fd = os.open(cand, os.O_WRONLY | os.O_CREAT | os.O_EXCL | o_nofollow, 0o644, dir_fd=dir_fd)
        tmp_name = cand
        try:
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(data)
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        with contextlib.suppress(OSError):
            os.close(dir_fd)


def _atomic_publish_fallback(parent: Path, leaf: str, data: bytes) -> None:
    _ensure_parent_dirs_no_links_windows(parent)
    dest = parent / leaf
    try:
        st = os.lstat(dest)
    except FileNotFoundError:
        st = None
    if st is not None:
        if is_link_or_junction_stat(st):
            raise SafeReadError("symlink", f"Refusing to overwrite symlink or junction: {dest}")
        if not stat.S_ISREG(st.st_mode):
            raise SafeReadError("not_regular", f"Refusing to overwrite non-regular file: {dest}")
    tmp_path = parent / f".cupel-audit-{os.getpid()}-{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    created = False
    fd = -1
    try:
        fd = os.open(str(tmp_path), flags, 0o644)
        created = True
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
        os.replace(str(tmp_path), str(dest))
        created = False
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        if created:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def write_json_bytes_atomic_safe(path: str | Path, data: bytes) -> None:
    """Atomically publish JSON bytes without following symlinks/junctions or truncating aliases/FIFOs."""
    norm = validate_output_json_path(path)
    if _supports_dir_fd():
        _atomic_publish_posix(norm.parent, norm.name, data)
    else:
        _atomic_publish_fallback(norm.parent, norm.name, data)


@dataclass(slots=True)
class _WalkLimits:
    min_severity: Severity
    norm_excludes: tuple[str, ...]
    use_default_excludes: bool
    max_files: int
    max_file_bytes: int
    max_depth: int
    max_entries: int
    max_total_bytes: int


@dataclass(slots=True)
class _WalkState:
    result: DirectoryAuditResult
    limits: _WalkLimits
    sev_counts: Counter[Severity]
    rule_files: Counter[str]
    tax_files: Counter[str]
    truncation_reasons: list[str] = field(default_factory=list)
    truncation_seen: set[str] = field(default_factory=set)
    files_attempted: int = 0
    entries_seen: int = 0
    total_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _QueuedEntry:
    kind: str  # "dir" | "file"
    name: str
    rel: str
    identity: tuple[int, int] | None
    is_regular: bool


@dataclass(slots=True)
class _DirFrame:
    path_str: str
    dir_fd: int | None
    rel_prefix: str
    depth: int
    ancestors: frozenset[tuple[int, int]]
    pending: list[_QueuedEntry]


def _add_truncation(state: _WalkState, reason: str) -> None:
    state.result.truncated = True
    if reason not in state.truncation_seen:
        state.truncation_seen.add(reason)
        state.truncation_reasons.append(reason)
        state.result.truncated_reason = "; ".join(state.truncation_reasons)


def _record_skipped(res: DirectoryAuditResult, path: str, code: str, message: str) -> None:
    if len(res.skipped_files) < _MAX_AUDIT_SKIPPED_DETAILS:
        res.skipped_files.append(SkippedEntry(path, code, message))


def _record_report(state: _WalkState, report: AuditReport) -> None:
    state.result.files_scanned += 1
    if report.parse_error is not None:
        state.result.parse_errors += 1
        state.result.reports.append(report)
        return
    state.result.files_parsed_ok += 1
    if not report.findings:
        return
    state.result.files_with_findings += 1
    state.result.reports.append(report)
    seen_rules: set[str] = set()
    seen_tax: set[str] = set()
    for f in report.findings:
        state.sev_counts[f.severity] += 1
        seen_rules.add(f.rule_id)
        seen_tax.add(f.taxonomy)
    for rid in seen_rules:
        state.rule_files[rid] += 1
    for tax in seen_tax:
        state.tax_files[tax] += 1


def _classify_root_open_error(norm_str: str, exc: OSError) -> Exception:
    if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
        return exc
    try:
        if is_link_or_junction_stat(os.lstat(norm_str)):
            return SafeReadError("symlink", f"Refusing to audit symlinked root directory: {norm_str}")
    except OSError:
        pass
    if exc.errno == errno.ELOOP:
        return SafeReadError("symlink", f"Refusing to audit symlinked root directory: {norm_str}")
    return NotADirectoryError(f"Path is not a directory: {norm_str}")


def _open_root_frame(root: str | Path, frames: list[_DirFrame]) -> tuple[str, _DirFrame]:
    norm_str = normalize_target_path_str(root)
    if _supports_dir_fd():
        o_dir = getattr(os, "O_DIRECTORY", 0)
        o_nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            root_fd = os.open(norm_str, os.O_RDONLY | o_dir | o_nofollow)
        except OSError as exc:
            raise _classify_root_open_error(norm_str, exc) from exc
        try:
            st = os.fstat(root_fd)
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(f"Path is not a directory: {norm_str}")
            anc = frozenset({(st.st_dev, st.st_ino)}) if st.st_ino != 0 else frozenset()
            frame = _DirFrame(norm_str, root_fd, "", 0, anc, [])
            frames.append(frame)
            root_fd = -1
            return norm_str, frame
        finally:
            if root_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(root_fd)

    st = os.lstat(norm_str)
    if is_link_or_junction_stat(st):
        raise SafeReadError("symlink", f"Refusing to audit symlink or junction root directory: {norm_str}")
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"Path is not a directory: {norm_str}")
    anc = frozenset({(st.st_dev, st.st_ino)}) if st.st_ino != 0 else frozenset()
    frame = _DirFrame(norm_str, None, "", 0, anc, [])
    frames.append(frame)
    return norm_str, frame


def _classify_scandir_entry(entry: os.DirEntry[str]) -> tuple[bool, bool]:
    """Quickly classify entry WHILE ``scandir``/``dir_fd`` is open: ``(is_link, is_dir)``."""
    if entry.is_symlink():
        return True, False
    if sys.platform == "win32":
        st = entry.stat(follow_symlinks=False)
        if is_link_or_junction_stat(st):
            return True, False
        return False, stat.S_ISDIR(st.st_mode)
    return False, entry.is_dir(follow_symlinks=False)


def _resolve_selected_identity(
    entry: os.DirEntry[str],
    full_path: str,
) -> tuple[bool, bool, bool, tuple[int, int] | None]:
    """Fetch real non-zero ``(st_dev, st_ino)`` for kept candidates (Windows ``os.lstat``, POSIX ``entry.stat``)."""
    st = os.lstat(full_path) if sys.platform == "win32" else entry.stat(follow_symlinks=False)
    if is_link_or_junction_stat(st):
        return True, False, False, None
    ident = (st.st_dev, st.st_ino) if st.st_ino != 0 else None
    return False, stat.S_ISDIR(st.st_mode), stat.S_ISREG(st.st_mode), ident


def _populate_frame_entries(state: _WalkState, frame: _DirFrame) -> None:
    """Enumerate and classify directory entries while handle is open, enforcing ``max_entries``."""
    target: int | str = frame.dir_fd if frame.dir_fd is not None else frame.path_str
    classified: list[_QueuedEntry] = []
    try:
        with os.scandir(target) as it:
            for entry in it:
                state.entries_seen += 1
                if state.entries_seen > state.limits.max_entries:
                    _add_truncation(state, f"Reached max_entries limit ({state.limits.max_entries})")
                    break
                name = entry.name
                rel = f"{frame.rel_prefix}/{name}" if frame.rel_prefix else name
                try:
                    is_link, is_dir = _classify_scandir_entry(entry)
                except OSError as exc:
                    state.result.skipped_errors += 1
                    _record_skipped(state.result, rel, "io_error", str(exc))
                    continue
                if is_link:
                    state.result.skipped_symlinks += 1
                    continue
                if _is_excluded(rel, is_dir, state.limits.norm_excludes, state.limits.use_default_excludes):
                    continue
                if not is_dir and classify_audit_extension(name) is None:
                    continue
                try:
                    is_link2, is_dir2, is_reg2, ident = _resolve_selected_identity(
                        entry, os.path.join(frame.path_str, name)
                    )
                except OSError as exc:
                    state.result.skipped_errors += 1
                    _record_skipped(state.result, rel, "io_error", str(exc))
                    continue
                if is_link2:
                    state.result.skipped_symlinks += 1
                    continue
                classified.append(_QueuedEntry("dir" if is_dir2 else "file", name, rel, ident, is_reg2))
    except OSError as exc:
        if frame.depth == 0:
            raise
        state.result.skipped_errors += 1
        _record_skipped(state.result, frame.rel_prefix or ".", "io_error", str(exc))
        return

    # Key ``name + ('/' if kind == 'dir' else '')`` matches full relative POSIX path lexicographic order ('.' < '/')
    classified.sort(key=lambda item: item.name + ("/" if item.kind == "dir" else ""))
    frame.pending = list(reversed(classified))


def _open_child_dir_frame(
    state: _WalkState,
    parent: _DirFrame,
    item: _QueuedEntry,
    frames: list[_DirFrame],
) -> _DirFrame | None:
    if state.entries_seen > state.limits.max_entries:
        _add_truncation(state, f"Reached max_entries limit ({state.limits.max_entries})")
        return None
    child_depth = parent.depth + 1
    if child_depth > state.limits.max_depth:
        _add_truncation(state, f"Reached max_depth limit ({state.limits.max_depth})")
        return None
    child_path = os.path.join(parent.path_str, item.name)

    if parent.dir_fd is not None:
        o_dir = getattr(os, "O_DIRECTORY", 0)
        o_nofollow = getattr(os, "O_NOFOLLOW", 0)
        child_fd = -1
        try:
            child_fd = os.open(item.name, os.O_RDONLY | o_dir | o_nofollow, dir_fd=parent.dir_fd)
            st = os.fstat(child_fd)
            ident = (st.st_dev, st.st_ino) if st.st_ino != 0 else None
            if item.identity is not None and ident != item.identity:
                state.result.skipped_errors += 1
                _record_skipped(
                    state.result, item.rel, "toctou_changed", f"Directory identity changed: {item.rel}"
                )
                return None
            if ident is not None and ident in parent.ancestors:
                _add_truncation(state, "Detected directory cycle(s)")
                _record_skipped(state.result, item.rel, "cycle", f"Skipped directory cycle at {item.rel}")
                return None
            next_anc = parent.ancestors | ({ident} if ident is not None else set())
            frame = _DirFrame(child_path, child_fd, item.rel, child_depth, next_anc, [])
            frames.append(frame)
            child_fd = -1
            return frame
        except OSError as exc:
            code = "toctou_changed" if exc.errno in (errno.ELOOP, errno.ENOTDIR) else "io_error"
            state.result.skipped_errors += 1
            _record_skipped(state.result, item.rel, code, str(exc))
            return None
        finally:
            if child_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(child_fd)

    try:
        st = os.lstat(child_path)
    except OSError as exc:
        state.result.skipped_errors += 1
        _record_skipped(state.result, item.rel, "io_error", str(exc))
        return None
    ident = (st.st_dev, st.st_ino) if st.st_ino != 0 else None
    if (
        is_link_or_junction_stat(st)
        or not stat.S_ISDIR(st.st_mode)
        or (item.identity is not None and ident != item.identity)
    ):
        state.result.skipped_errors += 1
        _record_skipped(
            state.result, item.rel, "toctou_changed", f"Directory changed after selection: {item.rel}"
        )
        return None
    if ident is not None and ident in parent.ancestors:
        _add_truncation(state, "Detected directory cycle(s)")
        _record_skipped(state.result, item.rel, "cycle", f"Skipped directory cycle at {item.rel}")
        return None
    next_anc = parent.ancestors | ({ident} if ident is not None else set())
    frame = _DirFrame(child_path, None, item.rel, child_depth, next_anc, [])
    frames.append(frame)
    return frame


def _audit_frame_file(state: _WalkState, frame: _DirFrame, item: _QueuedEntry) -> bool:
    """Audit one selected file inside ``frame``. Returns False if a global budget truncated the scan."""
    if state.files_attempted >= state.limits.max_files:
        _add_truncation(state, f"Reached max_files limit ({state.limits.max_files})")
        return False
    remaining = state.limits.max_total_bytes - state.total_bytes
    if remaining <= 0:
        _add_truncation(state, f"Reached max_total_bytes limit ({state.limits.max_total_bytes})")
        return False

    state.files_attempted += 1
    read_cap = min(state.limits.max_file_bytes, remaining)
    full_path = None if frame.dir_fd is not None else os.path.join(frame.path_str, item.name)
    try:
        raw, bytes_read = _read_bounded_checked(
            path_str=full_path,
            dir_fd=frame.dir_fd,
            name=item.name,
            max_bytes=read_cap,
            expected_identity=item.identity,
            selected_regular=item.is_regular,
            allow_probe_byte=read_cap < remaining,
        )
    except SafeReadError as exc:
        state.total_bytes += int(getattr(exc, "bytes_read", 0))
        if exc.code == "too_large" and read_cap < state.limits.max_file_bytes:
            _add_truncation(state, f"Reached max_total_bytes limit ({state.limits.max_total_bytes})")
            return False
        if exc.code == "too_large":
            state.result.skipped_too_large += 1
            _record_skipped(state.result, item.rel, "too_large", str(exc))
            return True
        code = "toctou_changed" if exc.code == "symlink" else exc.code
        state.result.skipped_errors += 1
        _record_skipped(state.result, item.rel, code, str(exc))
        return True

    state.total_bytes += bytes_read
    report = _audit_bytes_quiet(
        raw,
        target=item.rel,
        is_notebook=classify_audit_extension(item.name) == "ipynb",
        min_severity=state.limits.min_severity,
    )
    _record_report(state, report)
    return True


def _close_frame(frame: _DirFrame) -> None:
    if frame.dir_fd is not None:
        fd = frame.dir_fd
        frame.dir_fd = None
        with contextlib.suppress(OSError):
            os.close(fd)


def audit_directory(
    root: str | Path,
    *,
    min_severity: Severity = Severity.INFO,
    excludes: Sequence[str] = (),
    use_default_excludes: bool = True,
    max_files: int = DEFAULT_AUDIT_MAX_FILES,
    max_file_bytes: int = DEFAULT_AUDIT_MAX_FILE_BYTES,
    max_depth: int = DEFAULT_AUDIT_MAX_DEPTH,
    max_entries: int = DEFAULT_AUDIT_MAX_ENTRIES,
    max_total_bytes: int = DEFAULT_AUDIT_MAX_TOTAL_BYTES,
) -> DirectoryAuditResult:
    """Recursively and safely L1-audit all ``.py`` and ``.ipynb`` files under ``root``."""
    norm_excludes = validate_audit_options(
        min_severity=min_severity,
        fail_on=None,
        excludes=excludes,
        max_files=max_files,
        max_file_bytes=max_file_bytes,
        max_depth=max_depth,
        max_entries=max_entries,
        max_total_bytes=max_total_bytes,
    )
    t0 = time.perf_counter()
    frames: list[_DirFrame] = []
    try:
        norm_root, root_frame = _open_root_frame(root, frames)
        res = DirectoryAuditResult(root=norm_root, l1_version=L1_VERSION, min_severity=min_severity.value)
        limits = _WalkLimits(
            min_severity=min_severity,
            norm_excludes=norm_excludes,
            use_default_excludes=use_default_excludes,
            max_files=max_files,
            max_file_bytes=max_file_bytes,
            max_depth=max_depth,
            max_entries=max_entries,
            max_total_bytes=max_total_bytes,
        )
        state = _WalkState(res, limits, Counter(), Counter(), Counter())
        _populate_frame_entries(state, root_frame)
        while frames:
            cur = frames[-1]
            if not cur.pending:
                _close_frame(frames.pop())
                continue
            item = cur.pending.pop()
            if item.kind == "file":
                if not _audit_frame_file(state, cur, item):
                    break
            else:
                child = _open_child_dir_frame(state, cur, item, frames)
                if child is not None:
                    _populate_frame_entries(state, child)
    finally:
        while frames:
            _close_frame(frames.pop())

    res.elapsed_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
    res.counts_by_severity = {sev.value: state.sev_counts.get(sev, 0) for sev in Severity}
    res.files_by_rule = dict(sorted(state.rule_files.items(), key=lambda kv: (-kv[1], kv[0])))
    res.files_by_taxonomy = dict(sorted(state.tax_files.items(), key=lambda kv: (-kv[1], kv[0])))
    return res


def should_fail_audit(
    result: AuditReport | DirectoryAuditResult,
    *,
    fail_on: Severity | None,
) -> bool:
    """Return True if a CI gate with ``fail_on`` should exit non-zero (fail-closed)."""
    if fail_on is None:
        return False
    if not isinstance(fail_on, Severity):
        raise ValueError(f"fail_on must be a Severity enum or None, got {fail_on!r}")
    if isinstance(result, AuditReport):
        if result.parse_error is not None:
            return True
        return any(f.severity.rank >= fail_on.rank for f in result.findings)
    validate_audit_severity_pair(Severity(result.min_severity), fail_on)
    if (
        result.truncated
        or result.parse_errors > 0
        or result.skipped_too_large > 0
        or result.skipped_errors > 0
    ):
        return True
    return any(f.severity.rank >= fail_on.rank for rep in result.reports for f in rep.findings)
