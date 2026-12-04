"""TOCTOU-hardened, symlink-safe bounded reader and atomic new-directory writer for CUPEL."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

from cupel._primitives import has_control_chars, is_windows_reserved_name


class SafeReadError(OSError):
    """Structured fail-closed error raised by ``read_regular_file_bounded``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def read_regular_file_bounded(path: str | Path, max_bytes: int) -> bytes:
    """Read a regular file up to ``max_bytes`` without following symlinks or blocking on FIFOs.

    Raises ``SafeReadError`` with ``code`` in
    ``{"nul_path", "symlink", "not_regular", "too_large", "io_error"}``.
    """
    raw_path = os.fspath(path)
    p_str = str(raw_path)
    if "\x00" in p_str:
        raise SafeReadError("nul_path", "Path contains embedded NUL byte.")

    try:
        p = Path(p_str)
        if p.is_symlink():
            raise SafeReadError("symlink", f"Refusing to read symlink: {p_str}")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(p_str, flags)
    except SafeReadError:
        raise
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
            raise SafeReadError("symlink", f"Refusing to read symlink: {p_str}") from exc
        raise SafeReadError("io_error", f"Cannot open file: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SafeReadError("not_regular", f"Path is not a regular file: {p_str}")
        if st.st_size > max_bytes:
            raise SafeReadError(
                "too_large",
                f"File size ({st.st_size} bytes) exceeds limit ({max_bytes} bytes).",
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    except SafeReadError:
        raise
    except OSError as exc:
        raise SafeReadError("io_error", f"Failed reading file: {exc}") from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    if len(raw) > max_bytes:
        raise SafeReadError("too_large", f"File exceeds {max_bytes} bytes.")
    return raw


class SafeWriteError(OSError):
    """Structured fail-closed error raised by ``write_new_files``.

    ``residual`` lists private staging paths that could not be removed (never a user file).
    """

    def __init__(self, code: str, message: str, residual: tuple[str, ...] = ()) -> None:
        if residual:
            message = f"{message} (could not remove private staging: {list(residual)})"
        super().__init__(message)
        self.code = code
        self.residual = residual


_NEW_FILE_FLAGS = (
    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
)
_EXISTS_ERRNOS = frozenset({errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EISDIR})
_RENAME_ATTEMPTS = 10 if sys.platform == "win32" else 1


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _create_exclusive(path: str) -> int:
    return os.open(path, _NEW_FILE_FLAGS, 0o644)


def _check_plain_names(names: list[str]) -> None:
    for name in names:
        if (
            name in ("", ".", "..")
            or has_control_chars(name)
            or any(ch in name for ch in '/\\:*?"<>|')
            or name.endswith((" ", "."))
            or is_windows_reserved_name(name)
        ):
            raise SafeWriteError("invalid_name", f"Refusing unsafe file name {name!r}.")
    if len({n.casefold() for n in names}) != len(names):
        raise SafeWriteError("invalid_name", f"File names collide case-insensitively: {names!r}.")


def _encode_all(files: dict[str, str]) -> dict[str, bytes]:
    try:
        return {name: text.encode("utf-8") for name, text in files.items()}
    except (UnicodeEncodeError, AttributeError) as exc:
        raise SafeWriteError("invalid_content", f"File contents must be UTF-8 encodable text: {exc}") from exc


def _resolve_new_target(directory: str | Path) -> Path:
    d_str = str(os.fspath(directory))
    if "\x00" in d_str:
        raise SafeWriteError("nul_path", "Path contains embedded NUL byte.")
    abs_dir = os.path.abspath(d_str)
    leaf = os.path.basename(abs_dir)
    parent = Path(
        os.path.realpath(os.path.dirname(abs_dir))
    )  # ancestors resolved once (e.g. /tmp -> /private/tmp)
    if leaf in ("", ".", "..") or not parent.is_dir():
        raise SafeWriteError("missing_parent", f"Parent directory does not exist: {os.path.dirname(abs_dir)}")
    target = parent / leaf
    if os.path.lexists(target):
        raise SafeWriteError(
            "exists", f"Refusing to use an existing path: {target} (init only creates a new directory)"
        )
    return target


def _publish(staging: str, target: Path) -> None:
    """Rename the staging directory to ``target``; never onto an existing path.

    Windows antivirus/indexer handles on a freshly written directory make ``rename`` fail transiently with
    ``PermissionError`` (WinError 5), so Windows retries a few times (about 2 s at most), re-checking that
    ``target`` still does not exist before every attempt.
    """
    for attempt in range(_RENAME_ATTEMPTS):
        if os.path.lexists(target):
            raise SafeWriteError("exists", f"Target appeared during init: {target}")
        try:
            os.rename(staging, target)
            return
        except PermissionError:
            if attempt == _RENAME_ATTEMPTS - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _identity(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _discard(staging: str, owned: tuple[int, int] | None) -> tuple[str, ...]:
    """Remove the private staging directory only if it is still the one ``mkdtemp`` created; else report it."""
    if owned is None or _identity(staging) != owned:
        return (staging,) if os.path.lexists(staging) else ()
    shutil.rmtree(staging, ignore_errors=True)
    return (staging,) if os.path.lexists(staging) else ()


def write_new_files(directory: str | Path, files: dict[str, str]) -> tuple[str, ...]:
    """Create the new directory ``directory`` holding every UTF-8 file in ``files``, atomically.

    ``directory`` must not exist (``init`` never writes into an existing directory). The files are written
    into a private staging directory (``mkdtemp``: random name, mode 0700) next to the target, and the
    staging directory is then published with a single ``rename``. Nothing appears at ``directory`` unless
    every file was written, and on failure only the private staging directory is removed: no user-visible
    entry is deleted or overwritten. On Windows the rename fails if anything appeared at the target; on
    POSIX it fails for a file, a symlink or a non-empty directory (``rename`` never follows a link; only an
    empty directory created concurrently in the last instant could be replaced). Cleanup removes the staging
    directory only if its identity (device, inode) is unchanged; otherwise it is left and reported.

    Threat model: this defends against overwriting or deleting user entries, symlink redirection at the
    target and partial scaffolds. It does not defend against a concurrent process running with the user's
    own permissions that renames entries in the parent directory during the call: such a process can already
    modify or delete those files directly.
    """
    _check_plain_names(list(files))
    payloads = _encode_all(files)
    target = _resolve_new_target(directory)
    try:
        staging = tempfile.mkdtemp(prefix=f".{target.name}.cupel-", dir=target.parent)
    except OSError as exc:
        raise SafeWriteError(
            "io_error", f"Cannot create a staging directory in {target.parent}: {exc}"
        ) from exc
    owned = _identity(staging)
    try:
        for name, data in payloads.items():
            fd = _create_exclusive(os.path.join(staging, name))
            try:
                _write_all(fd, data)
            finally:
                os.close(fd)
        os.chmod(staging, 0o755)
        _publish(staging, target)
    except OSError as exc:
        residual = _discard(staging, owned)
        if isinstance(exc, SafeWriteError):
            code = exc.code
        else:
            code = "exists" if isinstance(exc, FileExistsError) or exc.errno in _EXISTS_ERRNOS else "io_error"
        raise SafeWriteError(code, f"Failed creating scaffold {target}: {exc}", residual) from exc
    return tuple(str(target / name) for name in payloads)
