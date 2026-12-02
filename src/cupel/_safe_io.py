"""TOCTOU-hardened, symlink-safe, size-bounded regular file reader for CUPEL."""

from __future__ import annotations

import contextlib
import errno
import os
import stat
from pathlib import Path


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
