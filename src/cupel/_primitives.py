"""Pure zero-I/O primitive validators and cross-platform constants for CUPEL."""

from __future__ import annotations

import math
from typing import Any, TypeGuard

WIN_RESERVED_DEVICES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)


def is_strict_finite_number(val: Any) -> TypeGuard[int | float]:
    """Return True iff ``val`` is a finite int/float (excluding ``bool`` and huge overflow ints)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def is_strict_int(val: Any) -> TypeGuard[int]:
    """Return True iff ``val`` is an ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def has_control_chars(val: str) -> bool:
    """Return True iff ``val`` contains ASCII control characters (< 32) or DEL (127)."""
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in val)
