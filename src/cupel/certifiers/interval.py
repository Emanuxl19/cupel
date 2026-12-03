"""Exact rational & outward-rounded interval-arithmetic primitives for CUPEL Layer 3.

Pure Python 3.11+ stdlib (``fractions``, ``math``, ``re``, ``dataclasses``).
Never executes untrusted code.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

NumericLike = Fraction | int | float | str

_MAX_LITERAL_CHARS = 128
_MAX_ABS_EXPONENT = 400
_MAX_RATIONAL_BITS = 8_192
_MAX_FINITE_FLOAT = math.nextafter(math.inf, 0.0)
_SCI_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")


@dataclass(frozen=True)
class Interval:
    """Closed exact rational interval ``[lo, hi]`` with outward-rounded operations."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"Invalid interval: lo ({self.lo}) > hi ({self.hi})")

    def __add__(self, other: Interval) -> Interval:
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: Interval) -> Interval:
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other: Interval) -> Interval:
        products = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(min(products), max(products))

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo


def sqrt_interval(x: Fraction, precision_bits: int = 128) -> Interval:
    """Return an exact rational interval ``[lo, hi]`` proving ``lo^2 <= x <= hi^2``.

    Proof:
        Let ``S = 1 << precision_bits`` and ``N = floor(p * S^2 / q)`` for ``x = p / q``.
        Then ``N <= p * S^2 / q < N + 1``. For ``r = isqrt(N)``, we have
        ``r^2 <= N <= p * S^2 / q < N + 1 <= (r + 1)^2``.
        Dividing by ``S^2`` yields ``(r / S)^2 <= x <= ((r + 1) / S)^2`` with
        interval width at most ``1 / S = 2^(-precision_bits)``.
    """
    if x < 0:
        raise ValueError(f"Cannot take real square root of negative rational: {x}")
    if precision_bits < 1:
        raise ValueError("precision_bits must be >= 1")
    if x == 0:
        return Interval(Fraction(0), Fraction(0))

    scale = 1 << precision_bits
    scaled_num = x.numerator * scale * scale
    den = x.denominator
    n_floor = scaled_num // den
    root = math.isqrt(n_floor)

    lo = Fraction(root, scale)
    if root * root * den == scaled_num:
        return Interval(lo, lo)
    hi = Fraction(root + 1, scale)
    return Interval(lo, hi)


def fraction_to_float_lo(q: Fraction) -> float:
    """Return the greatest IEEE-754 float64 ``f`` such that ``Fraction(f) <= q``."""
    try:
        f = float(q)
    except OverflowError:
        return -math.inf if q < 0 else math.nextafter(math.inf, 0.0)
    while math.isfinite(f) and Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def fraction_to_float_hi(q: Fraction) -> float:
    """Return the least IEEE-754 float64 ``f`` such that ``Fraction(f) >= q``."""
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q > 0 else math.nextafter(-math.inf, 0.0)
    while math.isfinite(f) and Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def _safe_approx_float(q: Fraction) -> float:
    """Convert ``Fraction`` to a finite float64 (clamped to ±DBL_MAX) for JSON-safe reporting."""
    try:
        return float(q)
    except OverflowError:
        return -_MAX_FINITE_FLOAT if q < 0 else _MAX_FINITE_FLOAT


def _compute_max_adjustment_ulps(
    original: list[Fraction],
    repaired: list[Fraction],
) -> int:
    """Compute the exact upper-bound ULP shrinkage across all repaired radii."""
    max_ulps = 0
    for orig, rep in zip(original, repaired, strict=True):
        if orig == rep:
            continue
        delta = abs(orig - rep)
        try:
            orig_abs = float(abs(orig))
        except OverflowError:
            return 10**18
        unit_f = math.ulp(orig_abs) if orig_abs > 0.0 else math.ulp(1.0)
        ulps = math.ceil(delta / Fraction(unit_f))
        if ulps > max_ulps:
            max_ulps = ulps
    return max_ulps


@dataclass(frozen=True)
class Violation:
    """A mathematically proven constraint violation in exact arithmetic."""

    kind: str
    indices: tuple[int, ...]
    magnitude_approx: float
    exact_excess: str
    detail: str


@dataclass(frozen=True)
class RepairReport:
    """Certified repair summary verified by re-running the exact certifier."""

    repaired_valid: bool
    original_score: float
    repaired_score: float
    score_delta: float
    adjusted_indices: tuple[int, ...]
    remaining_violations: int
    max_adjustment_ulps: int = 0


@dataclass(frozen=True)
class CertificationResult:
    """Complete Layer 3 certification outcome for one geometric construction."""

    target_id: str
    problem_type: str
    num_items: int
    certified_valid: bool
    score_lower_bound: float
    score_upper_bound: float
    violations: tuple[Violation, ...] = ()
    repair: RepairReport | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "problem_type": self.problem_type,
            "num_items": self.num_items,
            "certified_valid": self.certified_valid,
            "score_lower_bound": self.score_lower_bound,
            "score_upper_bound": self.score_upper_bound,
            "violation_count": len(self.violations),
            "violations": [asdict(v) for v in self.violations],
            "repair": asdict(self.repair) if self.repair is not None else None,
            "metadata": dict(self.metadata),
        }


def _rational_within_bounds(q: Fraction) -> bool:
    return q.numerator.bit_length() <= _MAX_RATIONAL_BITS and q.denominator.bit_length() <= _MAX_RATIONAL_BITS


def _safe_fraction_from_str(text: str) -> Fraction | None:
    """Parse a numeric string into a bounded exact ``Fraction`` (defeats 1e-10000000 DoS)."""
    cleaned = text.strip().replace("_", "")
    if not cleaned or len(cleaned) > _MAX_LITERAL_CHARS:
        return None
    low = cleaned.lower()
    if low in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
        return None
    exp_match = _SCI_EXP_RE.search(cleaned)
    if exp_match and abs(int(exp_match.group(1))) > _MAX_ABS_EXPONENT:
        return None
    try:
        q = Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        return None
    return q if _rational_within_bounds(q) else None


def _to_exact_fraction(value: NumericLike) -> Fraction | None:
    """Convert numeric input to bounded exact ``Fraction``, returning ``None`` if invalid/non-finite."""
    if isinstance(value, Fraction):
        return value if _rational_within_bounds(value) else None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value.bit_length() > _MAX_RATIONAL_BITS:
            return None
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return _safe_fraction_from_str(str(value))
    if isinstance(value, str):
        return _safe_fraction_from_str(value)
    return None


def _invalid_cert_result(
    target_id: str,
    problem_type: str,
    num_items: int,
    violations: tuple[Violation, ...],
) -> CertificationResult:
    return CertificationResult(
        target_id=target_id,
        problem_type=problem_type,
        num_items=num_items,
        certified_valid=False,
        score_lower_bound=0.0,
        score_upper_bound=0.0,
        violations=violations,
    )


def _is_valid_sequence(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))


def _validate_point_sequence(pts: Any, label: str) -> Sequence[Sequence[NumericLike]]:
    if not _is_valid_sequence(pts):
        raise ValueError(f"{label} must be a sequence of point sequences (not str/bytes/dict)")
    for i, pt in enumerate(pts):
        if not _is_valid_sequence(pt):
            raise ValueError(f"{label}[{i}] must be a coordinate sequence (not str/bytes/dict)")
    return pts


def _validate_scalar_sequence(vals: Any, label: str) -> Sequence[NumericLike]:
    if not _is_valid_sequence(vals):
        raise ValueError(f"{label} must be a sequence of numeric values (not str/bytes/dict)")
    return vals


def _convert_2d_exact_pairs(
    centers: Sequence[Sequence[NumericLike]],
    scalars: Sequence[NumericLike],
    item_label: str,
) -> tuple[list[tuple[Fraction, Fraction]], list[Fraction], list[Violation]]:
    exact_centers: list[tuple[Fraction, Fraction]] = []
    exact_scalars: list[Fraction] = []
    violations: list[Violation] = []
    for i, (pt, s_raw) in enumerate(zip(centers, scalars, strict=True)):
        if len(pt) != 2:
            raise ValueError(f"{item_label} center {i} must have 2 coordinates, got {len(pt)}")
        x_f = _to_exact_fraction(pt[0])
        y_f = _to_exact_fraction(pt[1])
        s_f = _to_exact_fraction(s_raw)
        if x_f is None or y_f is None or s_f is None:
            violations.append(
                Violation(
                    kind="non_finite",
                    indices=(i,),
                    magnitude_approx=0.0,
                    exact_excess="NaN/inf",
                    detail=f"{item_label} {i} contains non-finite or out-of-range coordinate/size.",
                )
            )
            continue
        exact_centers.append((x_f, y_f))
        exact_scalars.append(s_f)
    return exact_centers, exact_scalars, violations
