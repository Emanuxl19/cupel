"""Layer 3 (L3) exact rational & interval-arithmetic certifier for CUPEL.

Zero external dependencies (pure Python 3.11+ stdlib: ``fractions``, ``math``,
``ast``, ``json``, ``re``). Certifies and repairs geometric constructions from
continuous-score evaluators with outward-rounded IEEE-754 bounds, bounded AST
resource consumption, and zero execution of untrusted notebook/candidate code.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeGuard

NumericLike = Fraction | int | float | str

_MAX_AST_LIST_LEN = 50_000
_MAX_AST_TOTAL_ELEMENTS = 100_000
_MAX_AST_DEPTH = 32
_MAX_CERTIFY_ITEMS = 5_000
_MAX_LITERAL_CHARS = 128
_MAX_ABS_EXPONENT = 400
_MAX_RATIONAL_BITS = 8_192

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
    if not math.isfinite(f):
        return f
    while math.isfinite(f) and Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def fraction_to_float_hi(q: Fraction) -> float:
    """Return the least IEEE-754 float64 ``f`` such that ``Fraction(f) >= q``."""
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q > 0 else math.nextafter(-math.inf, 0.0)
    if not math.isfinite(f):
        return f
    while math.isfinite(f) and Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


_MAX_FINITE_FLOAT = math.nextafter(math.inf, 0.0)


def _safe_approx_float(q: Fraction) -> float:
    """Convert ``Fraction`` to a finite float64 (clamped to ±DBL_MAX) for JSON-safe reporting."""
    try:
        f = float(q)
    except OverflowError:
        return -_MAX_FINITE_FLOAT if q < 0 else _MAX_FINITE_FLOAT
    if math.isinf(f):
        return -_MAX_FINITE_FLOAT if f < 0 else _MAX_FINITE_FLOAT
    return f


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
        if not math.isfinite(orig_abs):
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
    if exp_match:
        try:
            exp_val = int(exp_match.group(1))
        except ValueError:
            return None
        if abs(exp_val) > _MAX_ABS_EXPONENT:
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


def _exact_circle_violations(
    centers: list[tuple[Fraction, Fraction]],
    radii: list[Fraction],
    width: Fraction,
    height: Fraction,
) -> list[Violation]:
    violations: list[Violation] = []
    n = len(radii)

    for i, ((x, y), r) in enumerate(zip(centers, radii, strict=True)):
        if r < 0:
            excess = -r
            approx_neg = _safe_approx_float(excess)
            violations.append(
                Violation(
                    kind="negative_radius",
                    indices=(i,),
                    magnitude_approx=approx_neg,
                    exact_excess=str(excess),
                    detail=f"Circle {i} has negative radius {_safe_approx_float(r):.6e}.",
                )
            )
            continue

        sides = (
            ("left", r - x),
            ("bottom", r - y),
            ("right", x + r - width),
            ("top", y + r - height),
        )
        for side_name, excess in sides:
            if excess > 0:
                approx_exc = _safe_approx_float(excess)
                violations.append(
                    Violation(
                        kind="boundary_violation",
                        indices=(i,),
                        magnitude_approx=approx_exc,
                        exact_excess=str(excess),
                        detail=f"Circle {i} protrudes past {side_name} boundary by ~{approx_exc:.3e}.",
                    )
                )

    for i in range(n):
        xi, yi = centers[i]
        ri = radii[i]
        if ri < 0:
            continue
        for j in range(i + 1, n):
            rj = radii[j]
            if rj < 0:
                continue
            dx = xi - centers[j][0]
            dy = yi - centers[j][1]
            dist_sq = dx * dx + dy * dy
            rad_sum = ri + rj
            rad_sum_sq = rad_sum * rad_sum
            if rad_sum_sq > dist_sq:
                sq_excess = rad_sum_sq - dist_sq
                dist_iv = sqrt_interval(dist_sq, precision_bits=128)
                linear_excess = rad_sum - dist_iv.hi
                approx = _safe_approx_float(max(Fraction(0), linear_excess))
                if approx == 0.0:
                    approx = _safe_approx_float(rad_sum - dist_iv.lo)
                sq_approx = _safe_approx_float(sq_excess)
                violations.append(
                    Violation(
                        kind="circle_overlap",
                        indices=(i, j),
                        magnitude_approx=approx,
                        exact_excess=str(sq_excess),
                        detail=(
                            f"Circles ({i}, {j}) overlap: (r_i+r_j)^2 - d^2 = {sq_approx:.3e} "
                            f"(linear overlap ~{approx:.3e})."
                        ),
                    )
                )

    return violations


def _repair_circle_packing(
    centers: list[tuple[Fraction, Fraction]],
    radii: list[Fraction],
    width: Fraction,
    height: Fraction,
) -> tuple[list[Fraction], tuple[int, ...]]:
    """Compute a provably feasible shrunken radius vector in a single monotone pass."""
    repaired = list(radii)
    n = len(repaired)

    # Step 1: clamp negative radii and box boundary protrusions
    for i, (x, y) in enumerate(centers):
        max_r = min(x, width - x, y, height - y)
        repaired[i] = max(Fraction(0), min(repaired[i], max_r))

    # Step 2: single monotone pass eliminates all pairwise overlaps because radii only decrease
    for i in range(n):
        xi, yi = centers[i]
        for j in range(i + 1, n):
            dx = xi - centers[j][0]
            dy = yi - centers[j][1]
            dist_sq = dx * dx + dy * dy
            rad_sum = repaired[i] + repaired[j]
            if rad_sum * rad_sum > dist_sq:
                dist_lo = sqrt_interval(dist_sq, precision_bits=128).lo
                deficit = rad_sum - dist_lo
                if deficit > 0:
                    half = deficit / 2
                    take_i = min(repaired[i], half)
                    rem = deficit - take_i
                    take_j = min(repaired[j], rem)
                    rem2 = rem - take_j
                    if rem2 > 0:
                        extra_i = min(repaired[i] - take_i, rem2)
                        take_i += extra_i
                    repaired[i] -= take_i
                    repaired[j] -= take_j

    adjusted = tuple(i for i in range(n) if repaired[i] != radii[i])
    return repaired, adjusted


def certify_circle_packing(
    target_id: str,
    centers: Sequence[Sequence[NumericLike]],
    radii: Sequence[NumericLike],
    *,
    width: NumericLike = Fraction(1),
    height: NumericLike = Fraction(1),
    repair: bool = False,
) -> CertificationResult:
    """Certify circle packing inside ``[0, width] x [0, height]`` in exact rational arithmetic."""
    if len(centers) != len(radii):
        raise ValueError(f"Mismatched lengths: {len(centers)} centers vs {len(radii)} radii")

    w_frac = _to_exact_fraction(width)
    h_frac = _to_exact_fraction(height)
    if w_frac is None or h_frac is None or w_frac <= 0 or h_frac <= 0:
        kind = "non_finite" if (w_frac is None or h_frac is None) else "invalid_container"
        return CertificationResult(
            target_id=target_id,
            problem_type="circle_packing",
            num_items=len(radii),
            certified_valid=False,
            score_lower_bound=0.0,
            score_upper_bound=0.0,
            violations=(
                Violation(
                    kind=kind,
                    indices=(),
                    magnitude_approx=0.0,
                    exact_excess="0",
                    detail="Container width/height must be finite positive numbers.",
                ),
            ),
        )

    exact_centers: list[tuple[Fraction, Fraction]] = []
    exact_radii: list[Fraction] = []
    non_finite_violations: list[Violation] = []

    for i, (pt, r_raw) in enumerate(zip(centers, radii, strict=True)):
        if len(pt) != 2:
            raise ValueError(f"Center {i} must have 2 coordinates, got {len(pt)}")
        x_f = _to_exact_fraction(pt[0])
        y_f = _to_exact_fraction(pt[1])
        r_f = _to_exact_fraction(r_raw)
        if x_f is None or y_f is None or r_f is None:
            non_finite_violations.append(
                Violation(
                    kind="non_finite",
                    indices=(i,),
                    magnitude_approx=0.0,
                    exact_excess="NaN/inf",
                    detail=f"Circle {i} contains non-finite or out-of-range coordinate/radius.",
                )
            )
        else:
            exact_centers.append((x_f, y_f))
            exact_radii.append(r_f)

    if non_finite_violations:
        return CertificationResult(
            target_id=target_id,
            problem_type="circle_packing",
            num_items=len(radii),
            certified_valid=False,
            score_lower_bound=0.0,
            score_upper_bound=0.0,
            violations=tuple(non_finite_violations),
        )

    violations = _exact_circle_violations(exact_centers, exact_radii, w_frac, h_frac)
    total_sum = sum(exact_radii, Fraction(0))
    score_lo = fraction_to_float_lo(total_sum)
    score_hi = fraction_to_float_hi(total_sum)

    repair_report: RepairReport | None = None
    if repair and violations:
        repaired_radii, adjusted_indices = _repair_circle_packing(
            exact_centers,
            exact_radii,
            w_frac,
            h_frac,
        )
        rem_violations = _exact_circle_violations(exact_centers, repaired_radii, w_frac, h_frac)
        repaired_sum = sum(repaired_radii, Fraction(0))
        repaired_lo = fraction_to_float_lo(repaired_sum)
        repair_report = RepairReport(
            repaired_valid=len(rem_violations) == 0,
            original_score=_safe_approx_float(total_sum),
            repaired_score=repaired_lo,
            score_delta=_safe_approx_float(repaired_sum - total_sum),
            adjusted_indices=adjusted_indices,
            remaining_violations=len(rem_violations),
            max_adjustment_ulps=_compute_max_adjustment_ulps(exact_radii, repaired_radii),
        )

    return CertificationResult(
        target_id=target_id,
        problem_type="circle_packing",
        num_items=len(exact_radii),
        certified_valid=len(violations) == 0,
        score_lower_bound=score_lo,
        score_upper_bound=score_hi,
        violations=tuple(violations),
        repair=repair_report,
        metadata={
            "width": str(w_frac),
            "height": str(h_frac),
            "perimeter": str(2 * (w_frac + h_frac)),
            "exact_score": str(total_sum),
        },
    )


def certify_squares_in_square(
    target_id: str,
    centers: Sequence[Sequence[NumericLike]],
    sides: Sequence[NumericLike],
    *,
    container_side: NumericLike = Fraction(1),
) -> CertificationResult:
    """Certify axis-aligned squares inside ``[0, L]^2`` in exact rational arithmetic."""
    if len(centers) != len(sides):
        raise ValueError(f"Mismatched lengths: {len(centers)} centers vs {len(sides)} sides")

    side_l = _to_exact_fraction(container_side)
    if side_l is None or side_l <= 0:
        kind = "non_finite" if side_l is None else "invalid_container"
        return CertificationResult(
            target_id=target_id,
            problem_type="squares_in_square",
            num_items=len(sides),
            certified_valid=False,
            score_lower_bound=0.0,
            score_upper_bound=0.0,
            violations=(
                Violation(
                    kind=kind,
                    indices=(),
                    magnitude_approx=0.0,
                    exact_excess="0",
                    detail="container_side must be a finite positive number.",
                ),
            ),
        )

    exact_centers: list[tuple[Fraction, Fraction]] = []
    exact_sides: list[Fraction] = []
    violations: list[Violation] = []

    for i, (pt, s_raw) in enumerate(zip(centers, sides, strict=True)):
        if len(pt) != 2:
            raise ValueError(f"Square center {i} must have 2 coordinates")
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
                    detail=f"Square {i} has non-finite or out-of-range coordinate/side.",
                )
            )
            continue
        exact_centers.append((x_f, y_f))
        exact_sides.append(s_f)

    if violations:
        return CertificationResult(
            target_id=target_id,
            problem_type="squares_in_square",
            num_items=len(sides),
            certified_valid=False,
            score_lower_bound=0.0,
            score_upper_bound=0.0,
            violations=tuple(violations),
        )

    positive_area = sum((s * s for s in exact_sides if s > 0), Fraction(0))
    container_area = side_l * side_l
    if positive_area > container_area:
        excess = positive_area - container_area
        violations.append(
            Violation(
                kind="area_exceeds_container",
                indices=tuple(i for i, s in enumerate(exact_sides) if s > 0),
                magnitude_approx=_safe_approx_float(excess),
                exact_excess=str(excess),
                detail=f"Sum of positive square areas ({positive_area}) exceeds container area ({container_area}) by {excess}.",
            )
        )

    half = Fraction(1, 2)
    for i, ((x, y), s) in enumerate(zip(exact_centers, exact_sides, strict=True)):
        if s < 0:
            violations.append(
                Violation(
                    kind="negative_side",
                    indices=(i,),
                    magnitude_approx=_safe_approx_float(-s),
                    exact_excess=str(-s),
                    detail=f"Square {i} has negative side {s}.",
                )
            )
            continue
        hs = s * half
        for side_name, excess in (
            ("left", hs - x),
            ("bottom", hs - y),
            ("right", x + hs - side_l),
            ("top", y + hs - side_l),
        ):
            if excess > 0:
                approx_exc = _safe_approx_float(excess)
                violations.append(
                    Violation(
                        kind="boundary_violation",
                        indices=(i,),
                        magnitude_approx=approx_exc,
                        exact_excess=str(excess),
                        detail=f"Square {i} protrudes past {side_name} boundary by {excess} (~{approx_exc:.4g}).",
                    )
                )

    n = len(exact_sides)
    for i in range(n):
        xi, yi = exact_centers[i]
        si = exact_sides[i]
        if si <= 0:
            continue
        for j in range(i + 1, n):
            xj, yj = exact_centers[j]
            sj = exact_sides[j]
            if sj <= 0:
                continue
            min_sep = (si + sj) * half
            dx = abs(xi - xj)
            dy = abs(yi - yj)
            if dx < min_sep and dy < min_sep:
                overlap_x = min(si, sj, min_sep - dx)
                overlap_y = min(si, sj, min_sep - dy)
                overlap_area = overlap_x * overlap_y
                violations.append(
                    Violation(
                        kind="square_overlap",
                        indices=(i, j),
                        magnitude_approx=_safe_approx_float(min(overlap_x, overlap_y)),
                        exact_excess=str(overlap_area),
                        detail=(
                            f"Squares ({i}, {j}) overlap by dx={overlap_x}, dy={overlap_y} "
                            f"(overlap area {overlap_area})."
                        ),
                    )
                )

    exact_score = sum(exact_sides, Fraction(0))
    return CertificationResult(
        target_id=target_id,
        problem_type="squares_in_square",
        num_items=n,
        certified_valid=len(violations) == 0,
        score_lower_bound=fraction_to_float_lo(exact_score),
        score_upper_bound=fraction_to_float_hi(exact_score),
        violations=tuple(violations),
        metadata={
            "total_area_exact": str(positive_area),
            "container_area_exact": str(container_area),
            "exact_score": str(exact_score),
        },
    )


def certify_tammes_sphere(
    target_id: str,
    points: Sequence[Sequence[NumericLike]],
    *,
    norm_tolerance: Fraction = Fraction(1, 10**12),
) -> CertificationResult:
    """Certify points on the unit sphere ``S^2`` and rigorously bound spherical min-distance.

    Accounts for radial norm deviations ``| ||p_i|| - 1 |`` via triangle inequality:
    ``||p_i/||p_i|| - p_j/||p_j|||| in [||p_i - p_j|| - e_i - e_j, ||p_i - p_j|| + e_i + e_j]``
    clamped to ``[0, 2]``, with outward IEEE-754 float64 rounding.
    """
    exact_pts: list[tuple[Fraction, Fraction, Fraction]] = []
    violations: list[Violation] = []

    for i, pt in enumerate(points):
        if len(pt) != 3:
            raise ValueError(f"Sphere point {i} must have 3 coordinates, got {len(pt)}")
        xf = _to_exact_fraction(pt[0])
        yf = _to_exact_fraction(pt[1])
        zf = _to_exact_fraction(pt[2])
        if xf is None or yf is None or zf is None:
            violations.append(
                Violation(
                    kind="non_finite",
                    indices=(i,),
                    magnitude_approx=0.0,
                    exact_excess="NaN/inf",
                    detail=f"Point {i} has non-finite or out-of-range coordinate.",
                )
            )
            continue
        exact_pts.append((xf, yf, zf))

    if violations or len(exact_pts) < 2:
        if not violations and len(exact_pts) < 2:
            violations.append(
                Violation(
                    kind="insufficient_points",
                    indices=(),
                    magnitude_approx=0.0,
                    exact_excess="0",
                    detail="Tammes certification requires at least 2 points.",
                )
            )
        return CertificationResult(
            target_id=target_id,
            problem_type="tammes_sphere",
            num_items=len(points),
            certified_valid=False,
            score_lower_bound=0.0,
            score_upper_bound=0.0,
            violations=tuple(violations),
        )

    max_norm_err = Fraction(0)
    radial_err_hi: list[Fraction] = []
    for i, (x, y, z) in enumerate(exact_pts):
        norm_sq = x * x + y * y + z * z
        err = abs(norm_sq - 1)
        if err > max_norm_err:
            max_norm_err = err
        if err > norm_tolerance:
            approx_err = _safe_approx_float(err)
            violations.append(
                Violation(
                    kind="sphere_norm_violation",
                    indices=(i,),
                    magnitude_approx=approx_err,
                    exact_excess=str(err),
                    detail=f"Point {i} has |norm^2 - 1| = {approx_err:.3e} > tolerance {_safe_approx_float(norm_tolerance):.3e}.",
                )
            )
        norm_iv = sqrt_interval(norm_sq, precision_bits=128)
        # Upper bound on | ||p_i|| - 1 |
        rad_err = max(abs(norm_iv.lo - 1), abs(norm_iv.hi - 1))
        radial_err_hi.append(rad_err)

    min_proj_lo: Fraction | None = None
    min_proj_hi: Fraction | None = None
    min_pair = (0, 1)
    n = len(exact_pts)

    for i in range(n):
        xi, yi, zi = exact_pts[i]
        ei = radial_err_hi[i]
        for j in range(i + 1, n):
            dx = xi - exact_pts[j][0]
            dy = yi - exact_pts[j][1]
            dz = zi - exact_pts[j][2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 == 0:
                violations.append(
                    Violation(
                        kind="duplicate_points",
                        indices=(i, j),
                        magnitude_approx=0.0,
                        exact_excess="0",
                        detail=f"Points ({i}, {j}) are identical (distance = 0).",
                    )
                )
            d_iv = sqrt_interval(d2, precision_bits=128)
            ej = radial_err_hi[j]
            proj_lo = max(Fraction(0), d_iv.lo - ei - ej)
            proj_hi = min(Fraction(2), d_iv.hi + ei + ej)
            if min_proj_lo is None or proj_lo < min_proj_lo:
                min_proj_lo = proj_lo
                min_pair = (i, j)
            if min_proj_hi is None or proj_hi < min_proj_hi:
                min_proj_hi = proj_hi

    assert min_proj_lo is not None and min_proj_hi is not None
    # Ensure lo <= hi even across different minimizing pairs
    if min_proj_lo > min_proj_hi:
        min_proj_lo = min_proj_hi

    return CertificationResult(
        target_id=target_id,
        problem_type="tammes_sphere",
        num_items=n,
        certified_valid=len(violations) == 0,
        score_lower_bound=fraction_to_float_lo(min_proj_lo),
        score_upper_bound=fraction_to_float_hi(min_proj_hi),
        violations=tuple(violations),
        metadata={
            "max_norm_sq_error": _safe_approx_float(max_norm_err),
            "min_pair": list(min_pair),
            "norm_tolerance": _safe_approx_float(norm_tolerance),
        },
    )


# ---------------------------------------------------------------------------
# Safe, O(N), resource-bounded AST literal extractor (NEVER executes code)
# ---------------------------------------------------------------------------


def _extract_single_line_lexeme(line_bytes: list[bytes], node: ast.AST) -> str | None:
    lineno = getattr(node, "lineno", None)
    end_lineno = getattr(node, "end_lineno", None)
    col = getattr(node, "col_offset", None)
    end_col = getattr(node, "end_col_offset", None)
    if (
        lineno is None
        or end_lineno is None
        or col is None
        or end_col is None
        or lineno != end_lineno
        or lineno < 1
        or lineno > len(line_bytes)
    ):
        return None
    raw_line = line_bytes[lineno - 1]
    if col < 0 or end_col > len(raw_line) or end_col <= col:
        return None
    try:
        return raw_line[col:end_col].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _count_elements(val: Any, cap: int) -> int:
    """Count total leaf elements in a nested structure, stopping early above ``cap``."""
    if isinstance(val, list):
        total = 1
        for item in val:
            total += _count_elements(item, cap - total)
            if total > cap:
                return total
        return total
    if isinstance(val, dict):
        total = 1
        for k, v in val.items():
            total += _count_elements(k, cap - total) + _count_elements(v, cap - total)
            if total > cap:
                return total
        return total
    return 1


def _eval_safe_ast(
    node: ast.AST,
    line_bytes: list[bytes],
    budget: list[int],
    depth: int = 0,
) -> Any:
    """Safely evaluate bounded constant numeric/list/dict AST nodes without ``eval``."""
    if depth > _MAX_AST_DEPTH or budget[0] <= 0:
        return None
    budget[0] -= 1

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            if node.value.bit_length() > _MAX_RATIONAL_BITS:
                return None
            return Fraction(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                return None
            raw_seg = _extract_single_line_lexeme(line_bytes, node)
            if raw_seg is not None:
                return _safe_fraction_from_str(raw_seg)
            return _safe_fraction_from_str(str(node.value))
        if isinstance(node.value, str):
            return node.value
        return None

    if isinstance(node, ast.UnaryOp):
        inner = _eval_safe_ast(node.operand, line_bytes, budget, depth + 1)
        if isinstance(inner, Fraction):
            if isinstance(node.op, ast.USub):
                return -inner
            if isinstance(node.op, ast.UAdd):
                return inner
        return None

    if isinstance(node, ast.BinOp):
        left = _eval_safe_ast(node.left, line_bytes, budget, depth + 1)
        right = _eval_safe_ast(node.right, line_bytes, budget, depth + 1)
        if isinstance(left, Fraction) and isinstance(right, Fraction):
            res: Fraction | None = None
            if isinstance(node.op, ast.Add):
                res = left + right
            elif isinstance(node.op, ast.Sub):
                res = left - right
            elif isinstance(node.op, ast.Mult):
                res = left * right
            elif isinstance(node.op, ast.Div) and right != 0:
                res = left / right
            if res is not None and _rational_within_bounds(res):
                return res
            return None
        if isinstance(node.op, ast.Mult):
            if isinstance(left, list) and isinstance(right, Fraction) and right.denominator == 1:
                k = int(right)
                if k >= 0 and len(left) * k <= _MAX_AST_LIST_LEN:
                    weight = _count_elements(left, _MAX_AST_TOTAL_ELEMENTS)
                    if weight * k <= budget[0]:
                        budget[0] -= weight * max(0, k - 1)
                        return left * k
            if isinstance(right, list) and isinstance(left, Fraction) and left.denominator == 1:
                k = int(left)
                if k >= 0 and len(right) * k <= _MAX_AST_LIST_LEN:
                    weight = _count_elements(right, _MAX_AST_TOTAL_ELEMENTS)
                    if weight * k <= budget[0]:
                        budget[0] -= weight * max(0, k - 1)
                        return right * k
        if (
            isinstance(node.op, ast.Add)
            and isinstance(left, list)
            and isinstance(right, list)
            and len(left) + len(right) <= _MAX_AST_LIST_LEN
        ):
            return left + right
        return None

    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > _MAX_AST_LIST_LEN or len(node.elts) > budget[0]:
            return None
        out = []
        for elem in node.elts:
            val = _eval_safe_ast(elem, line_bytes, budget, depth + 1)
            if val is None:
                return None
            out.append(val)
        return out

    if isinstance(node, ast.Dict):
        if len(node.keys) > _MAX_AST_LIST_LEN or len(node.keys) > budget[0]:
            return None
        out_dict: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                return None
            kv = _eval_safe_ast(k_node, line_bytes, budget, depth + 1)
            if not isinstance(kv, (Fraction, str)):
                return None
            vv = _eval_safe_ast(v_node, line_bytes, budget, depth + 1)
            if vv is None:
                return None
            out_dict[kv] = vv
        return out_dict

    if isinstance(node, ast.Call):
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name in ("array", "asarray", "float64", "float32", "float") and node.args:
            return _eval_safe_ast(node.args[0], line_bytes, budget, depth + 1)
        return None

    return None


def _is_relevant_top_var(name: str) -> bool:
    low = name.lower()
    return name.startswith(("centers_", "radii_", "width_", "height_")) or "tammes" in low


def _extract_notebook_assignments(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return ``(top_level_assigns, func_local_assigns)`` extracted via bounded pure AST."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}, {}

    if not isinstance(nb, dict):
        return {}, {}
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return {}, {}

    top_assigns: dict[str, Any] = {}
    func_assigns: dict[str, dict[str, Any]] = {}

    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        raw_src = cell.get("source", [])
        if isinstance(raw_src, str):
            lines = raw_src.splitlines()
        elif isinstance(raw_src, list):
            lines = [s.rstrip("\r\n") for s in raw_src if isinstance(s, str)]
        else:
            continue

        cleaned = "\n".join(f"# {ln}" if ln.lstrip().startswith(("%", "!")) else ln for ln in lines)
        try:
            tree = ast.parse(cleaned)
        except (SyntaxError, RecursionError, ValueError):
            continue

        line_bytes = [ln.encode("utf-8") for ln in cleaned.split("\n")]

        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                var_name = stmt.targets[0].id
                if not _is_relevant_top_var(var_name):
                    continue
                budget = [_MAX_AST_TOTAL_ELEMENTS]
                val = _eval_safe_ast(stmt.value, line_bytes, budget)
                if val is not None:
                    top_assigns[var_name] = val
            elif isinstance(stmt, ast.FunctionDef) and "square" in stmt.name.lower():
                locals_map: dict[str, Any] = {}
                for sub in stmt.body:
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id in ("centers", "sides")
                    ):
                        budget = [_MAX_AST_TOTAL_ELEMENTS]
                        val = _eval_safe_ast(sub.value, line_bytes, budget)
                        if val is not None:
                            locals_map[sub.targets[0].id] = val
                if locals_map:
                    func_assigns[stmt.name] = locals_map

    return top_assigns, func_assigns


def _is_point_list(value: Any, dim: int) -> TypeGuard[list[list[Fraction]]]:
    return (
        isinstance(value, list)
        and 0 < len(value) <= _MAX_CERTIFY_ITEMS
        and all(
            isinstance(pt, list) and len(pt) == dim and all(isinstance(c, Fraction) for c in pt)
            for pt in value
        )
    )


def _is_scalar_list(value: Any) -> TypeGuard[list[Fraction]]:
    return (
        isinstance(value, list)
        and 0 < len(value) <= _MAX_CERTIFY_ITEMS
        and all(isinstance(x, Fraction) for x in value)
    )


def audit_tao_notebook(path: Path) -> list[CertificationResult]:
    """Safely extract and certify geometric constructions from a Jupyter notebook."""
    top_assigns, func_assigns = _extract_notebook_assignments(path)
    results: list[CertificationResult] = []
    stem = path.stem

    # 1. Circle packings: centers_<suffix>, radii_<suffix> (+ optional width_<suffix>, height_<suffix>)
    for name, centers in sorted(top_assigns.items()):
        if not name.startswith("centers_"):
            continue
        suffix = name[len("centers_") :]
        radii = top_assigns.get(f"radii_{suffix}")
        if _is_point_list(centers, 2) and _is_scalar_list(radii) and len(centers) == len(radii):
            w = top_assigns.get(f"width_{suffix}", Fraction(1))
            h = top_assigns.get(f"height_{suffix}", Fraction(1))
            if not isinstance(w, Fraction):
                w = Fraction(1)
            if not isinstance(h, Fraction):
                h = Fraction(1)
            results.append(
                certify_circle_packing(
                    f"{stem}:circles_{suffix}",
                    centers,
                    radii,
                    width=w,
                    height=h,
                    repair=True,
                )
            )

    # 2. Squares in square inside functions (e.g., evolved_squares_layout_10)
    for fn_name, locals_map in sorted(func_assigns.items()):
        centers = locals_map.get("centers")
        sides = locals_map.get("sides")
        if _is_point_list(centers, 2) and _is_scalar_list(sides) and len(centers) == len(sides):
            results.append(certify_squares_in_square(f"{stem}:{fn_name}", centers, sides))

    # 3. Tammes sphere results dict (e.g., tammes_results = {3: [...], 7: [...], ...})
    for name, val in sorted(top_assigns.items()):
        if "tammes" not in name.lower() or not isinstance(val, dict):
            continue
        for k, pts in sorted(
            val.items(),
            key=lambda kv: int(kv[0]) if isinstance(kv[0], Fraction) else 0,
        ):
            if _is_point_list(pts, 3):
                label = str(int(k)) if isinstance(k, Fraction) and k.denominator == 1 else str(k)
                results.append(certify_tammes_sphere(f"{stem}:tammes_n{label}", pts))

    return results


def audit_tao_path(path: Path) -> list[CertificationResult]:
    """Certify a single ``.ipynb`` file or all ``TA-*.ipynb`` notebooks inside a directory."""
    if path.is_file():
        return audit_tao_notebook(path)
    if path.is_dir():
        all_results: list[CertificationResult] = []
        for nb_path in sorted(path.glob("TA-*.ipynb")):
            all_results.extend(audit_tao_notebook(nb_path))
        return all_results
    raise FileNotFoundError(f"Certification target not found: {path}")


# Spec-aligned alias
audit_tao_directory = audit_tao_path
