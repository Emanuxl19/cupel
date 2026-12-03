"""Exact interval-arithmetic Tammes unit-sphere packing certifier backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from cupel.certifiers.artifacts import (
    GEOMETRIC_MAX_ITEMS,
    CertificationContext,
    extract_3d_points,
    no_params_error,
    require_no_params,
)
from cupel.certifiers.interval import (
    CertificationResult,
    NumericLike,
    Violation,
    _invalid_cert_result,
    _rational_within_bounds,
    _safe_approx_float,
    _to_exact_fraction,
    _validate_point_sequence,
    fraction_to_float_hi,
    fraction_to_float_lo,
    sqrt_interval,
)


def _compute_tammes_pair_bounds(
    exact_pts: list[tuple[Fraction, Fraction, Fraction]],
    radial_err_hi: list[Fraction],
    violations: list[Violation],
) -> tuple[Fraction, Fraction, tuple[int, int]]:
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
                        "duplicate_points",
                        (i, j),
                        0.0,
                        "0",
                        f"Points ({i}, {j}) are identical (distance = 0).",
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
    assert min_proj_lo <= min_proj_hi
    return min_proj_lo, min_proj_hi, min_pair


def certify_tammes_sphere(
    target_id: str,
    points: Sequence[Sequence[NumericLike]],
    *,
    norm_tolerance: Fraction = Fraction(1, 10**12),
) -> CertificationResult:
    """Certify points on the unit sphere ``S^2`` and rigorously bound spherical min-distance."""
    if (
        not isinstance(norm_tolerance, Fraction)
        or norm_tolerance < 0
        or not _rational_within_bounds(norm_tolerance)
    ):
        raise ValueError(f"norm_tolerance must be a non-negative bounded Fraction, got {norm_tolerance!r}")
    exact_pts: list[tuple[Fraction, Fraction, Fraction]] = []
    violations: list[Violation] = []

    for i, pt in enumerate(points):
        if len(pt) != 3:
            raise ValueError(f"Sphere point {i} must have 3 coordinates, got {len(pt)}")
        xf, yf, zf = _to_exact_fraction(pt[0]), _to_exact_fraction(pt[1]), _to_exact_fraction(pt[2])
        if xf is None or yf is None or zf is None:
            violations.append(
                Violation(
                    "non_finite",
                    (i,),
                    0.0,
                    "NaN/inf",
                    f"Point {i} has non-finite or out-of-range coordinate.",
                )
            )
            continue
        exact_pts.append((xf, yf, zf))

    if violations or len(exact_pts) < 2:
        if not violations:
            violations.append(
                Violation(
                    "insufficient_points", (), 0.0, "0", "Tammes certification requires at least 2 points."
                )
            )
        return _invalid_cert_result(target_id, "tammes_sphere", len(points), tuple(violations))

    max_norm_err = Fraction(0)
    radial_err_hi: list[Fraction] = []
    for i, (x, y, z) in enumerate(exact_pts):
        norm_sq = x * x + y * y + z * z
        err = abs(norm_sq - 1)
        max_norm_err = max(max_norm_err, err)
        if err > norm_tolerance:
            approx_err = _safe_approx_float(err)
            violations.append(
                Violation(
                    "sphere_norm_violation",
                    (i,),
                    approx_err,
                    str(err),
                    f"Point {i} has |norm^2 - 1| = {approx_err:.3e} > tolerance {_safe_approx_float(norm_tolerance):.3e}.",
                )
            )
        norm_iv = sqrt_interval(norm_sq, precision_bits=128)
        radial_err_hi.append(max(abs(norm_iv.lo - 1), abs(norm_iv.hi - 1)))

    min_proj_lo, min_proj_hi, min_pair = _compute_tammes_pair_bounds(exact_pts, radial_err_hi, violations)
    return CertificationResult(
        target_id=target_id,
        problem_type="tammes_sphere",
        num_items=len(exact_pts),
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


@dataclass(frozen=True)
class TammesSphereBackend:
    """``CertificateBackend`` implementation for Tammes spherical point configurations."""

    backend_id: str = "interval_tammes_v1"
    problem_type: str = "tammes_sphere"
    requires_zero_tolerance: bool = False
    supports_repair: bool = False
    min_items: int = 2
    max_items: int = GEOMETRIC_MAX_ITEMS
    objectives: tuple[str, ...] = ("maximize", "minimize")

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        return no_params_error(self.backend_id, params)

    def certify(self, target_id: str, payload: Any, **options: Any) -> CertificationResult:
        if not isinstance(payload, dict) or "points" not in payload:
            raise ValueError("TammesSphereBackend payload must be a dict with 'points'")
        points = _validate_point_sequence(payload["points"], "points")
        return certify_tammes_sphere(
            target_id,
            points,
            norm_tolerance=options.get("norm_tolerance", Fraction(1, 10**12)),
        )

    def certify_artifact(self, target_id: str, output: Any, ctx: CertificationContext) -> CertificationResult:
        require_no_params(self.backend_id, ctx.params)
        points = extract_3d_points(output, expected_items=ctx.expected_items, max_items=self.max_items)
        return certify_tammes_sphere(target_id, points, norm_tolerance=ctx.norm_tolerance)
