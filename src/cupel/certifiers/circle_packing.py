"""Exact rational circle packing certifier & monotone ULP-bounded repair backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from cupel.certifiers.artifacts import (
    GEOMETRIC_MAX_ITEMS,
    CertificationContext,
    extract_2d_and_scalar,
    no_params_error,
    require_no_params,
)
from cupel.certifiers.interval import (
    CertificationResult,
    NumericLike,
    RepairReport,
    Violation,
    _compute_max_adjustment_ulps,
    _convert_2d_exact_pairs,
    _invalid_cert_result,
    _safe_approx_float,
    _to_exact_fraction,
    _validate_point_sequence,
    _validate_scalar_sequence,
    fraction_to_float_hi,
    fraction_to_float_lo,
    sqrt_interval,
)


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


def _shrink_pair_deficit(ri: Fraction, rj: Fraction, deficit: Fraction) -> tuple[Fraction, Fraction]:
    """Shrink two non-negative radii by ``deficit > 0`` while keeping both >= 0."""
    half = deficit / 2
    take_i = min(ri, half)
    rem = deficit - take_i
    take_j = min(rj, rem)
    rem2 = rem - take_j
    if rem2 > 0:
        take_i += min(ri - take_i, rem2)
    return ri - take_i, rj - take_j


def _repair_circle_packing(
    centers: list[tuple[Fraction, Fraction]],
    radii: list[Fraction],
    width: Fraction,
    height: Fraction,
) -> tuple[list[Fraction], tuple[int, ...]]:
    """Compute a provably feasible shrunken radius vector in a single monotone pass."""
    repaired = list(radii)
    n = len(repaired)

    for i, (x, y) in enumerate(centers):
        max_r = min(x, width - x, y, height - y)
        repaired[i] = max(Fraction(0), min(repaired[i], max_r))

    for i in range(n):
        xi, yi = centers[i]
        for j in range(i + 1, n):
            dx = xi - centers[j][0]
            dy = yi - centers[j][1]
            dist_sq = dx * dx + dy * dy
            rad_sum = repaired[i] + repaired[j]
            if rad_sum * rad_sum > dist_sq:
                dist_lo = sqrt_interval(dist_sq, precision_bits=128).lo
                repaired[i], repaired[j] = _shrink_pair_deficit(repaired[i], repaired[j], rad_sum - dist_lo)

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
        return _invalid_cert_result(
            target_id,
            "circle_packing",
            len(radii),
            (Violation(kind, (), 0.0, "0", "Container width/height must be finite positive numbers."),),
        )

    exact_centers, exact_radii, non_finite = _convert_2d_exact_pairs(centers, radii, "Circle")
    if non_finite:
        return _invalid_cert_result(target_id, "circle_packing", len(radii), tuple(non_finite))

    violations = _exact_circle_violations(exact_centers, exact_radii, w_frac, h_frac)
    total_sum = sum(exact_radii, Fraction(0))
    repair_report: RepairReport | None = None
    if repair and violations:
        repaired_radii, adjusted_indices = _repair_circle_packing(exact_centers, exact_radii, w_frac, h_frac)
        rem_violations = _exact_circle_violations(exact_centers, repaired_radii, w_frac, h_frac)
        repaired_sum = sum(repaired_radii, Fraction(0))
        repair_report = RepairReport(
            repaired_valid=len(rem_violations) == 0,
            original_score=_safe_approx_float(total_sum),
            repaired_score=fraction_to_float_lo(repaired_sum),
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
        score_lower_bound=fraction_to_float_lo(total_sum),
        score_upper_bound=fraction_to_float_hi(total_sum),
        violations=tuple(violations),
        repair=repair_report,
        metadata={
            "width": str(w_frac),
            "height": str(h_frac),
            "perimeter": str(2 * (w_frac + h_frac)),
            "exact_score": str(total_sum),
        },
    )


@dataclass(frozen=True)
class CirclePackingBackend:
    """``CertificateBackend`` implementation for exact 2D circle packing."""

    backend_id: str = "interval_packing_v1"
    problem_type: str = "circle_packing"
    requires_zero_tolerance: bool = True
    supports_repair: bool = True
    min_items: int = 1
    max_items: int = GEOMETRIC_MAX_ITEMS
    objectives: tuple[str, ...] = ("maximize", "minimize")

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        return no_params_error(self.backend_id, params)

    def certify(self, target_id: str, payload: Any, **options: Any) -> CertificationResult:
        if not isinstance(payload, dict) or "centers" not in payload or "radii" not in payload:
            raise ValueError("CirclePackingBackend payload must be a dict with 'centers' and 'radii'")
        centers = _validate_point_sequence(payload["centers"], "centers")
        radii = _validate_scalar_sequence(payload["radii"], "radii")
        repair = options.get("repair", False)
        if not isinstance(repair, bool):
            raise ValueError("CirclePackingBackend 'repair' option must be a bool")
        return certify_circle_packing(
            target_id,
            centers,
            radii,
            width=options.get("width", Fraction(1)),
            height=options.get("height", Fraction(1)),
            repair=repair,
        )

    def certify_artifact(self, target_id: str, output: Any, ctx: CertificationContext) -> CertificationResult:
        require_no_params(self.backend_id, ctx.params)
        centers, radii = extract_2d_and_scalar(
            output, "radii", expected_items=ctx.expected_items, max_items=self.max_items
        )
        return certify_circle_packing(
            target_id, centers, radii, width=ctx.width, height=ctx.height, repair=ctx.repair
        )
