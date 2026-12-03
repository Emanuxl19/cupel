"""Exact rational axis-aligned square packing certifier backend."""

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
    Violation,
    _convert_2d_exact_pairs,
    _invalid_cert_result,
    _safe_approx_float,
    _to_exact_fraction,
    _validate_point_sequence,
    _validate_scalar_sequence,
    fraction_to_float_hi,
    fraction_to_float_lo,
)


def _exact_square_violations(
    exact_centers: list[tuple[Fraction, Fraction]],
    exact_sides: list[Fraction],
    side_l: Fraction,
) -> tuple[list[Violation], Fraction]:
    violations: list[Violation] = []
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
                    "negative_side",
                    (i,),
                    _safe_approx_float(-s),
                    str(-s),
                    f"Square {i} has negative side {s}.",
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
                        "boundary_violation",
                        (i,),
                        approx_exc,
                        str(excess),
                        f"Square {i} protrudes past {side_name} boundary by {excess} (~{approx_exc:.4g}).",
                    )
                )

    n = len(exact_sides)
    for i in range(n):
        xi, yi = exact_centers[i]
        si = exact_sides[i]
        if si <= 0:
            continue
        for j in range(i + 1, n):
            sj = exact_sides[j]
            if sj <= 0:
                continue
            min_sep = (si + sj) * half
            dx = abs(xi - exact_centers[j][0])
            dy = abs(yi - exact_centers[j][1])
            if dx < min_sep and dy < min_sep:
                ox = min(si, sj, min_sep - dx)
                oy = min(si, sj, min_sep - dy)
                area = ox * oy
                violations.append(
                    Violation(
                        "square_overlap",
                        (i, j),
                        _safe_approx_float(min(ox, oy)),
                        str(area),
                        f"Squares ({i}, {j}) overlap by dx={ox}, dy={oy} (overlap area {area}).",
                    )
                )
    return violations, positive_area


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
        return _invalid_cert_result(
            target_id,
            "squares_in_square",
            len(sides),
            (Violation(kind, (), 0.0, "0", "container_side must be a finite positive number."),),
        )

    exact_centers, exact_sides, non_finite = _convert_2d_exact_pairs(centers, sides, "Square")
    if non_finite:
        return _invalid_cert_result(target_id, "squares_in_square", len(sides), tuple(non_finite))

    violations, positive_area = _exact_square_violations(exact_centers, exact_sides, side_l)
    exact_score = sum(exact_sides, Fraction(0))
    return CertificationResult(
        target_id=target_id,
        problem_type="squares_in_square",
        num_items=len(exact_sides),
        certified_valid=len(violations) == 0,
        score_lower_bound=fraction_to_float_lo(exact_score),
        score_upper_bound=fraction_to_float_hi(exact_score),
        violations=tuple(violations),
        metadata={
            "total_area_exact": str(positive_area),
            "container_area_exact": str(side_l * side_l),
            "exact_score": str(exact_score),
        },
    )


@dataclass(frozen=True)
class SquarePackingBackend:
    """``CertificateBackend`` implementation for exact 2D axis-aligned squares."""

    backend_id: str = "interval_squares_v1"
    problem_type: str = "squares_in_square"
    requires_zero_tolerance: bool = True
    supports_repair: bool = False
    min_items: int = 1
    max_items: int = GEOMETRIC_MAX_ITEMS
    objectives: tuple[str, ...] = ("maximize", "minimize")

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        return no_params_error(self.backend_id, params)

    def certify(self, target_id: str, payload: Any, **options: Any) -> CertificationResult:
        if not isinstance(payload, dict) or "centers" not in payload or "sides" not in payload:
            raise ValueError("SquarePackingBackend payload must be a dict with 'centers' and 'sides'")
        centers = _validate_point_sequence(payload["centers"], "centers")
        sides = _validate_scalar_sequence(payload["sides"], "sides")
        return certify_squares_in_square(
            target_id,
            centers,
            sides,
            container_side=options.get("container_side", Fraction(1)),
        )

    def certify_artifact(self, target_id: str, output: Any, ctx: CertificationContext) -> CertificationResult:
        require_no_params(self.backend_id, ctx.params)
        centers, sides = extract_2d_and_scalar(
            output, "sides", expected_items=ctx.expected_items, max_items=self.max_items
        )
        return certify_squares_in_square(target_id, centers, sides, container_side=ctx.side)
