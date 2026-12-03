"""Shared candidate-artifact contract for registry-driven L3 dispatch (SPEC-019).

Pure Python 3.11+ stdlib plus ``cupel._primitives``. Never executes untrusted code: it only
inspects the JSON-decoded candidate output (lists, dicts, numbers, strings) returned by the
isolated runner, and the host contract's ``certification.params``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from cupel._primitives import is_strict_finite_number, is_strict_int

GEOMETRIC_MAX_ITEMS = 500
MAX_COLLECTED_VIOLATIONS = 256


class CandidateArtifactError(ValueError):
    """Malformed or oversized candidate artifact; ``str(exc)`` is the rejection reason verbatim."""


def _empty_params() -> Mapping[str, Any]:
    return MappingProxyType({})


@dataclass(frozen=True)
class CertificationContext:
    """Host-side certification context: everything here comes from the host, never the candidate."""

    expected_items: int | None = None
    params: Mapping[str, Any] = field(default_factory=_empty_params)
    width: Fraction = Fraction(1)
    height: Fraction = Fraction(1)
    side: Fraction = Fraction(1)
    norm_tolerance: Fraction = Fraction(0)
    repair: bool = False

    def __post_init__(self) -> None:
        if self.expected_items is not None and not is_strict_int(self.expected_items):
            raise TypeError("CertificationContext.expected_items must be an int or None")
        if not isinstance(self.repair, bool):
            raise TypeError("CertificationContext.repair must be a bool")
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


def no_params_error(backend_id: str, params: Mapping[str, Any]) -> str | None:
    """Return an error if a backend that takes no ``certification.params`` received some."""
    if params:
        return f"{backend_id} accepts no certification.params, got {dict(params)!r}"
    return None


def require_no_params(backend_id: str, params: Mapping[str, Any]) -> None:
    """Raise a host-side ``ValueError`` (not an artifact error) if params were given to a no-params backend."""
    err = no_params_error(backend_id, params)
    if err is not None:
        raise ValueError(err)


def int_params_error(
    backend_id: str, params: Mapping[str, Any], names: tuple[str, ...], lo: int, hi: int
) -> str | None:
    """Return an error unless ``params`` has exactly ``names``, each a strict int in ``[lo, hi]``."""
    keys_ok = set(params) == set(names)
    if keys_ok and all(is_strict_int(params[k]) and lo <= params[k] <= hi for k in names):
        return None
    return f"{backend_id} requires exactly params {list(names)} as ints in [{lo}, {hi}], got {dict(params)!r}"


def resolve_int_params(
    backend_id: str, params: Mapping[str, Any], names: tuple[str, ...], lo: int, hi: int
) -> tuple[int, ...]:
    """Validate host params (``ValueError``, not an artifact error) and return them in ``names`` order."""
    err = int_params_error(backend_id, params, names, lo, hi)
    if err is not None:
        raise ValueError(err)
    return tuple(int(params[k]) for k in names)


def require_json_object(output: Any) -> dict[str, Any]:
    if not isinstance(output, dict):
        raise CandidateArtifactError("invalid_candidate_artifact: candidate output must be a JSON object")
    return output


def check_item_count(
    n: int,
    *,
    min_items: int,
    max_items: int,
    expected_items: int | None,
    noun: str = "item",
    too_few: str | None = None,
) -> None:
    """Enforce artifact cardinality (min, safety cap, host-expected count) with stable messages."""
    if n < min_items:
        reason = too_few or f"artifact must contain at least {min_items} {noun}"
        raise CandidateArtifactError(f"invalid_candidate_artifact: {reason}")
    if n > max_items:
        raise CandidateArtifactError(f"artifact_too_large: {noun} count {n} exceeds safety cap {max_items}")
    if expected_items is not None and n != expected_items:
        raise CandidateArtifactError(f"cardinality_mismatch: expected {expected_items} {noun}s, got {n}")


def extract_2d_and_scalar(
    output: Any,
    scalar_key: str,
    *,
    expected_items: int | None,
    max_items: int,
) -> tuple[list[list[int | float]], list[int | float]]:
    """Validate a ``{"centers": [[x, y], ...], scalar_key: [s, ...]}`` artifact (circles, squares)."""
    obj = require_json_object(output)
    centers_raw = obj.get("centers")
    scalars_raw = obj.get(scalar_key)
    if not isinstance(centers_raw, list) or not isinstance(scalars_raw, list):
        raise CandidateArtifactError(
            f"invalid_candidate_artifact: 'centers' and {scalar_key!r} must be JSON arrays"
        )
    if len(centers_raw) != len(scalars_raw):
        raise CandidateArtifactError(
            f"invalid_candidate_artifact: mismatched lengths "
            f"({len(centers_raw)} centers vs {len(scalars_raw)} {scalar_key})"
        )
    check_item_count(len(centers_raw), min_items=1, max_items=max_items, expected_items=expected_items)

    clean_centers: list[list[int | float]] = []
    clean_scalars: list[int | float] = []
    for i, (pt, sc) in enumerate(zip(centers_raw, scalars_raw, strict=True)):
        if not isinstance(pt, list) or len(pt) != 2:
            raise CandidateArtifactError(f"invalid_candidate_artifact: centers[{i}] must be a 2-element list")
        if not (is_strict_finite_number(pt[0]) and is_strict_finite_number(pt[1])):
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: centers[{i}] contains non-finite or non-numeric coordinate"
            )
        if not is_strict_finite_number(sc):
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: {scalar_key}[{i}] must be a finite number"
            )
        clean_centers.append([pt[0], pt[1]])
        clean_scalars.append(sc)
    return clean_centers, clean_scalars


def extract_3d_points(
    output: Any,
    *,
    expected_items: int | None,
    max_items: int,
) -> list[list[int | float]]:
    """Validate a ``{"points": [[x, y, z], ...]}`` artifact (Tammes)."""
    points_raw = require_json_object(output).get("points")
    if not isinstance(points_raw, list):
        raise CandidateArtifactError("invalid_candidate_artifact: 'points' must be a JSON array")
    check_item_count(
        len(points_raw),
        min_items=2,
        max_items=max_items,
        expected_items=expected_items,
        noun="point",
        too_few="Tammes certification requires at least 2 points",
    )
    clean_pts: list[list[int | float]] = []
    for i, pt in enumerate(points_raw):
        if not isinstance(pt, list) or len(pt) != 3:
            raise CandidateArtifactError(f"invalid_candidate_artifact: points[{i}] must be a 3-element list")
        if not all(is_strict_finite_number(coord) for coord in pt):
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: points[{i}] contains non-finite or non-numeric coordinate"
            )
        clean_pts.append([pt[0], pt[1], pt[2]])
    return clean_pts
