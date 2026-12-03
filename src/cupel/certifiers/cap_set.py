"""Exact cap-set certifier over ``F_3^n`` (FunSearch cap sets, SPEC-019).

A cap set is a set of vectors in ``{0, 1, 2}^n`` with no three distinct vectors on an affine
line. Over ``F_3``, three distinct vectors ``a, b, c`` are collinear iff ``a + b + c == 0``
(mod 3) componentwise, so for each pair the only possible third point is ``-(a + b)``.
The check is exact integer arithmetic, ``O(N^2 * n)`` with ``N <= 1024`` and ``n <= 10``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cupel._primitives import is_strict_int
from cupel.certifiers.artifacts import (
    MAX_COLLECTED_VIOLATIONS,
    CandidateArtifactError,
    CertificationContext,
    check_item_count,
    int_params_error,
    require_json_object,
    resolve_int_params,
)
from cupel.certifiers.interval import CertificationResult, Violation

_CAP_SET_ID = "exact_cap_set_v1"
_CAP_MAX_DIMENSION = 10
_CAP_MAX_ITEMS = 1024

_Vec = tuple[int, ...]


def _decode_cap_vectors(vectors: Any, dimension: int, expected_items: int | None) -> list[_Vec]:
    if not isinstance(vectors, (list, tuple)):
        raise CandidateArtifactError("invalid_candidate_artifact: 'vectors' must be a JSON array")
    check_item_count(len(vectors), min_items=1, max_items=_CAP_MAX_ITEMS, expected_items=expected_items)
    decoded: list[_Vec] = []
    for i, vec in enumerate(vectors):
        if not isinstance(vec, (list, tuple)) or len(vec) != dimension:
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: vectors[{i}] must be a list of {dimension} entries"
            )
        if not all(is_strict_int(x) and 0 <= x <= 2 for x in vec):
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: vectors[{i}] entries must be ints in {{0, 1, 2}}"
            )
        decoded.append(tuple(int(x) for x in vec))
    return decoded


def _dedupe(vecs: list[_Vec], violations: list[Violation]) -> tuple[list[tuple[int, _Vec]], bool]:
    """Return ``(first_index, vector)`` for each distinct vector; record duplicates (capped)."""
    first_index: dict[_Vec, int] = {}
    unique: list[tuple[int, _Vec]] = []
    for i, vec in enumerate(vecs):
        j = first_index.get(vec)
        if j is None:
            first_index[vec] = i
            unique.append((i, vec))
            continue
        if len(violations) == MAX_COLLECTED_VIOLATIONS:
            return unique, True
        violations.append(
            Violation("duplicate_vector", (j, i), 0.0, "0", f"Vector {i} duplicates vector {j}.")
        )
    return unique, False


def _collinear_triples(unique: list[tuple[int, _Vec]], violations: list[Violation]) -> bool:
    """Record each affine line among distinct vectors once (sorted indices); return truncation."""
    position = {vec: pos for pos, (_, vec) in enumerate(unique)}
    for p, (ia, a) in enumerate(unique):
        for q in range(p + 1, len(unique)):
            ib, b = unique[q]
            r = position.get(tuple((-x - y) % 3 for x, y in zip(a, b, strict=True)))
            if r is None or r <= q:
                continue
            if len(violations) == MAX_COLLECTED_VIOLATIONS:
                return True
            ic = unique[r][0]
            violations.append(
                Violation(
                    "collinear_triple",
                    (ia, ib, ic),
                    1.0,
                    "1",
                    f"Vectors ({ia}, {ib}, {ic}) lie on an affine line: their sum is 0 mod 3.",
                )
            )
    return False


def _certify_cap_set(
    target_id: str, vectors: Any, dimension: int, expected_items: int | None
) -> CertificationResult:
    vecs = _decode_cap_vectors(vectors, dimension, expected_items)
    violations: list[Violation] = []
    unique, truncated = _dedupe(vecs, violations)
    if not truncated:
        truncated = _collinear_triples(unique, violations)
    n = len(vecs)
    return CertificationResult(
        target_id=target_id,
        problem_type="cap_set",
        num_items=n,
        certified_valid=not violations,
        score_lower_bound=float(n),
        score_upper_bound=float(n),
        violations=tuple(violations),
        metadata={"dimension": dimension, "exact_score": str(n), "violations_truncated": truncated},
    )


def certify_cap_set(
    target_id: str, vectors: Sequence[Sequence[int]], *, dimension: int
) -> CertificationResult:
    """Certify that ``vectors`` form a cap set in ``F_3^dimension``; the score is ``len(vectors)``."""
    (dim,) = resolve_int_params(_CAP_SET_ID, {"dimension": dimension}, ("dimension",), 1, _CAP_MAX_DIMENSION)
    return _certify_cap_set(target_id, vectors, dim, None)


@dataclass(frozen=True)
class CapSetBackend:
    """``ArtifactCertificateBackend`` for exact cap sets (artifact ``{"vectors": [[0|1|2, ...], ...]}``)."""

    backend_id: str = _CAP_SET_ID
    problem_type: str = "cap_set"
    requires_zero_tolerance: bool = True
    supports_repair: bool = False
    min_items: int = 1
    max_items: int = _CAP_MAX_ITEMS
    objectives: tuple[str, ...] = ("maximize",)

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        return int_params_error(self.backend_id, params, ("dimension",), 1, _CAP_MAX_DIMENSION)

    def certify(self, target_id: str, payload: Any, **options: Any) -> CertificationResult:
        return self.certify_artifact(target_id, payload, CertificationContext(params=options))

    def certify_artifact(self, target_id: str, output: Any, ctx: CertificationContext) -> CertificationResult:
        (dim,) = resolve_int_params(self.backend_id, ctx.params, ("dimension",), 1, _CAP_MAX_DIMENSION)
        return _certify_cap_set(
            target_id, require_json_object(output).get("vectors"), dim, ctx.expected_items
        )
