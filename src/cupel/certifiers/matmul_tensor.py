"""Exact matrix-multiplication tensor decomposition certifier over Q (Strassen / AlphaEvolve, SPEC-019).

A rank-``R`` decomposition of ``<n, m, p>`` is ``R`` triples ``(u_r, v_r, w_r)`` with ``u_r`` over
``A (n x m)``, ``v_r`` over ``B (m x p)`` and ``w_r`` over ``C (n x p)``, all row-major. It is valid
iff for every ``(i, j)``, ``(j', k)``, ``(i', k')``::

    sum_r u_r[i, j] * v_r[j', k] * w_r[i', k'] == [j == j' and i == i' and k == k']

Coefficients are exact rationals (strict ints or ``"p"`` / ``"p/q"`` strings, never floats). Two
limits are enforced before any arithmetic: a work budget on ``sum_r nnz(u_r) nnz(v_r) nnz(w_r)`` and a
bound on the common denominator ``D`` (lcm of the coefficient denominators of the effective terms,
i.e. terms whose three factors are nonzero) of at most 256 bits. Every coefficient is then scaled by
``D`` to an integer below ``10**10 * 2**256``, the tensor is accumulated in plain ints, and each entry
is compared with ``D**3`` times the target entry, so the check is exact and its cost stays linear in
the work budget (measured ~0.75 s at the full budget with a 256-bit ``D``). Without the ``D`` bound,
distinct 10-digit prime denominators make every entry a rational of tens of thousands of bits and the
host-side check takes tens of seconds inside the work budget.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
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
from cupel.certifiers.interval import CertificationResult, Violation, _safe_approx_float

_MATMUL_ID = "exact_matmul_tensor_v1"
_MATMUL_MAX_DIM = 5
_MATMUL_MAX_TERMS = 512
_MATMUL_WORK_BUDGET = 2_000_000
_MATMUL_MAX_ABS_INT = 2**31
_MATMUL_MAX_DENOMINATOR_BITS = 256
_MATMUL_COEF_RE = re.compile(r"-?[0-9]{1,10}(?:/[1-9][0-9]{0,9})?")
_MATMUL_COEF_RULE = "must be an int with |x| <= 2**31 or a string 'p' / 'p/q' with at most 10 digits each"

_Factor = tuple[tuple[int, Fraction], ...]  # nonzero (flat index, exact coefficient)
_Term = tuple[_Factor, _Factor, _Factor]
_Scaled = list[tuple[int, int]]  # nonzero (flat index, coefficient * D)


def _parse_coefficient(raw: Any) -> Fraction | None:
    if is_strict_int(raw):
        return Fraction(int(raw)) if abs(raw) <= _MATMUL_MAX_ABS_INT else None
    if isinstance(raw, str) and _MATMUL_COEF_RE.fullmatch(raw):
        return Fraction(raw)
    return None


def _decode_factor(raw: Sequence[Any], r: int, t: int) -> _Factor:
    entries: list[tuple[int, Fraction]] = []
    for idx, coef in enumerate(raw):
        q = _parse_coefficient(coef)
        if q is None:
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: factors[{r}][{t}][{idx}] {_MATMUL_COEF_RULE}"
            )
        if q:
            entries.append((idx, q))
    return tuple(entries)


def _decode_terms(factors: Any, dims: tuple[int, int, int], expected_items: int | None) -> list[_Term]:
    n, m, p = dims
    if not isinstance(factors, (list, tuple)):
        raise CandidateArtifactError("invalid_candidate_artifact: 'factors' must be a JSON array")
    check_item_count(len(factors), min_items=1, max_items=_MATMUL_MAX_TERMS, expected_items=expected_items)
    lengths = (n * m, m * p, n * p)
    terms: list[_Term] = []
    for r, term in enumerate(factors):
        shaped = isinstance(term, (list, tuple)) and len(term) == 3
        if not shaped or not all(
            isinstance(vec, (list, tuple)) and len(vec) == size
            for vec, size in zip(term, lengths, strict=True)
        ):
            raise CandidateArtifactError(
                f"invalid_candidate_artifact: factors[{r}] must be [u, v, w] with lengths {lengths}"
            )
        terms.append(
            (_decode_factor(term[0], r, 0), _decode_factor(term[1], r, 1), _decode_factor(term[2], r, 2))
        )
    return terms


def _common_denominator(terms: list[_Term]) -> int:
    """Return ``D = lcm`` of the effective terms' denominators, rejecting as soon as it exceeds 256 bits."""
    common = 1
    effective = (term for term in terms if all(term))
    for _, q in itertools.chain.from_iterable(itertools.chain.from_iterable(effective)):
        common = math.lcm(common, q.denominator)
        if common.bit_length() > _MATMUL_MAX_DENOMINATOR_BITS:
            raise CandidateArtifactError(
                "artifact_too_large: common denominator of the effective terms exceeds "
                f"{_MATMUL_MAX_DENOMINATOR_BITS} bits"
            )
    return common


def _scaled(factor: _Factor, common: int) -> _Scaled:
    return [(idx, q.numerator * (common // q.denominator)) for idx, q in factor]


def _accumulate_term(acc: dict[int, int], u: _Scaled, v: _Scaled, w: _Scaled, mp: int, np_: int) -> None:
    for a, ua in u:
        for b, vb in v:
            base = (a * mp + b) * np_
            uv = ua * vb
            for c, wc in w:
                acc[base + c] = acc.get(base + c, 0) + uv * wc


def _scaled_tensor(terms: list[_Term], common: int, mp: int, np_: int) -> dict[int, int]:
    """Exact ``D**3 * sum_r u_r (x) v_r (x) w_r`` in ints, keyed by flat ``(a, b, c)`` index."""
    acc: dict[int, int] = {}
    for u, v, w in terms:
        if u and v and w:
            _accumulate_term(acc, _scaled(u, common), _scaled(v, common), _scaled(w, common), mp, np_)
    return acc


def _mismatches(acc: dict[int, int], common: int, dims: tuple[int, int, int]) -> tuple[list[Violation], bool]:
    n, m, p = dims
    mp, np_ = m * p, n * p
    cube = common**3
    expected = {
        ((i * m + j) * mp + (j * p + k)) * np_ + (i * p + k)
        for i, j, k in itertools.product(range(n), range(m), range(p))
    }
    violations: list[Violation] = []
    for key in sorted(expected | acc.keys()):
        want = 1 if key in expected else 0
        if acc.get(key, 0) == want * cube:
            continue
        got = Fraction(acc.get(key, 0), cube)
        if len(violations) == MAX_COLLECTED_VIOLATIONS:
            return violations, True
        a, b, c = key // (mp * np_), (key // np_) % mp, key % np_
        violations.append(
            Violation(
                "tensor_mismatch",
                (a, b, c),
                _safe_approx_float(abs(got - want)),
                str(got - want),
                f"Coefficient of A[{a // m},{a % m}]*B[{b // p},{b % p}] in C[{c // p},{c % p}] "
                f"is {got}, expected {want}.",
            )
        )
    return violations, False


def _certify_matmul(
    target_id: str, factors: Any, dims: tuple[int, int, int], expected_items: int | None
) -> CertificationResult:
    n, m, p = dims
    terms = _decode_terms(factors, dims, expected_items)
    work = sum(len(u) * len(v) * len(w) for u, v, w in terms)
    if work > _MATMUL_WORK_BUDGET:
        raise CandidateArtifactError(
            f"artifact_too_large: tensor work {work} exceeds budget {_MATMUL_WORK_BUDGET}"
        )
    common = _common_denominator(terms)
    violations, truncated = _mismatches(_scaled_tensor(terms, common, m * p, n * p), common, dims)
    rank = sum(1 for u, v, w in terms if u and v and w)
    return CertificationResult(
        target_id=target_id,
        problem_type="matmul_tensor",
        num_items=len(terms),
        certified_valid=not violations,
        score_lower_bound=float(rank),
        score_upper_bound=float(rank),
        violations=tuple(violations),
        metadata={
            "n": n,
            "m": m,
            "p": p,
            "effective_rank": rank,
            "tensor_work": work,
            "common_denominator": common,
            "exact_score": str(rank),
            "violations_truncated": truncated,
        },
    )


def _resolve_dims(params: Mapping[str, Any]) -> tuple[int, int, int]:
    n, m, p = resolve_int_params(_MATMUL_ID, params, ("n", "m", "p"), 1, _MATMUL_MAX_DIM)
    return n, m, p


def certify_matmul_tensor(
    target_id: str, factors: Sequence[Any], *, n: int, m: int, p: int
) -> CertificationResult:
    """Certify an exact rank decomposition of the ``<n, m, p>`` tensor; the score is its effective rank."""
    return _certify_matmul(target_id, factors, _resolve_dims({"n": n, "m": m, "p": p}), None)


@dataclass(frozen=True)
class MatmulTensorBackend:
    """``ArtifactCertificateBackend`` for ``<n,m,p>`` decompositions (artifact ``{"factors": [[u, v, w], ...]}``)."""

    backend_id: str = _MATMUL_ID
    problem_type: str = "matmul_tensor"
    requires_zero_tolerance: bool = True
    supports_repair: bool = False
    min_items: int = 1
    max_items: int = _MATMUL_MAX_TERMS
    objectives: tuple[str, ...] = ("minimize",)

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        return int_params_error(self.backend_id, params, ("n", "m", "p"), 1, _MATMUL_MAX_DIM)

    def certify(self, target_id: str, payload: Any, **options: Any) -> CertificationResult:
        return self.certify_artifact(target_id, payload, CertificationContext(params=options))

    def certify_artifact(self, target_id: str, output: Any, ctx: CertificationContext) -> CertificationResult:
        dims = _resolve_dims(ctx.params)
        return _certify_matmul(
            target_id, require_json_object(output).get("factors"), dims, ctx.expected_items
        )
