"""Tests for SPEC-019 exact combinatorial L3 certifiers (P3.1).

Covers ``exact_cap_set_v1`` (FunSearch cap sets in F_3^n) and ``exact_matmul_tensor_v1``
(Strassen / AlphaEvolve-style matrix-multiplication tensor decompositions over Q), the
five-backend registry, and the ``ArtifactCertificateBackend`` protocol.
"""

from __future__ import annotations

import itertools
import json
import math
import unittest
from typing import Any
from unittest.mock import Mock, patch

from cupel.certifiers import (
    BUILTIN_CERTIFICATE_BACKENDS,
    CandidateArtifactError,
    CapSetBackend,
    CertificationContext,
    MatmulTensorBackend,
    certify_cap_set,
    certify_matmul_tensor,
    get_certificate_backend,
    list_certificate_backends,
    matmul_tensor,
)
from cupel.protocols import ArtifactCertificateBackend, CertificateBackend

# Strassen <2,2,2> rank 7. Row-major indices: A11=0, A12=1, A21=2, A22=3 (same for B and C).
STRASSEN: list[list[list[int]]] = [
    [[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]],
    [[0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1]],
    [[1, 0, 0, 0], [0, 1, 0, -1], [0, 1, 0, 1]],
    [[0, 0, 0, 1], [-1, 0, 1, 0], [1, 0, 1, 0]],
    [[1, 1, 0, 0], [0, 0, 0, 1], [-1, 1, 0, 0]],
    [[-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]],
    [[0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]],
]

# The nine largest primes below 10**10 (each a valid 10-digit denominator).
PRIMES = [
    9999999967,
    9999999943,
    9999999929,
    9999999881,
    9999999851,
    9999999833,
    9999999817,
    9999999787,
    9999999781,
]


def naive_factors(n: int, m: int, p: int) -> list[list[list[int]]]:
    """Return the naive rank-``n*m*p`` decomposition of the ``<n,m,p>`` tensor."""
    factors = []
    for i, j, k in itertools.product(range(n), range(m), range(p)):
        u = [0] * (n * m)
        v = [0] * (m * p)
        w = [0] * (n * p)
        u[i * m + j] = 1
        v[j * p + k] = 1
        w[i * p + k] = 1
        factors.append([u, v, w])
    return factors


def matmul_ctx(n: int = 2, m: int = 2, p: int = 2, expected: int | None = None) -> CertificationContext:
    return CertificationContext(expected_items=expected, params={"n": n, "m": m, "p": p})


def cap_ctx(dimension: int, expected: int | None = None) -> CertificationContext:
    return CertificationContext(expected_items=expected, params={"dimension": dimension})


MATMUL = MatmulTensorBackend()
CAPSET = CapSetBackend()


class TestRegistryAndProtocols(unittest.TestCase):
    def test_registry_lists_five_backends_conforming_to_both_protocols(self) -> None:
        ids = list_certificate_backends()
        self.assertEqual(
            ids,
            (
                "exact_cap_set_v1",
                "exact_matmul_tensor_v1",
                "interval_packing_v1",
                "interval_squares_v1",
                "interval_tammes_v1",
            ),
        )
        for backend_id in ids:
            backend = get_certificate_backend(backend_id)
            assert backend is not None
            self.assertIsInstance(backend, CertificateBackend)
            self.assertIsInstance(backend, ArtifactCertificateBackend)
            self.assertEqual(backend.backend_id, backend_id)
            self.assertGreaterEqual(backend.max_items, backend.min_items)
            self.assertTrue(set(backend.objectives) <= {"maximize", "minimize"})
            self.assertTrue(backend.objectives)
        with self.assertRaises(TypeError):
            BUILTIN_CERTIFICATE_BACKENDS["evil"] = CAPSET  # type: ignore[index]

    def test_combinatorial_backend_policies(self) -> None:
        self.assertEqual(CAPSET.objectives, ("maximize",))
        self.assertEqual((CAPSET.min_items, CAPSET.max_items), (1, 1024))
        self.assertEqual(MATMUL.objectives, ("minimize",))
        self.assertEqual((MATMUL.min_items, MATMUL.max_items), (1, 512))
        for backend in (CAPSET, MATMUL):
            self.assertTrue(backend.requires_zero_tolerance)
            self.assertFalse(backend.supports_repair)

    def test_context_is_frozen_and_params_read_only(self) -> None:
        source = {"dimension": 4}
        ctx = CertificationContext(params=source)
        source["dimension"] = 99
        self.assertEqual(ctx.params["dimension"], 4)
        with self.assertRaises(TypeError):
            ctx.params["dimension"] = 5  # type: ignore[index]
        with self.assertRaises(AttributeError):
            ctx.expected_items = 3  # type: ignore[misc]
        self.assertTrue(issubclass(CandidateArtifactError, ValueError))
        for bad in ({"repair": 1}, {"repair": "false"}, {"expected_items": True}, {"expected_items": 2.0}):
            with self.assertRaises(TypeError, msg=f"context {bad!r}"):
                CertificationContext(**bad)


class TestMatmulTensorCertifier(unittest.TestCase):
    def test_strassen_rank7_certified_with_exact_score(self) -> None:
        res = MATMUL.certify_artifact("strassen", {"factors": STRASSEN}, matmul_ctx())
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual((res.score_lower_bound, res.score_upper_bound), (7.0, 7.0))
        self.assertEqual(res.problem_type, "matmul_tensor")
        self.assertEqual(res.num_items, 7)
        json.dumps(res.to_dict(), allow_nan=False)
        direct = certify_matmul_tensor("strassen", STRASSEN, n=2, m=2, p=2)
        self.assertEqual(direct, res)
        via_certify = MATMUL.certify("strassen", {"factors": STRASSEN}, n=2, m=2, p=2)
        self.assertEqual(via_certify, res)

    def test_naive_decompositions_have_rank_nmp(self) -> None:
        r222 = MATMUL.certify_artifact("naive222", {"factors": naive_factors(2, 2, 2)}, matmul_ctx())
        self.assertTrue(r222.certified_valid)
        self.assertEqual(r222.score_upper_bound, 8.0)
        r232 = MATMUL.certify_artifact("naive232", {"factors": naive_factors(2, 3, 2)}, matmul_ctx(2, 3, 2))
        self.assertTrue(r232.certified_valid)
        self.assertEqual(r232.score_upper_bound, 12.0)
        # A <2,2,2> decomposition is not a <2,3,2> decomposition (wrong factor lengths).
        with self.assertRaises(CandidateArtifactError):
            MATMUL.certify_artifact("x", {"factors": naive_factors(2, 2, 2)}, matmul_ctx(2, 3, 2))

    def test_rectangular_decompositions_with_n_different_from_p(self) -> None:
        for n, m, p in ((2, 3, 4), (4, 3, 2)):
            res = MATMUL.certify_artifact("rect", {"factors": naive_factors(n, m, p)}, matmul_ctx(n, m, p))
            self.assertTrue(res.certified_valid, (n, m, p))
            self.assertEqual(res.score_upper_bound, 24.0)
        with self.assertRaises(CandidateArtifactError):
            MATMUL.certify_artifact("swapped", {"factors": naive_factors(2, 3, 4)}, matmul_ctx(4, 3, 2))
        # <2,2,4> as two Strassen blocks over the column halves of B and C: rank 14, non-naive, n != p.
        blocks = []
        for h in (0, 1):
            for u, v, w in STRASSEN:
                vb, wb = [0] * 8, [0] * 8
                for t in range(4):
                    vb[(t // 2) * 4 + 2 * h + t % 2] = v[t]
                    wb[(t // 2) * 4 + 2 * h + t % 2] = w[t]
                blocks.append([list(u), vb, wb])
        r224 = MATMUL.certify_artifact("strassen224", {"factors": blocks}, matmul_ctx(2, 2, 4))
        self.assertTrue(r224.certified_valid, r224.violations)
        self.assertEqual(r224.score_upper_bound, 14.0)
        blocks[9][2][5] = -blocks[9][2][5] if blocks[9][2][5] else 1
        self.assertFalse(
            MATMUL.certify_artifact("broken", {"factors": blocks}, matmul_ctx(2, 2, 4)).certified_valid
        )

    def test_every_single_nonzero_sign_flip_of_strassen_is_rejected(self) -> None:
        flips = 0
        for r, t, idx in itertools.product(range(7), range(3), range(4)):
            if STRASSEN[r][t][idx] == 0:
                continue
            mutated = [[list(vec) for vec in term] for term in STRASSEN]
            mutated[r][t][idx] = -mutated[r][t][idx]
            res = MATMUL.certify_artifact("flip", {"factors": mutated}, matmul_ctx())
            self.assertFalse(res.certified_valid, f"flip at {(r, t, idx)} must be rejected")
            self.assertTrue(all(v.kind == "tensor_mismatch" for v in res.violations))
            flips += 1
        self.assertEqual(flips, 36)

    def test_exact_rational_coefficients(self) -> None:
        factors = naive_factors(2, 2, 2)
        factors[0][0][0] = 2
        factors[0][2][0] = "1/2"
        res = MATMUL.certify_artifact("half", {"factors": factors}, matmul_ctx())
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual(res.score_upper_bound, 8.0)
        factors[0][1][0] = "-3/3"  # flips the sign of a nonzero product: no longer exact
        bad = MATMUL.certify_artifact("half", {"factors": factors}, matmul_ctx())
        self.assertFalse(bad.certified_valid)
        thirds = naive_factors(2, 2, 2)
        thirds[0][2][0] = "1/3"
        thirds.append([[3, 0, 0, 0], [1, 0, 0, 0], ["1/3", 0, 0, 0]])
        thirds.append([[1, 0, 0, 0], [1, 0, 0, 0], ["-1/3", 0, 0, 0]])
        r3 = MATMUL.certify_artifact("thirds", {"factors": thirds}, matmul_ctx())
        self.assertTrue(r3.certified_valid, r3.violations)
        self.assertEqual(r3.score_upper_bound, 10.0)

    def test_terms_with_a_zero_factor_do_not_count_and_candidate_rank_is_ignored(self) -> None:
        padded = [
            *STRASSEN,
            [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]],
            [[1, 0, 0, 0], ["0/7", 0, 0, 0], [1, 0, 0, 0]],
        ]
        res = MATMUL.certify_artifact("padded", {"factors": padded, "rank": 1, "score": 0}, matmul_ctx())
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.score_upper_bound, 7.0)
        self.assertEqual(res.num_items, 9)

    def test_hostile_coefficients_are_rejected_with_documented_code(self) -> None:
        coef_msg = "must be an int with |x| <= 2**31 or a string 'p' / 'p/q' with at most 10 digits each"
        for bad in (
            0.5,
            1.0,
            True,
            False,
            None,
            2**31 + 1,
            -(2**31) - 1,
            "1.5",
            "1/0",
            "1/-2",
            " 1",
            "1 ",
            "1\n",
            "+1",
            "12345678901",
            "1/12345678901",
            "1e3",
            "٣",
            "",
            "nan",
            [1],
        ):
            factors = [[list(vec) for vec in term] for term in STRASSEN]
            factors[2][0][1] = bad
            with self.assertRaises(CandidateArtifactError, msg=f"coefficient {bad!r}") as cm:
                MATMUL.certify_artifact("hostile", {"factors": factors}, matmul_ctx())
            self.assertEqual(str(cm.exception), f"invalid_candidate_artifact: factors[2][0][1] {coef_msg}")
        for ok in (2**31, -(2**31), "-0", "0/5", "0000000001", "-1234567890/9876543210"):
            factors = [[list(vec) for vec in term] for term in STRASSEN]
            factors[6][1][0] = ok  # coefficient of an otherwise-zero entry: decodes, then mismatches or not
            MATMUL.certify_artifact("decodes", {"factors": factors}, matmul_ctx())

    def test_malformed_artifacts_are_rejected_with_documented_code(self) -> None:
        cases: list[tuple[Any, str]] = [
            ([1, 2], "invalid_candidate_artifact: candidate output must be a JSON object"),
            ({"factors": "abc"}, "invalid_candidate_artifact: 'factors' must be a JSON array"),
            ({"factors": {}}, "invalid_candidate_artifact: 'factors' must be a JSON array"),
            ({"factors": []}, "invalid_candidate_artifact: artifact must contain at least 1 item"),
            ({"factors": [STRASSEN[0]] * 513}, "artifact_too_large: item count 513 exceeds safety cap 512"),
        ]
        shape_msg = "invalid_candidate_artifact: factors[1] must be [u, v, w] with lengths (4, 4, 4)"
        bad_terms: tuple[Any, ...] = (
            [[0, 0, 1, 1], [1, 0, 0, 0]],
            [[0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, -1], [0, 0, 0, 0]],
            [[0, 0, 1], [1, 0, 0, 0], [0, 0, 1, -1]],
            [[0, 0, 1, 1], [1, 0, 0, 0, 0], [0, 0, 1, -1]],
            [[0, 0, 1, 1], [1, 0, 0, 0], "0011"],
            "abc",
            {"u": 1},
        )
        cases.extend(({"factors": [STRASSEN[0], bad_term]}, shape_msg) for bad_term in bad_terms)
        for output, expected in cases:
            with self.assertRaises(CandidateArtifactError) as cm:
                MATMUL.certify_artifact("malformed", output, matmul_ctx())
            self.assertEqual(str(cm.exception), expected)
        with self.assertRaises(CandidateArtifactError) as cm:
            MATMUL.certify_artifact("card", {"factors": STRASSEN}, matmul_ctx(expected=8))
        self.assertEqual(str(cm.exception), "cardinality_mismatch: expected 8 items, got 7")

    def test_work_budget_overflow_is_rejected_before_arithmetic(self) -> None:
        ones = [[1] * 25, [1] * 25, [1] * 25]
        never = AssertionError("must reject before any denominator or tensor arithmetic")
        with (
            patch.object(matmul_tensor, "_common_denominator", side_effect=never),
            patch.object(matmul_tensor, "_scaled_tensor", side_effect=never),
            self.assertRaises(CandidateArtifactError) as cm,
        ):
            MATMUL.certify_artifact("dos", {"factors": [ones] * 129}, matmul_ctx(5, 5, 5))
        self.assertEqual(str(cm.exception), "artifact_too_large: tensor work 2015625 exceeds budget 2000000")
        # Exactly at the budget is allowed (128 * 25**3 == 2_000_000) and certified as invalid.
        res = MATMUL.certify_artifact("edge", {"factors": [ones] * 128}, matmul_ctx(5, 5, 5))
        self.assertFalse(res.certified_valid)

    def test_mixed_denominators_beyond_ten_digits_are_exact_and_accepted(self) -> None:
        # Review cycle 1 (F1): exact, within every per-coefficient limit, lcm = 19999999998 (11 digits).
        mixed = [
            [["1/9999999999"], ["9999999999"], [1]],
            [["1/2"], [1], [1]],
            [["-1/2"], [1], [1]],
        ]
        res = MATMUL.certify_artifact("mixed", {"factors": mixed}, matmul_ctx(1, 1, 1))
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual(res.score_upper_bound, 3.0)
        self.assertEqual(res.metadata["common_denominator"], 19_999_999_998)
        seven = [[[f"1/{q}", 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]] for q in PRIMES[:7]]  # lcm ~ 233 bits
        r7 = MATMUL.certify_artifact("seven", {"factors": seven}, matmul_ctx())
        self.assertFalse(r7.certified_valid)  # not a decomposition, but certified without a resource error
        self.assertLessEqual(r7.metadata["common_denominator"].bit_length(), 256)

    def test_inert_terms_do_not_consume_the_denominator_budget(self) -> None:
        inert = [
            *STRASSEN,
            [[f"1/{q}" for q in PRIMES[:4]], [0, 0, 0, 0], [1, 0, 0, 0]],
            [[1, 0, 0, 0], [f"1/{q}" for q in PRIMES[4:8]], ["0/3", 0, 0, 0]],
        ]
        res = MATMUL.certify_artifact("inert", {"factors": inert}, matmul_ctx())
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual(res.score_upper_bound, 7.0)
        self.assertEqual(res.metadata["common_denominator"], 1)

    def test_common_denominator_boundary_is_inclusive_at_256_bits(self) -> None:
        # lcm(PRIMES[:7]) has 233 bits; one more prime denominator lands exactly on 256 or 257 bits.
        for extra, bits in ((5789617, 256), (11579231, 257)):
            dens = [*PRIMES[:7], extra]
            self.assertEqual(math.prod(dens).bit_length(), bits)
            terms = [[[f"1/{q}", 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]] for q in dens]
            spy = Mock(wraps=matmul_tensor._scaled_tensor)
            with patch.object(matmul_tensor, "_scaled_tensor", spy):
                if bits == 256:
                    res = MATMUL.certify_artifact("b256", {"factors": terms}, matmul_ctx())
                    self.assertEqual(res.metadata["common_denominator"].bit_length(), 256)
                    self.assertFalse(res.certified_valid)
                    self.assertEqual(spy.call_count, 1)
                else:
                    with self.assertRaises(CandidateArtifactError):
                        MATMUL.certify_artifact("b257", {"factors": terms}, matmul_ctx())
                    self.assertEqual(spy.call_count, 0)

    def test_valid_decomposition_with_exactly_256_bit_common_denominator(self) -> None:
        # <1,1,1>: one exact term plus cancelling +/- 1/q pairs; lcm of the effective denominators is 256 bits.
        dens = [*PRIMES[:7], 5789617]
        factors: list[Any] = [[[1], [1], [1]]]
        for q in dens:
            factors += [[[f"1/{q}"], [1], [1]], [[f"-1/{q}"], [1], [1]]]
        res = MATMUL.certify_artifact("exact256", {"factors": factors}, matmul_ctx(1, 1, 1))
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual(res.metadata["common_denominator"].bit_length(), 256)
        self.assertEqual(res.score_upper_bound, 17.0)
        factors[-1][0][0] = f"-2/{dens[-1]}"  # break exactly one cancellation at the boundary scale
        self.assertFalse(
            MATMUL.certify_artifact("broken256", {"factors": factors}, matmul_ctx(1, 1, 1)).certified_valid
        )

    def test_common_denominator_over_256_bits_is_rejected_before_tensor_arithmetic(self) -> None:
        over = [[[f"1/{q}", 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]] for q in PRIMES[:8]]  # lcm ~ 266 bits
        with (
            patch.object(matmul_tensor, "_scaled_tensor", side_effect=AssertionError("accumulated")),
            self.assertRaises(CandidateArtifactError) as cm,
        ):
            MATMUL.certify_artifact("over", {"factors": over}, matmul_ctx())
        self.assertEqual(
            str(cm.exception),
            "artifact_too_large: common denominator of the effective terms exceeds 256 bits",
        )

    def test_mismatch_violations_are_capped_at_256(self) -> None:
        ones = [[1] * 25, [1] * 25, [1] * 25]
        res = MATMUL.certify_artifact("cap", {"factors": [ones]}, matmul_ctx(5, 5, 5))
        self.assertFalse(res.certified_valid)
        self.assertEqual(len(res.violations), 256)
        self.assertTrue(res.metadata["violations_truncated"])
        first = res.violations[0]
        self.assertEqual(first.kind, "tensor_mismatch")
        self.assertEqual(len(first.indices), 3)
        ok = MATMUL.certify_artifact("strassen", {"factors": STRASSEN}, matmul_ctx())
        self.assertFalse(ok.metadata["violations_truncated"])

    def test_validate_params(self) -> None:
        self.assertIsNone(MATMUL.validate_params({"n": 2, "m": 3, "p": 5}))
        self.assertIsNone(MATMUL.validate_params({"n": 1, "m": 1, "p": 1}))
        for bad in (
            {},
            {"n": 2, "m": 2},
            {"n": 2, "m": 2, "p": 2, "extra": 1},
            {"n": 0, "m": 2, "p": 2},
            {"n": 2, "m": 6, "p": 2},
            {"n": True, "m": 2, "p": 2},
            {"n": 2.0, "m": 2, "p": 2},
            {"n": "2", "m": 2, "p": 2},
        ):
            err = MATMUL.validate_params(bad)
            self.assertIsInstance(err, str, f"params {bad!r} must be rejected")
            assert err is not None
            self.assertIn("exact_matmul_tensor_v1", err)
        with self.assertRaises(ValueError):
            MATMUL.certify_artifact("x", {"factors": STRASSEN}, CertificationContext(params={"n": 2}))
        with self.assertRaises(ValueError):
            certify_matmul_tensor("x", STRASSEN, n=2, m=2, p=6)


class TestCapSetCertifier(unittest.TestCase):
    def test_binary_cube_is_a_cap_set(self) -> None:
        cube = [list(v) for v in itertools.product((0, 1), repeat=4)]
        res = CAPSET.certify_artifact("cube4", {"vectors": cube, "score": 999, "size": 999}, cap_ctx(4))
        self.assertTrue(res.certified_valid, res.violations)
        self.assertEqual((res.score_lower_bound, res.score_upper_bound), (16.0, 16.0))
        self.assertEqual(res.problem_type, "cap_set")
        self.assertFalse(res.metadata["violations_truncated"])
        json.dumps(res.to_dict(), allow_nan=False)
        self.assertEqual(certify_cap_set("cube4", cube, dimension=4), res)
        self.assertEqual(CAPSET.certify("cube4", {"vectors": cube}, dimension=4), res)

    def test_adding_all_twos_creates_one_line_per_complementary_pair(self) -> None:
        cube = [list(v) for v in itertools.product((0, 1), repeat=4)]
        res = CAPSET.certify_artifact("cube4+2", {"vectors": [*cube, [2, 2, 2, 2]]}, cap_ctx(4))
        self.assertFalse(res.certified_valid)
        kinds = {v.kind for v in res.violations}
        self.assertEqual(kinds, {"collinear_triple"})
        triples = [v.indices for v in res.violations]
        self.assertEqual(len(triples), 8)
        self.assertEqual(len(set(triples)), 8)
        for a, b, c in triples:
            self.assertLess(a, b)
            self.assertLess(b, c)
            self.assertEqual(c, 16)
            self.assertTrue(all((x + y) == 1 for x, y in zip(cube[a], cube[b], strict=True)))
        self.assertEqual(res.score_lower_bound, 17.0)

    def test_every_line_reported_exactly_once_in_full_space(self) -> None:
        full = [list(v) for v in itertools.product((0, 1, 2), repeat=3)]
        res = CAPSET.certify_artifact("f3^3", {"vectors": full}, cap_ctx(3))
        lines = {v.indices for v in res.violations}
        self.assertEqual(len(res.violations), 117)  # number of lines in AG(3, 3)
        self.assertEqual(len(lines), 117)
        for line in lines:
            a, b, c = (full[i] for i in line)
            self.assertTrue(all((x + y + z) % 3 == 0 for x, y, z in zip(a, b, c, strict=True)))

    def test_violations_truncated_after_256(self) -> None:
        full = [list(v) for v in itertools.product((0, 1, 2), repeat=4)]  # 1080 lines
        res = CAPSET.certify_artifact("f3^4", {"vectors": full}, cap_ctx(4))
        self.assertEqual(len(res.violations), 256)
        self.assertTrue(res.metadata["violations_truncated"])

    def test_duplicates_are_rejected(self) -> None:
        res = CAPSET.certify_artifact("dup", {"vectors": [[0, 1], [1, 0], [0, 1], [0, 1]]}, cap_ctx(2))
        self.assertFalse(res.certified_valid)
        dups = [v for v in res.violations if v.kind == "duplicate_vector"]
        self.assertEqual([v.indices for v in dups], [(0, 2), (0, 3)])

    def test_duplicate_violations_are_capped_before_line_search(self) -> None:
        res = CAPSET.certify_artifact("dups", {"vectors": [[0, 0]] * 300 + [[1, 1], [2, 2]]}, cap_ctx(2))
        self.assertEqual(len(res.violations), 256)
        self.assertEqual({v.kind for v in res.violations}, {"duplicate_vector"})
        self.assertTrue(res.metadata["violations_truncated"])

    def test_malformed_artifacts_are_rejected_with_documented_code(self) -> None:
        cube = [list(v) for v in itertools.product((0, 1), repeat=4)]
        entry_msg = "invalid_candidate_artifact: vectors[1] entries must be ints in {0, 1, 2}"
        len_msg = "invalid_candidate_artifact: vectors[1] must be a list of 4 entries"
        cases: list[tuple[Any, str]] = [
            ([1, 2], "invalid_candidate_artifact: candidate output must be a JSON object"),
            ({"vectors": "0101"}, "invalid_candidate_artifact: 'vectors' must be a JSON array"),
            ({"vectors": []}, "invalid_candidate_artifact: artifact must contain at least 1 item"),
            (
                {"vectors": [[0, 0, 0, 0]] * 1025},
                "artifact_too_large: item count 1025 exceeds safety cap 1024",
            ),
            ({"vectors": [cube[0], [0, 3, 0, 0]]}, entry_msg),
            ({"vectors": [cube[0], [0, -1, 0, 0]]}, entry_msg),
            ({"vectors": [cube[0], [0, True, 0, 0]]}, entry_msg),
            ({"vectors": [cube[0], [0, 1.0, 0, 0]]}, entry_msg),
            ({"vectors": [cube[0], [0, "1", 0, 0]]}, entry_msg),
            ({"vectors": [cube[0], [0, 1, 0]]}, len_msg),
            ({"vectors": [cube[0], [0, 1, 0, 0, 0]]}, len_msg),
            ({"vectors": [cube[0], "0100"]}, len_msg),
        ]
        for output, expected in cases:
            with self.assertRaises(CandidateArtifactError) as cm:
                CAPSET.certify_artifact("malformed", output, cap_ctx(4))
            self.assertEqual(str(cm.exception), expected)
        with self.assertRaises(CandidateArtifactError) as cm:
            CAPSET.certify_artifact("card", {"vectors": cube}, cap_ctx(4, expected=4))
        self.assertEqual(str(cm.exception), "cardinality_mismatch: expected 4 items, got 16")

    def test_worst_case_size_and_dimension_certifies(self) -> None:
        cube10 = [list(v) for v in itertools.product((0, 1), repeat=10)]
        res = CAPSET.certify_artifact("cube10", {"vectors": cube10}, cap_ctx(10, expected=1024))
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.score_lower_bound, 1024.0)

    def test_validate_params(self) -> None:
        self.assertIsNone(CAPSET.validate_params({"dimension": 1}))
        self.assertIsNone(CAPSET.validate_params({"dimension": 10}))
        for bad in (
            {},
            {"dimension": 0},
            {"dimension": 11},
            {"dimension": True},
            {"dimension": 4.0},
            {"dimension": 4, "n": 2},
        ):
            err = CAPSET.validate_params(bad)
            self.assertIsInstance(err, str, f"params {bad!r} must be rejected")
            assert err is not None
            self.assertIn("exact_cap_set_v1", err)
        with self.assertRaises(ValueError):
            certify_cap_set("x", [[0, 1]], dimension=11)


if __name__ == "__main__":
    unittest.main()
