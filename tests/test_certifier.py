"""Tests for Layer 3 (L3) exact rational & interval-arithmetic certifier.

Covers mathematical soundness invariants (including outward float64 rounding),
hostile DoS & malformed notebook inputs, safe AST extraction (zero execution),
certified repair soundness, edge-case regressions from adversarial review,
and CLI `certify` integration.
"""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

from cupel import cli
from cupel.certifier import (
    Interval,
    audit_tao_directory,
    audit_tao_notebook,
    audit_tao_path,
    certify_circle_packing,
    certify_squares_in_square,
    certify_tammes_sphere,
    fraction_to_float_hi,
    fraction_to_float_lo,
    sqrt_interval,
)


class TestExactIntervalArithmetic(unittest.TestCase):
    def test_sqrt_interval_soundness_across_scales(self) -> None:
        samples = [
            Fraction(0),
            Fraction(1),
            Fraction(2),
            Fraction(9, 16),
            Fraction(1, 10**100),
            Fraction(10**30 + 7, 3),
            Fraction("0.12345678901234567890123456789"),
        ]
        for x in samples:
            iv = sqrt_interval(x, precision_bits=128)
            self.assertGreaterEqual(iv.lo, 0)
            self.assertLessEqual(iv.lo, iv.hi)
            self.assertLessEqual(iv.lo * iv.lo, x, f"Lower bound invalid for x={x}")
            self.assertGreaterEqual(iv.hi * iv.hi, x, f"Upper bound invalid for x={x}")
            self.assertLessEqual(iv.hi - iv.lo, Fraction(1, 1 << 128))

    def test_sqrt_interval_negative_and_bad_precision_raise(self) -> None:
        with self.assertRaises(ValueError):
            sqrt_interval(Fraction(-1, 1000))
        with self.assertRaises(ValueError):
            sqrt_interval(Fraction(2), precision_bits=0)

    def test_outward_float64_rounding_always_encloses_exact_rational(self) -> None:
        rationals = [
            Fraction(1, 3),
            Fraction(1, 10),
            Fraction(19, 6),
            Fraction(-1, 3),
            sqrt_interval(Fraction(2), 128).lo,
            sqrt_interval(Fraction(3), 128).hi,
        ]
        for q in rationals:
            lo = fraction_to_float_lo(q)
            hi = fraction_to_float_hi(q)
            self.assertLessEqual(Fraction(lo), q, f"lo > q for {q}")
            self.assertGreaterEqual(Fraction(hi), q, f"hi < q for {q}")

    def test_interval_rejects_inverted_bounds(self) -> None:
        with self.assertRaises(ValueError):
            Interval(Fraction(2), Fraction(1))

    def test_interval_arithmetic_encloses_true_values(self) -> None:
        a = Interval(Fraction(1, 3), Fraction(1, 2))
        b = Interval(Fraction(-1, 4), Fraction(2, 5))
        s = a + b
        self.assertEqual(s.lo, Fraction(1, 12))
        self.assertEqual(s.hi, Fraction(9, 10))
        self.assertEqual(s.width, Fraction(9, 10) - Fraction(1, 12))
        d = a - b
        self.assertEqual(d.lo, Fraction(1, 3) - Fraction(2, 5))
        self.assertEqual(d.hi, Fraction(1, 2) - Fraction(-1, 4))
        p = a * b
        self.assertEqual(p.lo, Fraction(-1, 8))
        self.assertEqual(p.hi, Fraction(1, 5))


class TestCirclePackingCertifier(unittest.TestCase):
    def test_valid_two_circle_packing_is_certified_with_enclosing_bounds(self) -> None:
        centers = [("0.25", "0.5"), ("0.75", "0.5")]
        radii = [Fraction(1, 6), Fraction(1, 6)]
        res = certify_circle_packing("two-circles", centers, radii)
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.violations, ())
        exact = Fraction(1, 3)
        self.assertLessEqual(Fraction(res.score_lower_bound), exact)
        self.assertGreaterEqual(Fraction(res.score_upper_bound), exact)

    def test_catches_sub_ulp_float64_overlap_and_certifies_repair(self) -> None:
        centers = [("0.25", "0.5"), ("0.75", "0.5")]
        radii = ["0.25", "0.25000000000000001"]
        res = certify_circle_packing("sub-ulp-overlap", centers, radii, repair=True)
        self.assertFalse(res.certified_valid)
        self.assertTrue(any(v.kind == "circle_overlap" for v in res.violations))
        self.assertIsNotNone(res.repair)
        assert res.repair is not None
        self.assertTrue(res.repair.repaired_valid)
        self.assertEqual(res.repair.remaining_violations, 0)
        self.assertLessEqual(res.repair.repaired_score, res.repair.original_score)
        self.assertGreater(res.repair.repaired_score, 0.49999999999999)

    def test_repair_adjusted_indices_excludes_unchanged_zero_radius(self) -> None:
        # Regression: circle 0 starts at 0 and stays 0 (must not appear in adjusted_indices)
        centers = [(Fraction(1, 4), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 2))]
        radii = [Fraction(0), Fraction(2, 5)]
        res = certify_circle_packing("zero-and-large", centers, radii, repair=True)
        self.assertFalse(res.certified_valid)
        assert res.repair is not None
        self.assertTrue(res.repair.repaired_valid)
        self.assertEqual(res.repair.adjusted_indices, (1,))

    def test_catches_boundary_protrusion_and_negative_radius_and_repairs(self) -> None:
        centers = [("0.09999999999999999", "0.5"), ("0.5", "0.5")]
        radii = ["0.1", "-0.01"]
        res = certify_circle_packing("boundary-and-neg", centers, radii, repair=True)
        self.assertFalse(res.certified_valid)
        kinds = {v.kind for v in res.violations}
        self.assertIn("boundary_violation", kinds)
        self.assertIn("negative_radius", kinds)
        assert res.repair is not None
        self.assertTrue(res.repair.repaired_valid)
        self.assertEqual(res.repair.remaining_violations, 0)

    def test_rejects_non_finite_invalid_container_and_mismatched_lengths(self) -> None:
        res_nan = certify_circle_packing("nan-circle", [(float("nan"), 0.5)], [0.1])
        self.assertFalse(res_nan.certified_valid)
        self.assertTrue(any(v.kind == "non_finite" for v in res_nan.violations))

        res_bad_box = certify_circle_packing("bad-box", [(0.5, 0.5)], [0.1], width=0)
        self.assertFalse(res_bad_box.certified_valid)
        self.assertTrue(any(v.kind == "invalid_container" for v in res_bad_box.violations))

        with self.assertRaises(ValueError):
            certify_circle_packing("mismatch", [(0.5, 0.5)], [0.1, 0.2])


class TestSquaresInSquareCertifier(unittest.TestCase):
    def test_valid_2x2_grid_is_certified(self) -> None:
        centers = [("0.25", "0.25"), ("0.75", "0.25"), ("0.25", "0.75"), ("0.75", "0.75")]
        sides = ["0.5", "0.5", "0.5", "0.5"]
        res = certify_squares_in_square("grid-4", centers, sides)
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.violations, ())
        self.assertAlmostEqual(res.score_lower_bound, 2.0, places=15)

    def test_detects_area_impossible_boundary_and_overlap_with_outward_bounds(self) -> None:
        centers = [
            (Fraction(1, 6), Fraction(1, 6)),
            (Fraction(1, 2), Fraction(1, 6)),
            (Fraction(5, 6), Fraction(1, 6)),
            (Fraction(1, 6), Fraction(1, 2)),
            (Fraction(1, 2), Fraction(1, 2)),
            (Fraction(5, 6), Fraction(1, 2)),
            (Fraction(1, 6), Fraction(5, 6)),
            (Fraction(1, 2), Fraction(5, 6)),
            (Fraction(11, 12), Fraction(11, 12)),
            (Fraction(13, 18), Fraction(5, 6)),
        ]
        sides = [Fraction(1, 3)] * 9 + [Fraction(1, 6)]
        res = certify_squares_in_square("ta02-pattern", centers, sides)
        self.assertFalse(res.certified_valid)
        kinds = {v.kind for v in res.violations}
        self.assertIn("area_exceeds_container", kinds)
        self.assertIn("boundary_violation", kinds)
        self.assertIn("square_overlap", kinds)
        exact = Fraction(19, 6)
        self.assertLessEqual(Fraction(res.score_lower_bound), exact)
        self.assertGreaterEqual(Fraction(res.score_upper_bound), exact)

    def test_negative_zero_and_nested_squares_regressions(self) -> None:
        # Regression: negative side, zero side, and nested square intersection area
        res_neg = certify_squares_in_square("neg", [(0.5, 0.5), (0.5, 0.5)], ["-0.2", "0.8"])
        self.assertFalse(res_neg.certified_valid)
        self.assertFalse(any(v.kind == "square_overlap" for v in res_neg.violations))
        self.assertTrue(any(v.kind == "negative_side" for v in res_neg.violations))

        res_zero = certify_squares_in_square("zero", [(0.5, 0.5), (0.5, 0.5)], ["0", "0.5"])
        self.assertTrue(res_zero.certified_valid)
        self.assertEqual(res_zero.violations, ())

        res_nested = certify_squares_in_square(
            "nested",
            [(Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(1, 2))],
            [Fraction(4, 5), Fraction(1, 5)],
        )
        self.assertFalse(res_nested.certified_valid)
        overlaps = [v for v in res_nested.violations if v.kind == "square_overlap"]
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0].exact_excess, "1/25")
        self.assertAlmostEqual(overlaps[0].magnitude_approx, 0.2, places=15)


class TestTammesSphereCertifier(unittest.TestCase):
    def test_antipodal_and_orthogonal_pairs_satisfy_outward_bounds(self) -> None:
        res = certify_tammes_sphere("antipodal", [("1", "0", "0"), ("-1", "0", "0")])
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.score_lower_bound, 2.0)
        self.assertEqual(res.score_upper_bound, 2.0)

        # Regression: outward float64 bounds satisfy lo^2 <= 2 <= hi^2 for sqrt(2)
        res_orth = certify_tammes_sphere("orth", [("1", "0", "0"), ("0", "1", "0")])
        self.assertTrue(res_orth.certified_valid)
        self.assertLessEqual(Fraction(res_orth.score_lower_bound) ** 2, Fraction(2))
        self.assertGreaterEqual(Fraction(res_orth.score_upper_bound) ** 2, Fraction(2))

    def test_off_sphere_radial_error_propagated_and_clamped_to_2(self) -> None:
        # Regression: antipodal points slightly outside S^2 cannot exceed 2.0
        res = certify_tammes_sphere(
            "slightly-outside",
            [("1.0000000000004", "0", "0"), ("-1.0000000000004", "0", "0")],
        )
        self.assertTrue(res.certified_valid)
        self.assertLessEqual(res.score_lower_bound, 2.0)
        self.assertLessEqual(res.score_upper_bound, 2.0)

    def test_duplicate_points_on_sphere_rejected(self) -> None:
        # Regression: duplicate points must fail certification
        res = certify_tammes_sphere("dup", [("1", "0", "0"), ("1", "0", "0")])
        self.assertFalse(res.certified_valid)
        self.assertTrue(any(v.kind == "duplicate_points" for v in res.violations))

    def test_off_sphere_and_non_finite_points_flagged(self) -> None:
        res = certify_tammes_sphere(
            "off-sphere",
            [("1.001", "0", "0"), ("-1", "0", "0")],
            norm_tolerance=Fraction(1, 10**6),
        )
        self.assertFalse(res.certified_valid)
        self.assertTrue(any(v.kind == "sphere_norm_violation" for v in res.violations))

        res_inf = certify_tammes_sphere("inf-sphere", [(math.inf, 0.0, 0.0), (1.0, 0.0, 0.0)])
        self.assertFalse(res_inf.certified_valid)
        self.assertTrue(any(v.kind == "non_finite" for v in res_inf.violations))


class TestSafeNotebookAstExtractorAndCli(unittest.TestCase):
    def test_extracts_constructions_without_executing_hostile_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "pwned.txt"
            nb = {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            f"import pathlib; pathlib.Path({str(marker)!r}).write_text('owned')\n",
                            "centers_2 = np.array([[0.25, 0.5], [0.75, 0.5]])\n",
                            "radii_2 = np.array([0.25, 0.25000000000000001])\n",
                        ],
                    }
                ]
            }
            nb_path = Path(tmp) / "TA-99.ipynb"
            nb_path.write_text(json.dumps(nb), encoding="utf-8")

            results = audit_tao_notebook(nb_path)
            self.assertFalse(marker.exists(), "L3 extractor MUST NEVER execute notebook code!")
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].certified_valid)
            assert results[0].repair is not None
            self.assertTrue(results[0].repair.repaired_valid)

            # Directory mode & CLI integration
            dir_results = audit_tao_directory(Path(tmp))
            self.assertEqual(len(dir_results), 1)
            self.assertEqual(len(audit_tao_path(Path(tmp))), 1)

            out_json = Path(tmp) / "l3_out.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["certify", str(nb_path), "--format", "json", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["summary"]["passes_go_criterion_4"])
            self.assertEqual(payload["summary"]["invalidated"], 1)
            self.assertEqual(payload["summary"]["certified_repairs"], 1)

    def test_defeats_dos_and_malformed_notebook_payloads(self) -> None:
        # Regression: DoS (1e-100000000, nested list bomb, tuple dict keys) and malformed JSON
        with tempfile.TemporaryDirectory() as tmp:
            hostile_nb = {
                "cells": [
                    None,
                    {"cell_type": "code", "source": [123, None]},
                    {
                        "cell_type": "code",
                        "source": [
                            "centers_exp = [[1e-100000000, 0.5]]\n",
                            "radii_exp = [0.1]\n",
                            "centers_bomb = [[0, 0] * 100000] * 100000\n",
                            "tammes_tuple = {(1, 2): [[1, 0, 0], [-1, 0, 0]]}\n",
                        ],
                    },
                    {
                        "cell_type": "code",
                        "source": ["[" * 500 + "]" * 500 + "\n"],
                    },
                ]
            }
            p1 = Path(tmp) / "hostile.ipynb"
            p1.write_text(json.dumps(hostile_nb), encoding="utf-8")
            self.assertEqual(audit_tao_notebook(p1), [])

            p2 = Path(tmp) / "root_list.ipynb"
            p2.write_text("[]", encoding="utf-8")
            self.assertEqual(audit_tao_notebook(p2), [])


if __name__ == "__main__":
    unittest.main()
