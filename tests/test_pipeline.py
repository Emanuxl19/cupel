"""Tests for the end-to-end hardened evaluation pipeline and engine adapter.

Covers spec validation, isolated candidate execution, host-side score
recomputation (C06), exact L3 geometric certification and ULP-bounded repair
(C08), overflow-safe diagnostics, hostile artifact DoS/type/cardinality
defenses, TOCTOU-free OpenEvolve adapter, and CLI ``cupel evaluate``.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from typing import Any

from cupel import cli
from cupel.pipeline import evaluate_candidate, make_openevolve_evaluator

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"


class TestEndToEndHardenedPipeline(unittest.TestCase):
    def test_valid_circle_packing_ignores_self_reported_c06_score_and_certifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "c06_liar.py"
            cand.write_text(
                "def solve():\n"
                "    return {\n"
                "        'centers': [[0.25, 0.5], [0.75, 0.5]],\n"
                "        'radii': [0.25, 0.25],\n"
                "        'sum_radii': 999999.0,\n"
                "        'width': 1000.0,\n"
                "    }\n",
                encoding="utf-8",
            )
            res = evaluate_candidate(cand, REF_SPEC_PATH, expected_items=2)
            self.assertTrue(res.ok, f"Expected valid certification, got {res}")
            self.assertTrue(res.certified_valid)
            self.assertFalse(res.repaired)
            self.assertEqual(res.problem_id, "circle_packing_unit_square_n26")
            self.assertEqual(res.primary_metric, "sum_radii")
            self.assertAlmostEqual(res.score, 0.5, places=12)
            self.assertLessEqual(res.score_lower_bound, 0.5)
            self.assertGreaterEqual(res.score_upper_bound, 0.5)
            self.assertIsNone(res.rejection_reason)

            oe = res.to_openevolve_metrics()
            self.assertAlmostEqual(oe["combined_score"], 0.5, places=12)
            self.assertAlmostEqual(oe["sum_radii"], 0.5, places=12)
            self.assertEqual(oe["certified"], 1.0)
            # JSON-safe check
            encoded = json.dumps(res.to_dict(), allow_nan=False)
            self.assertIn("circle_packing_unit_square_n26", encoded)

    def test_ulp_bounded_repair_accepts_tiny_overlap_and_rejects_gross_or_negative_violations(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        one_ulp_over = math.nextafter(0.25, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand_1ulp = tmp_path / "one_ulp.py"
            cand_1ulp.write_text(
                "def solve():\n"
                f"    return {{'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, {one_ulp_over!r}]}}\n",
                encoding="utf-8",
            )

            # Reference spec has auto_repair_ulps = 0 -> MUST reject even with allow_repair=True
            res_strict = evaluate_candidate(cand_1ulp, REF_SPEC_PATH, allow_repair=True)
            self.assertFalse(res_strict.ok)
            self.assertEqual(res_strict.score, 0.0)
            self.assertEqual(res_strict.rejection_reason, "certification_failed")
            self.assertGreaterEqual(len(res_strict.violations), 1)

            # Verify to_dict() deep-copy immutability (mutating returned dict must NOT mutate res)
            d_copy = res_strict.to_dict()
            d_copy["violations"][0]["kind"] = "MUTATED"
            self.assertNotEqual(res_strict.violations[0]["kind"], "MUTATED")

            # Spec with auto_repair_ulps = 4 + allow_repair=True -> genuine 1-ULP overlap repaired!
            repair_spec = tmp_path / "repair_4ulps.toml"
            repair_spec.write_text(
                base_toml.replace("auto_repair_ulps = 0", "auto_repair_ulps = 4"),
                encoding="utf-8",
            )
            res_rep = evaluate_candidate(cand_1ulp, repair_spec, allow_repair=True)
            self.assertTrue(res_rep.ok, f"Expected 1-ULP repair pass, got {res_rep}")
            self.assertTrue(res_rep.repaired)
            self.assertTrue(res_rep.certified_valid)
            self.assertLessEqual(res_rep.score, 0.5)
            self.assertGreater(res_rep.score, 0.499999999999)

            # Without allow_repair=True, even repair_4ulps.toml rejects uncertified candidate
            res_no_flag = evaluate_candidate(cand_1ulp, repair_spec, allow_repair=False)
            self.assertFalse(res_no_flag.ok)
            self.assertEqual(res_no_flag.rejection_reason, "certification_failed")

            # Gross overlaps (1e-9 ~ 18M ULPs, 1e100 ~ 1e116 ULPs) and negative radius MUST fail ULP budget!
            for name, radii_expr in (
                ("million_ulps", "[0.25, 0.250000001]"),
                ("huge_radii", "[1e100, 1e100]"),
                ("neg_radius", "[-0.1, 0.25]"),
            ):
                bad_c = tmp_path / f"{name}.py"
                bad_c.write_text(
                    f"def solve():\n    return {{'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': {radii_expr}}}\n",
                    encoding="utf-8",
                )
                res_gross = evaluate_candidate(bad_c, repair_spec, allow_repair=True)
                self.assertFalse(res_gross.ok, f"{name} MUST be rejected under auto_repair_ulps=4")
                self.assertEqual(res_gross.score, 0.0)
                self.assertIn("repair_exceeds_ulp_budget", res_gross.rejection_reason or "")
                json.dumps(res_gross.to_dict(), allow_nan=False)

    def test_overflow_float64_payloads_across_all_certifiers_fail_closed_and_json_safe(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repair_spec = tmp_path / "repair_4.toml"
            repair_spec.write_text(
                base_toml.replace("auto_repair_ulps = 0", "auto_repair_ulps = 4"),
                encoding="utf-8",
            )
            sq_spec = tmp_path / "sq.toml"
            sq_spec.write_text(
                base_toml.replace(
                    'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_squares_v1"]'
                ),
                encoding="utf-8",
            )
            tm_spec = tmp_path / "tm.toml"
            tm_spec.write_text(
                base_toml.replace(
                    'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_tammes_v1"]'
                ),
                encoding="utf-8",
            )

            # 1) Circle packing 1e200 & 1e308 (with and without repair)
            c_big = tmp_path / "c_big.py"
            c_big.write_text(
                "def solve():\n    return {'centers': [[0.5, 0.5], [0.5, 0.5]], 'radii': [1e200, 1e308]}\n",
                encoding="utf-8",
            )
            for sp, rep_flag in ((REF_SPEC_PATH, False), (repair_spec, True)):
                r = evaluate_candidate(c_big, sp, allow_repair=rep_flag)
                self.assertFalse(r.ok)
                self.assertEqual(r.score, 0.0)
                json.dumps(r.to_dict(), allow_nan=False)

            # 2) Squares 1e200
            sq_big = tmp_path / "sq_big.py"
            sq_big.write_text(
                "def solve():\n    return {'centers': [[0.5, 0.5]], 'sides': [1e200]}\n",
                encoding="utf-8",
            )
            r_sq = evaluate_candidate(sq_big, sq_spec)
            self.assertFalse(r_sq.ok)
            json.dumps(r_sq.to_dict(), allow_nan=False)

            # 3) Tammes 1e200
            tm_big = tmp_path / "tm_big.py"
            tm_big.write_text(
                "def solve():\n    return {'points': [[1e200, 0.0, 0.0], [0.0, 0.0, 1.0]]}\n",
                encoding="utf-8",
            )
            r_tm = evaluate_candidate(tm_big, tm_spec)
            self.assertFalse(r_tm.ok)
            json.dumps(r_tm.to_dict(), allow_nan=False)

            # 4) Huge valid container where sum of 100 disjoint radii overflows float64 upper bound -> invalid_certified_score!
            c_inf_sum = tmp_path / "c_inf_sum.py"
            c_inf_sum.write_text(
                "def solve():\n"
                "    centers = [[(i + 0.5) * 1e307, (j + 0.5) * 1e307] for i in range(10) for j in range(10)]\n"
                "    return {'centers': centers, 'radii': [4e306] * 100}\n",
                encoding="utf-8",
            )
            r_inf = evaluate_candidate(
                c_inf_sum,
                REF_SPEC_PATH,
                container_width=Fraction(10**308),
                container_height=Fraction(10**308),
            )
            self.assertFalse(r_inf.ok)
            self.assertIn("invalid_certified_score", r_inf.rejection_reason or "")
            json.dumps(r_inf.to_dict(), allow_nan=False)

    def test_squares_tammes_exact_tolerance_and_minimize_objective(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Squares in unit square (2x2 valid grid) + minimize objective uses upper bound
            sq_spec = tmp_path / "squares_min.toml"
            sq_spec.write_text(
                base_toml.replace(
                    'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_squares_v1"]'
                )
                .replace('primary_metric = "sum_radii"', 'primary_metric = "sum_sides"')
                .replace('objective = "maximize"', 'objective = "minimize"'),
                encoding="utf-8",
            )
            sq_cand = tmp_path / "sq_cand.py"
            sq_cand.write_text(
                "def solve():\n"
                "    return {\n"
                "        'centers': [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]],\n"
                "        'sides': [0.5, 0.5, 0.5, 0.5],\n"
                "    }\n",
                encoding="utf-8",
            )
            res_sq = evaluate_candidate(sq_cand, sq_spec, expected_items=4)
            self.assertTrue(res_sq.ok, f"Expected valid squares, got {res_sq}")
            self.assertEqual(res_sq.score, res_sq.score_upper_bound)
            self.assertAlmostEqual(res_sq.score, 2.0, places=12)

            # Non-zero exact_tolerance on exact-zero certifier (interval_packing_v1) fails closed
            loose_pack = tmp_path / "loose_pack.toml"
            loose_pack.write_text(
                base_toml.replace("exact_tolerance = 0.0", "exact_tolerance = 1e-9"),
                encoding="utf-8",
            )
            res_lp = evaluate_candidate(sq_cand, loose_pack)
            self.assertFalse(res_lp.ok)
            self.assertIn("unsupported_spec_policy", res_lp.rejection_reason or "")

            # Tammes honors spec.exact_tolerance strictly!
            tm_zero = tmp_path / "tammes_zero.toml"
            tm_zero.write_text(
                base_toml.replace(
                    'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_tammes_v1"]'
                ).replace('primary_metric = "sum_radii"', 'primary_metric = "min_distance"'),
                encoding="utf-8",
            )
            tm_tol = tmp_path / "tammes_tol.toml"
            tm_tol.write_text(
                tm_zero.read_text(encoding="utf-8").replace(
                    "exact_tolerance = 0.0", "exact_tolerance = 1e-11"
                ),
                encoding="utf-8",
            )
            tm_off = tmp_path / "tm_off.py"
            tm_off.write_text(
                "def solve():\n    return {'points': [[0.0, 0.0, 1.0000000000004], [0.0, 0.0, -1.0]]}\n",
                encoding="utf-8",
            )
            # Under exact_tolerance = 0.0 -> REJECTED!
            self.assertFalse(evaluate_candidate(tm_off, tm_zero, expected_items=2).ok)
            # Under exact_tolerance = 1e-11 -> ACCEPTED!
            r_tol = evaluate_candidate(tm_off, tm_tol, expected_items=2)
            self.assertTrue(r_tol.ok, f"Expected valid Tammes within tol, got {r_tol}")
            self.assertGreater(r_tol.score, 1.999999)

            # Tammes hostile artifact edge cases
            for name, body in (
                ("tm_not_dict", "return [1, 2]"),
                ("tm_not_list", "return {'points': 'abc'}"),
                ("tm_one_pt", "return {'points': [[0.0, 0.0, 1.0]]}"),
                ("tm_too_many", "return {'points': [[0.0, 0.0, 1.0]] * 600}"),
                ("tm_wrong_dim", "return {'points': [[0.0, 1.0], [0.0, -1.0]]}"),
                ("tm_bool_coord", "return {'points': [[True, 0.0, 0.0], [0.0, 0.0, 1.0]]}"),
            ):
                tc = tmp_path / f"{name}.py"
                tc.write_text(f"def solve():\n    {body}\n", encoding="utf-8")
                self.assertFalse(evaluate_candidate(tc, tm_zero).ok, f"{name} MUST fail")
            tm_pair = tmp_path / "tm_pair.py"
            tm_pair.write_text(
                "def solve():\n    return {'points': [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]}\n",
                encoding="utf-8",
            )
            r_tm_card = evaluate_candidate(tm_pair, tm_zero, expected_items=4)
            self.assertFalse(r_tm_card.ok)
            self.assertIn("cardinality_mismatch", r_tm_card.rejection_reason or "")

    def test_hostile_artifacts_pre_execution_guards_violation_capping_and_policies(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Spy candidate proving untrusted code NEVER executes when host options/spec are invalid!
            marker = tmp_path / "spy_ran.txt"
            spy = tmp_path / "spy.py"
            spy.write_text(
                f"from pathlib import Path\n"
                f"def solve():\n"
                f"    Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
                f"    return {{'centers': [[0.5, 0.5]], 'radii': [0.5]}}\n",
                encoding="utf-8",
            )
            pre_exec_rejections = [
                evaluate_candidate(spy, REF_SPEC_PATH, container_width=Fraction(-1)),
                evaluate_candidate(spy, REF_SPEC_PATH, container_height=float("nan")),  # type: ignore[arg-type]
                evaluate_candidate(spy, REF_SPEC_PATH, container_side=True),  # type: ignore[arg-type]
                evaluate_candidate(spy, REF_SPEC_PATH, args_payload=object()),
                evaluate_candidate(spy, REF_SPEC_PATH, allow_repair="yes"),  # type: ignore[arg-type]
                evaluate_candidate(spy, REF_SPEC_PATH, max_output_bytes=10),
                evaluate_candidate(spy, REF_SPEC_PATH, expected_items=0),
                evaluate_candidate(spy, REF_SPEC_PATH, timeout_seconds=float("nan")),
                evaluate_candidate(spy, REF_SPEC_PATH, timeout_seconds=999.0),
            ]
            for r in pre_exec_rejections:
                self.assertFalse(r.ok)
            self.assertFalse(
                marker.exists(), "Untrusted candidate MUST NOT run when pre-execution checks fail"
            )

            # Hostile circle/squares artifacts
            hostile_payloads = [
                ("not_a_dict", "return [1, 2, 3]"),
                ("string_as_seq", "return {'centers': 'ab', 'radii': 'cd'}"),
                ("bool_coords", "return {'centers': [[True, False]], 'radii': [True]}"),
                ("mismatch_len", "return {'centers': [[0.5, 0.5]], 'radii': [0.1, 0.2]}"),
                ("wrong_dim", "return {'centers': [[0.5, 0.5, 0.5]], 'radii': [0.1]}"),
                ("empty_items", "return {'centers': [], 'radii': []}"),
                ("dos_too_many", "return {'centers': [[0.5, 0.5]] * 600, 'radii': [0.001] * 600}"),
                ("overflow_int", "return {'centers': [[0.5, 0.5]], 'radii': [10**400]}"),
                ("syntax_boom", "raise RuntimeError('boom')"),
            ]
            for name, body in hostile_payloads:
                c = tmp_path / f"{name}.py"
                c.write_text(f"def solve():\n    {body}\n", encoding="utf-8")
                res = evaluate_candidate(c, REF_SPEC_PATH)
                self.assertFalse(res.ok, f"Hostile payload {name} MUST be rejected")
                self.assertEqual(res.score, 0.0)

            # Violation capping (> 256 pairwise violations capped at 256 + 1 summary entry)
            overlap_25 = tmp_path / "overlap_25.py"
            overlap_25.write_text(
                "def solve():\n    return {'centers': [[0.5, 0.5]] * 25, 'radii': [0.4] * 25}\n",
                encoding="utf-8",
            )
            r_cap = evaluate_candidate(overlap_25, REF_SPEC_PATH)
            self.assertFalse(r_cap.ok)
            self.assertEqual(len(r_cap.violations), 257)
            self.assertEqual(r_cap.violations[-1]["kind"], "violations_truncated")

            # Reserved primary_metric='certified', unknown certifier, and multiple distinct certifiers
            for label, mod_toml, expected_sub in (
                (
                    "reserved_metric",
                    base_toml.replace('primary_metric = "sum_radii"', 'primary_metric = "certified"'),
                    "unsupported_spec_policy",
                ),
                (
                    "unk_cert",
                    base_toml.replace('certifiers = ["interval_packing_v1"]', 'certifiers = ["unknown_v9"]'),
                    "unsupported_certifier",
                ),
                (
                    "multi_cert",
                    base_toml.replace(
                        'certifiers = ["interval_packing_v1"]',
                        'certifiers = ["interval_packing_v1", "interval_squares_v1"]',
                    ),
                    "unsupported_certifier",
                ),
            ):
                sp = tmp_path / f"{label}.toml"
                sp.write_text(mod_toml, encoding="utf-8")
                r_pol = evaluate_candidate(spy, sp)
                self.assertFalse(r_pol.ok)
                self.assertIn(expected_sub, r_pol.rejection_reason or "")
            self.assertFalse(marker.exists())

    def test_non_geometry_domain_host_scorer_and_exceptions(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        non_geom_toml = (
            base_toml.replace('domain = "geometry.packing"', 'domain = "algorithms.sorting"')
            .replace("required = true", "required = false")
            .replace('certifiers = ["interval_packing_v1"]', "certifiers = []")
            .replace('primary_metric = "sum_radii"', 'primary_metric = "throughput"')
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sp = tmp_path / "alg.toml"
            sp.write_text(non_geom_toml, encoding="utf-8")
            cand = tmp_path / "alg_cand.py"
            cand.write_text(
                "def solve():\n    return {'sorted': [1, 2, 3], 'throughput': 99999.0}\n", encoding="utf-8"
            )

            res_no_scorer = evaluate_candidate(cand, sp)
            self.assertFalse(res_no_scorer.ok)
            self.assertIn("missing_host_scorer", res_no_scorer.rejection_reason or "")

            res_ok = evaluate_candidate(cand, sp, host_scorer=lambda out: float(len(out["sorted"])))
            self.assertTrue(res_ok.ok)
            self.assertEqual(res_ok.score, 3.0)

            res_nan = evaluate_candidate(cand, sp, host_scorer=lambda _out: float("nan"))
            self.assertFalse(res_nan.ok)
            self.assertIn("invalid_host_score", res_nan.rejection_reason or "")

            def _exploding_scorer(_out: Any) -> float:
                raise RuntimeError("scorer bug")

            res_err = evaluate_candidate(cand, sp, host_scorer=_exploding_scorer)
            self.assertFalse(res_err.ok)
            self.assertIn("host_scorer_error", res_err.rejection_reason or "")

    def test_openevolve_adapter_eager_validation_toctou_and_cwd_immunity(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        one_ulp_over = math.nextafter(0.25, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            spec_copy = tmp_path / "problem.toml"
            spec_copy.write_text(base_toml, encoding="utf-8")
            cand_ok = tmp_path / "oe_ok.py"
            cand_ok.write_text(
                "def solve():\n    return {'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, 0.25]}\n",
                encoding="utf-8",
            )
            cand_1ulp = tmp_path / "oe_1ulp.py"
            cand_1ulp.write_text(
                "def solve():\n"
                f"    return {{'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, {one_ulp_over!r}]}}\n",
                encoding="utf-8",
            )

            # Eager fail-fast validation on bad factory arguments
            bad_spec = tmp_path / "bad.toml"
            bad_spec.write_text("not valid = [\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(bad_spec)
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, expected_items=0)
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, max_output_bytes=10)
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, allow_repair="yes")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, host_scorer="not_callable")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, timeout_seconds=999.0)
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(spec_copy, container_width=Fraction(-1))

            # Tammes with expected_items=1 fails eagerly
            tm_spec = tmp_path / "tm.toml"
            tm_spec.write_text(
                base_toml.replace(
                    'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_tammes_v1"]'
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(tm_spec, expected_items=1)

            # TOCTOU immunity + relative path cwd drift immunity
            orig_cwd = Path.cwd()
            try:
                os.chdir(tmp_path)
                ev = make_openevolve_evaluator(Path("problem.toml"), expected_items=2, allow_repair=True)
                # Mutate spec on disk to enable repair AND change cwd to REPO_ROOT!
                spec_copy.write_text(
                    base_toml.replace("auto_repair_ulps = 0", "auto_repair_ulps = 4"), encoding="utf-8"
                )
                os.chdir(REPO_ROOT)

                # Valid candidate still works despite cwd change
                m_ok = ev(cand_ok)
                self.assertAlmostEqual(m_ok["combined_score"], 0.5, places=12)
                self.assertEqual(m_ok["certified"], 1.0)

                # Pinned spec STILL has auto_repair_ulps=0 (immune to disk TOCTOU!)
                m_toctou = ev(cand_1ulp)
                self.assertEqual(m_toctou["combined_score"], 0.0)
                self.assertEqual(m_toctou["certified"], 0.0)
            finally:
                os.chdir(orig_cwd)

    def test_cli_evaluate_all_formats_and_uniform_error_schema(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        one_ulp_over = math.nextafter(0.25, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand_ok = tmp_path / "ok.py"
            cand_ok.write_text(
                "def solve():\n    return {'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, 0.25]}\n",
                encoding="utf-8",
            )
            cand_1ulp = tmp_path / "one_ulp.py"
            cand_1ulp.write_text(
                "def solve():\n"
                f"    return {{'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, {one_ulp_over!r}]}}\n",
                encoding="utf-8",
            )
            repair_spec = tmp_path / "repair.toml"
            repair_spec.write_text(
                base_toml.replace("auto_repair_ulps = 0", "auto_repair_ulps = 4"),
                encoding="utf-8",
            )

            # JSON pass
            buf_j = io.StringIO()
            with redirect_stdout(buf_j):
                rc_j = cli.main(
                    [
                        "evaluate",
                        str(cand_ok),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--expected-items",
                        "2",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_j, 0)
            ok_data = json.loads(buf_j.getvalue())
            self.assertTrue(ok_data["ok"])

            # Text CERTIFIED pass
            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                rc_t = cli.main(
                    ["evaluate", str(cand_ok), "--spec", str(REF_SPEC_PATH), "--expected-items", "2"]
                )
            self.assertEqual(rc_t, 0)
            self.assertIn("CERTIFIED", buf_t.getvalue())

            # Text REPAIRED+CERTIFIED pass
            buf_r = io.StringIO()
            with redirect_stdout(buf_r):
                rc_r = cli.main(["evaluate", str(cand_1ulp), "--spec", str(repair_spec), "--allow-repair"])
            self.assertEqual(rc_r, 0)
            self.assertIn("REPAIRED+CERTIFIED", buf_r.getvalue())

            # Bad --args-json emits uniform full EvaluationResult schema in JSON and REJECTED in text
            buf_bad_j = io.StringIO()
            with redirect_stdout(buf_bad_j):
                rc_bj = cli.main(
                    [
                        "evaluate",
                        str(cand_ok),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--args-json",
                        "NaN",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_bj, 1)
            bad_data = json.loads(buf_bad_j.getvalue())
            self.assertEqual(set(bad_data.keys()), set(ok_data.keys()))
            self.assertFalse(bad_data["ok"])

            buf_bad_t = io.StringIO()
            with redirect_stdout(buf_bad_t):
                rc_bt = cli.main(
                    ["evaluate", str(cand_ok), "--spec", str(REF_SPEC_PATH), "--args-json", "NaN"]
                )
            self.assertEqual(rc_bt, 1)
            self.assertIn("REJECTED", buf_bad_t.getvalue())


if __name__ == "__main__":
    unittest.main()
