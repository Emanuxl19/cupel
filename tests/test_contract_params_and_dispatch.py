"""Tests for SPEC-019 contract parameters and registry-driven L3 dispatch (P3.1).

Covers ``[certification] params`` in ``problem.toml``, compile-time (fail-fast) validation of
params and objective against the chosen backend, byte-identical geometric artifact rejection
reasons through ``certify_artifact``, and end-to-end subprocess evaluation of the new exact
combinatorial certifiers.
"""

from __future__ import annotations

import ast
import json
import tempfile
import tomllib
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from test_exact_combinatorial_certifiers import STRASSEN

from cupel import spec_loader
from cupel.certifiers import CandidateArtifactError, CertificationContext, get_certificate_backend
from cupel.pipeline import (
    _dispatch_l3_certifier,
    compile_pipeline_config,
    evaluate_candidate,
    make_openevolve_evaluator,
)
from cupel.spec_loader import load_and_validate_spec, validate_spec_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"
BASE_TOML = REF_SPEC_PATH.read_text(encoding="utf-8")
CUBE4 = [[a, b, c, d] for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]


def make_spec_text(
    *,
    certifier: str = "interval_packing_v1",
    objective: str = "maximize",
    metric: str = "sum_radii",
    domain: str = "geometry.packing",
    params: str | None = None,
    required: bool = True,
) -> str:
    text = (
        BASE_TOML.replace('certifiers = ["interval_packing_v1"]', f'certifiers = ["{certifier}"]')
        .replace('objective = "maximize"', f'objective = "{objective}"')
        .replace('primary_metric = "sum_radii"', f'primary_metric = "{metric}"')
        .replace('domain = "geometry.packing"', f'domain = "{domain}"')
    )
    if not required:
        text = text.replace("required = true", "required = false")
    if params is not None:
        text = text.replace("auto_repair_ulps = 0", f"auto_repair_ulps = 0\nparams = {params}")
    return text


def cap_set_spec(params: str | None = "{ dimension = 4 }", objective: str = "maximize") -> str:
    return make_spec_text(
        certifier="exact_cap_set_v1",
        objective=objective,
        metric="cap_size",
        domain="combinatorics.cap_set",
        params=params,
    )


def matmul_spec(params: str | None = "{ n = 2, m = 2, p = 2 }", objective: str = "minimize") -> str:
    return make_spec_text(
        certifier="exact_matmul_tensor_v1",
        objective=objective,
        metric="rank",
        domain="algebra.matmul_tensor",
        params=params,
    )


class _TmpDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.write_bytes(text.encode("utf-8"))
        return path


class TestSpecCertificationParams(_TmpDirCase):
    def test_valid_params_are_stored_sorted_immutable_and_serializable(self) -> None:
        spec_path = self.write(
            "ok.toml",
            make_spec_text(
                params='{ dimension = 4, alpha = 0.5, label = "cap-v1", big = -9223372036854775808 }'
            ),
        )
        rep = load_and_validate_spec(spec_path)
        self.assertTrue(rep.valid, rep.issues)
        assert rep.spec is not None
        self.assertEqual(
            rep.spec.certification_params,
            (("alpha", 0.5), ("big", -(2**63)), ("dimension", 4), ("label", "cap-v1")),
        )
        self.assertIsInstance(rep.spec.certification_params, tuple)
        as_dict = rep.spec.to_dict()["certification_params"]
        self.assertEqual(as_dict, {"alpha": 0.5, "big": -(2**63), "dimension": 4, "label": "cap-v1"})
        json.dumps(rep.to_dict(), allow_nan=False)
        sub_table = self.write(
            "subtable.toml", make_spec_text() + "\n[certification.params]\ndimension = 4\n"
        )
        rep_sub = load_and_validate_spec(sub_table)
        self.assertTrue(rep_sub.valid, rep_sub.issues)
        assert rep_sub.spec is not None
        self.assertEqual(rep_sub.spec.certification_params, (("dimension", 4),))

    def test_absent_params_default_to_empty_tuple(self) -> None:
        rep = load_and_validate_spec(REF_SPEC_PATH)
        assert rep.spec is not None
        self.assertEqual(rep.spec.certification_params, ())

    def test_invalid_params_raise_spec_cert_params_high(self) -> None:
        too_many = "{ " + ", ".join(f"k{i} = {i}" for i in range(17)) + " }"
        sixteen = "{ " + ", ".join(f"k{i} = {i}" for i in range(16)) + " }"
        bad_values = (
            "{ dimension = true }",
            "{ dimension = nan }",
            "{ dimension = inf }",
            "{ dimension = -inf }",
            "{ dimension = [4] }",
            "{ dimension = { x = 1 } }",
            "{ dimension = 1979-05-27 }",
            "{ dimension = 9223372036854775808 }",
            '{ label = "has space" }',
            '{ label = "" }',
            '{ label = "' + "x" * 65 + '" }',
            '{ label = "tab\\there" }',
            "{ Dimension = 4 }",
            "{ 4dim = 4 }",
            "{ _dim = 4 }",
            '{ "dim-ension" = 4 }',
            "{ " + "d" * 33 + " = 4 }",
            too_many,
        )
        for params in bad_values:
            rep = load_and_validate_spec(self.write("bad.toml", make_spec_text(params=params)))
            self.assertFalse(rep.valid, f"params {params!r} must be rejected")
            codes = {(i.code, i.severity) for i in rep.issues}
            self.assertIn(("SPEC-CERT-PARAMS", "HIGH"), codes, f"params {params!r}: {rep.issues}")
        not_table = make_spec_text().replace(
            "auto_repair_ulps = 0", 'auto_repair_ulps = 0\nparams = "dimension=4"'
        )
        rep_nt = load_and_validate_spec(self.write("nt.toml", not_table))
        self.assertIn("SPEC-CERT-PARAMS", {i.code for i in rep_nt.issues})
        ok16 = load_and_validate_spec(self.write("ok16.toml", make_spec_text(params=sixteen)))
        self.assertTrue(ok16.valid, ok16.issues)
        ok_len = load_and_validate_spec(
            self.write("oklen.toml", make_spec_text(params="{ " + "d" * 32 + ' = "' + "x" * 64 + '" }'))
        )
        self.assertTrue(ok_len.valid, ok_len.issues)

    def test_validate_spec_dict_rejects_non_string_param_keys(self) -> None:
        data = tomllib.loads(make_spec_text())
        data["certification"]["params"] = {1: 2, "dimension": 4}
        rep = validate_spec_dict(data)
        self.assertFalse(rep.valid)
        self.assertIn("SPEC-CERT-PARAMS", {i.code for i in rep.issues})

    def test_oversized_param_string_is_rejected_before_the_token_scan(self) -> None:
        data = tomllib.loads(make_spec_text())
        data["certification"]["params"] = {"label": "x" * 10_000_000}
        spy = Mock(wraps=spec_loader._is_clean_token)
        with patch.object(spec_loader, "_is_clean_token", spy):
            rep = validate_spec_dict(data)
        self.assertEqual([i.code for i in rep.issues], ["SPEC-CERT-PARAMS"])
        self.assertTrue(spy.called)
        self.assertTrue(all(len(c.args[0]) < 1000 for c in spy.call_args_list if isinstance(c.args[0], str)))

    def test_long_keys_with_shared_prefix_are_rejected_before_sorting(self) -> None:
        prefix = "x" * 10_000_000
        data = tomllib.loads(make_spec_text())
        data["certification"]["params"] = {prefix + "a": 1, prefix + "b": 2, "dimension": 4}
        seen: list[int] = []

        def spy_sorted(iterable: Any, **kwargs: Any) -> list[Any]:
            out = sorted(iterable, **kwargs)
            seen.extend(len(x[0] if isinstance(x, tuple) else x) for x in out if isinstance(x, (str, tuple)))
            return out

        with patch.object(spec_loader, "sorted", spy_sorted, create=True):
            rep = validate_spec_dict(data)
        self.assertEqual([i.code for i in rep.issues], ["SPEC-CERT-PARAMS", "SPEC-CERT-PARAMS"])
        self.assertTrue(seen, "the spy must observe the module's sorted() calls")
        self.assertTrue(all(n < 1000 for n in seen), "no unbounded key may reach sorted()")

    def test_validate_spec_dict_param_edge_cases(self) -> None:
        def issues(params: Any, **extra: Any) -> list[Any]:
            data = tomllib.loads(make_spec_text())
            data["certification"]["params"] = params
            data["certification"].update(extra)
            return list(validate_spec_dict(data).issues)

        for bad in (["dimension", 4], "dimension=4", None, {"dim\n": 4}, {"dimension\n": 4}):
            self.assertIn("SPEC-CERT-PARAMS", {i.code for i in issues(bad)}, f"params {bad!r}")
        huge = issues({"x" * 100_000: 4})
        self.assertEqual([i.code for i in huge], ["SPEC-CERT-PARAMS"])
        self.assertLess(len(huge[0].message), 400)
        self.assertIn("100000 chars", huge[0].message)
        sibling = issues({"dimension": 4}, paramz={})
        self.assertEqual([(i.code, i.field) for i in sibling], [("SPEC-UNKNOWN-KEY", "certification.paramz")])


class TestCompileTimeBackendPolicy(_TmpDirCase):
    def assert_compile_rejects(self, spec_text: str, needle: str, **kwargs: Any) -> None:
        spec_path = self.write("spec.toml", spec_text)
        with self.assertRaises(ValueError) as cm:
            compile_pipeline_config(spec_path, **kwargs)
        self.assertIn(needle, str(cm.exception))
        with self.assertRaises(ValueError) as cm2:
            make_openevolve_evaluator(spec_path, **kwargs)
        self.assertIn(needle, str(cm2.exception))

    def test_valid_combinatorial_specs_compile(self) -> None:
        cap_cfg = compile_pipeline_config(self.write("cap.toml", cap_set_spec()), expected_items=1024)
        self.assertEqual(cap_cfg.certifier_name, "exact_cap_set_v1")
        mm_cfg = compile_pipeline_config(self.write("mm.toml", matmul_spec()), expected_items=512)
        self.assertEqual(mm_cfg.certifier_name, "exact_matmul_tensor_v1")

    def test_missing_or_out_of_range_params_rejected_at_compile_time(self) -> None:
        for params in (None, "{}", "{ dimension = 0 }", "{ dimension = 11 }", "{ dimension = 4, n = 2 }"):
            self.assert_compile_rejects(cap_set_spec(params), "invalid_spec_params:")
        for params in (None, "{ n = 2, m = 2 }", "{ n = 2, m = 2, p = 6 }", "{ n = 0, m = 2, p = 2 }"):
            self.assert_compile_rejects(matmul_spec(params), "invalid_spec_params:")

    def test_objective_mismatch_rejected_at_compile_time(self) -> None:
        self.assert_compile_rejects(cap_set_spec(objective="minimize"), "unsupported_spec_policy:")
        self.assert_compile_rejects(matmul_spec(objective="maximize"), "unsupported_spec_policy:")

    def test_geometric_backends_accept_no_params(self) -> None:
        self.assert_compile_rejects(make_spec_text(params="{ width = 2 }"), "invalid_spec_params:")

    def test_params_without_required_certification_are_rejected(self) -> None:
        spec_text = make_spec_text(domain="algebra.misc", params="{ dimension = 4 }", required=False).replace(
            'certifiers = ["interval_packing_v1"]', "certifiers = []"
        )
        self.assert_compile_rejects(spec_text, "invalid_spec_params:", host_scorer=lambda out: 1.0)

    def test_certifiers_listed_under_optional_certification_are_rejected(self) -> None:
        self.assert_compile_rejects(make_spec_text(certifier="does_not_exist"), "unsupported_certifier:")
        scorer = {"host_scorer": lambda out: 1.0}
        listed_but_never_run = (
            make_spec_text(certifier="does_not_exist", domain="algebra.misc", required=False),
            make_spec_text(domain="algebra.misc", required=False),
            # Review cycle 2 (F1): a registered certifier with missing params and an incompatible objective.
            make_spec_text(
                certifier="exact_cap_set_v1",
                objective="minimize",
                domain="combinatorics.cap_set",
                required=False,
            ),
        )
        for spec_text in listed_but_never_run:
            self.assert_compile_rejects(
                spec_text, "unsupported_spec_policy: certification.certifiers must be empty", **scorer
            )
        host_only = make_spec_text(domain="algebra.misc", required=False).replace(
            'certifiers = ["interval_packing_v1"]', "certifiers = []"
        )
        cfg = compile_pipeline_config(self.write("host.toml", host_only), host_scorer=lambda out: 1.0)
        self.assertIsNone(cfg.certifier_name)

    def test_expected_items_range_follows_backend_max_items(self) -> None:
        self.assert_compile_rejects(
            cap_set_spec(), "expected_items must be an int in [1, 1024]", expected_items=1025
        )
        self.assert_compile_rejects(
            matmul_spec(), "expected_items must be an int in [1, 512]", expected_items=513
        )
        self.assert_compile_rejects(
            make_spec_text(), "expected_items must be an int in [1, 500]", expected_items=501
        )

    def test_invalid_contract_never_executes_candidate(self) -> None:
        marker = self.tmp / "spy_ran.txt"
        spy = self.write(
            "spy.py",
            f"from pathlib import Path\n"
            f"def solve():\n"
            f"    Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
            f"    return {{'vectors': [[0, 0, 0, 0]]}}\n",
        )
        for spec_text in (
            cap_set_spec(None),
            cap_set_spec(objective="minimize"),
            matmul_spec("{ n = 9, m = 2, p = 2 }"),
        ):
            res = evaluate_candidate(spy, self.write("spec.toml", spec_text))
            self.assertFalse(res.ok)
            self.assertRegex(res.rejection_reason or "", r"\A(invalid_spec_params|unsupported_spec_policy): ")
        self.assertFalse(marker.exists(), "untrusted candidate must never run under an invalid contract")


class TestRegistryDispatch(_TmpDirCase):
    def test_pipeline_has_no_hard_coded_certifier_ids(self) -> None:
        source = (REPO_ROOT / "src" / "cupel" / "pipeline.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        literals = {
            n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        for backend_id in (
            "interval_packing_v1",
            "interval_squares_v1",
            "interval_tammes_v1",
            "exact_cap_set_v1",
            "exact_matmul_tensor_v1",
        ):
            self.assertNotIn(backend_id, literals, f"pipeline must dispatch {backend_id!r} via the registry")

    def test_geometric_artifact_rejections_are_byte_identical(self) -> None:
        circle = get_certificate_backend("interval_packing_v1")
        squares = get_certificate_backend("interval_squares_v1")
        tammes = get_certificate_backend("interval_tammes_v1")
        assert circle is not None and squares is not None and tammes is not None
        ctx = CertificationContext()
        cases: list[tuple[Any, Any, int | None, str]] = [
            (circle, [1, 2], None, "invalid_candidate_artifact: candidate output must be a JSON object"),
            (
                circle,
                {"centers": 1, "radii": []},
                None,
                "invalid_candidate_artifact: 'centers' and 'radii' must be JSON arrays",
            ),
            (
                squares,
                {"centers": [[0.5, 0.5]], "sides": [0.1, 0.2]},
                None,
                "invalid_candidate_artifact: mismatched lengths (1 centers vs 2 sides)",
            ),
            (
                circle,
                {"centers": [], "radii": []},
                None,
                "invalid_candidate_artifact: artifact must contain at least 1 item",
            ),
            (
                circle,
                {"centers": [[0.5, 0.5]] * 501, "radii": [0.1] * 501},
                None,
                "artifact_too_large: item count 501 exceeds safety cap 500",
            ),
            (
                circle,
                {"centers": [[0.5, 0.5]] * 2, "radii": [0.1] * 2},
                3,
                "cardinality_mismatch: expected 3 items, got 2",
            ),
            (
                circle,
                {"centers": [[0.5, 0.5], [0.5]], "radii": [0.1] * 2},
                None,
                "invalid_candidate_artifact: centers[1] must be a 2-element list",
            ),
            (
                circle,
                {"centers": [[0.5, True]], "radii": [0.1]},
                None,
                "invalid_candidate_artifact: centers[0] contains non-finite or non-numeric coordinate",
            ),
            (
                squares,
                {"centers": [[0.5, 0.5]], "sides": [float("nan")]},
                None,
                "invalid_candidate_artifact: sides[0] must be a finite number",
            ),
            (tammes, [1], None, "invalid_candidate_artifact: candidate output must be a JSON object"),
            (tammes, {"points": "abc"}, None, "invalid_candidate_artifact: 'points' must be a JSON array"),
            (
                tammes,
                {"points": [[0, 0, 1]]},
                None,
                "invalid_candidate_artifact: Tammes certification requires at least 2 points",
            ),
            (
                tammes,
                {"points": [[0, 0, 1]] * 501},
                None,
                "artifact_too_large: point count 501 exceeds safety cap 500",
            ),
            (tammes, {"points": [[0, 0, 1]] * 2}, 4, "cardinality_mismatch: expected 4 points, got 2"),
            (
                tammes,
                {"points": [[0, 0, 1], [0, 1]]},
                None,
                "invalid_candidate_artifact: points[1] must be a 3-element list",
            ),
            (
                tammes,
                {"points": [[0, 0, 1], [True, 0, 0]]},
                None,
                "invalid_candidate_artifact: points[1] contains non-finite or non-numeric coordinate",
            ),
        ]
        spec_text = {
            "interval_packing_v1": make_spec_text(),
            "interval_squares_v1": make_spec_text(certifier="interval_squares_v1", metric="sum_sides"),
            "interval_tammes_v1": make_spec_text(certifier="interval_tammes_v1", metric="min_distance"),
        }
        spec_paths = {bid: self.write(f"{bid}.toml", text) for bid, text in spec_text.items()}
        for backend, output, expected_items, message in cases:
            with self.assertRaises(CandidateArtifactError) as cm:
                backend.certify_artifact("t", output, CertificationContext(expected_items=expected_items))
            self.assertEqual(str(cm.exception), message)
            # Same bytes through the pipeline's registry dispatch and exception mapping.
            cfg = compile_pipeline_config(spec_paths[backend.backend_id], expected_items=expected_items)
            self.assertEqual(_dispatch_l3_certifier(cfg, output, can_repair=False), (None, message))
        ok = circle.certify_artifact("t", {"centers": [[0.5, 0.5]], "radii": [0.5]}, ctx)
        self.assertTrue(ok.certified_valid)
        for spec_key, body, message in (
            (
                "interval_packing_v1",
                "return {'centers': [[0.5, 0.5], [0.5]], 'radii': [0.1, 0.1]}",
                "invalid_candidate_artifact: centers[1] must be a 2-element list",
            ),
            (
                "interval_tammes_v1",
                "return {'points': [[0.0, 0.0, 1.0]]}",
                "invalid_candidate_artifact: Tammes certification requires at least 2 points",
            ),
        ):
            cand = self.write("geo_cand.py", f"def solve():\n    {body}\n")
            self.assertEqual(evaluate_candidate(cand, spec_paths[spec_key]).rejection_reason, message)

    def test_geometric_certify_artifact_rejects_context_params(self) -> None:
        for backend_id, output in (
            ("interval_packing_v1", {"centers": [[0.5, 0.5]], "radii": [0.5]}),
            ("interval_squares_v1", {"centers": [[0.5, 0.5]], "sides": [1.0]}),
            ("interval_tammes_v1", {"points": [[0, 0, 1], [0, 0, -1]]}),
        ):
            backend = get_certificate_backend(backend_id)
            assert backend is not None
            self.assertTrue(backend.certify_artifact("t", output, CertificationContext()).certified_valid)
            with self.assertRaises(ValueError) as cm:
                backend.certify_artifact("t", output, CertificationContext(params={"width": 2}))
            self.assertNotIsInstance(cm.exception, CandidateArtifactError)
            self.assertIn("accepts no certification.params", str(cm.exception))

    def test_geometric_certify_artifact_honors_context_dimensions_and_tolerance(self) -> None:
        circle = get_certificate_backend("interval_packing_v1")
        squares = get_certificate_backend("interval_squares_v1")
        tammes = get_certificate_backend("interval_tammes_v1")
        assert circle is not None and squares is not None and tammes is not None
        big = {"centers": [[1.0, 1.0]], "radii": [1.0]}
        self.assertFalse(circle.certify_artifact("t", big, CertificationContext()).certified_valid)
        wide = CertificationContext(width=Fraction(2), height=Fraction(2))
        self.assertTrue(circle.certify_artifact("t", big, wide).certified_valid)
        sq = {"centers": [[1.0, 1.0]], "sides": [2.0]}
        self.assertFalse(squares.certify_artifact("t", sq, CertificationContext()).certified_valid)
        self.assertTrue(
            squares.certify_artifact("t", sq, CertificationContext(side=Fraction(2))).certified_valid
        )
        off = {"points": [[0.0, 0.0, 1.0000000000004], [0.0, 0.0, -1.0]]}
        self.assertFalse(tammes.certify_artifact("t", off, CertificationContext()).certified_valid)
        loose = CertificationContext(norm_tolerance=Fraction(1, 10**11))
        self.assertTrue(tammes.certify_artifact("t", off, loose).certified_valid)
        overlap = {"centers": [[0.25, 0.5], [0.75, 0.5]], "radii": [0.25, 0.25000000000000006]}
        repaired = circle.certify_artifact("t", overlap, CertificationContext(repair=True))
        self.assertIsNotNone(repaired.repair)
        self.assertIsNone(circle.certify_artifact("t", overlap, CertificationContext()).repair)


class TestEndToEndCombinatorial(_TmpDirCase):
    def test_cap_set_candidate_score_comes_from_certifier(self) -> None:
        spec = self.write("cap.toml", cap_set_spec())
        forged = "'score': 999, 'dimension': 2, 'params': {'dimension': 2}, 'objective': 'minimize', 'expected_items': 1"
        cand = self.write("cap.py", f"def solve():\n    return {{'vectors': {CUBE4!r}, {forged}}}\n")
        res = evaluate_candidate(cand, spec, expected_items=16)
        self.assertTrue(res.ok, res)
        self.assertTrue(res.certified_valid)
        self.assertEqual(res.score, 16.0)
        self.assertEqual(res.score, res.score_lower_bound)
        self.assertEqual(res.to_openevolve_metrics()["cap_size"], 16.0)
        json.dumps(res.to_dict(), allow_nan=False)

    def test_cap_set_with_line_fails_certification(self) -> None:
        spec = self.write("cap.toml", cap_set_spec())
        cand = self.write("bad.py", f"def solve():\n    return {{'vectors': {[*CUBE4, [2, 2, 2, 2]]!r}}}\n")
        res = evaluate_candidate(cand, spec)
        self.assertFalse(res.ok)
        self.assertEqual(res.rejection_reason, "certification_failed")
        self.assertEqual({v["kind"] for v in res.violations}, {"collinear_triple"})
        wrong_dim = self.write("dim.py", "def solve():\n    return {'vectors': [[0, 1, 2]]}\n")
        res_dim = evaluate_candidate(wrong_dim, spec)
        self.assertEqual(
            res_dim.rejection_reason, "invalid_candidate_artifact: vectors[0] must be a list of 4 entries"
        )

    def test_strassen_candidate_scores_rank_with_minimize_objective(self) -> None:
        spec = self.write("mm.toml", matmul_spec())
        forged = (
            "'rank': 1, 'n': 1, 'm': 1, 'p': 1, 'params': {'n': 1, 'm': 1, 'p': 1}, 'objective': 'maximize'"
        )
        cand = self.write("strassen.py", f"def solve():\n    return {{'factors': {STRASSEN!r}, {forged}}}\n")
        res = evaluate_candidate(cand, spec, expected_items=7)
        self.assertTrue(res.ok, res)
        self.assertEqual(res.score, 7.0)
        self.assertEqual(res.score, res.score_upper_bound)
        evaluator = make_openevolve_evaluator(spec)
        # minimize: engine fitness is the decreasing projection 1/(1+rank); the raw rank stays in "rank".
        self.assertEqual(evaluator(cand), {"combined_score": 0.125, "certified": 1.0, "rank": 7.0})

    def test_engine_fitness_prefers_lower_rank_and_ranks_rejection_last(self) -> None:
        from test_exact_combinatorial_certifiers import naive_factors

        from cupel.adapters import make_shinkaevolve_evaluator

        spec = self.write("mm.toml", matmul_spec())
        cands = {
            "rank7": self.write("r7.py", f"def solve():\n    return {{'factors': {STRASSEN!r}}}\n"),
            "rank8": self.write(
                "r8.py", f"def solve():\n    return {{'factors': {naive_factors(2, 2, 2)!r}}}\n"
            ),
            "rejected": self.write(
                "bad.py",
                "def solve():\n    return {'factors': [[[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]]}\n",
            ),
        }
        oe = make_openevolve_evaluator(spec)
        sh = make_shinkaevolve_evaluator(spec)
        oe_fit = {k: oe(path)["combined_score"] for k, path in cands.items()}
        sh_out = {k: sh(path) for k, path in cands.items()}
        sh_fit = {k: out[0]["combined_score"] for k, out in sh_out.items()}
        for fit in (oe_fit, sh_fit):
            self.assertGreater(fit["rank7"], fit["rank8"])
            self.assertGreater(fit["rank8"], fit["rejected"])
            self.assertEqual(fit["rejected"], 0.0)
        self.assertEqual(sh_out["rank8"][0]["public"]["rank"], 8.0)
        self.assertEqual([out[1] for out in sh_out.values()], [True, True, False])

    def test_engine_fitness_projection_unit_cases(self) -> None:
        from cupel.pipeline import EvaluationResult

        def fitness(score: float, objective: str, ok: bool = True) -> float:
            return EvaluationResult(
                ok=ok,
                problem_id="p",
                candidate_path="c",
                primary_metric="m",
                score=score,
                score_lower_bound=score,
                score_upper_bound=score,
                certified_valid=ok,
                repaired=False,
                rejection_reason=None if ok else "x",
                duration_seconds=0.0,
                objective=objective,
            ).engine_fitness()

        self.assertEqual(fitness(-3.5, "maximize"), -3.5)  # maximize is unchanged
        self.assertEqual(fitness(7.0, "maximize"), 7.0)
        ordered = [-1e308, -2.0, -0.5, 0.0, 0.5, 7.0, 8.0, 1e300, 1.7e308]
        values = [fitness(s, "minimize") for s in ordered]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(len(set(values)), len(values))
        self.assertTrue(all(v > 0.0 and v < float("inf") for v in values))
        self.assertEqual(fitness(0.0, "minimize"), 1.0)
        self.assertEqual(fitness(7.0, "minimize", ok=False), 0.0)
        self.assertEqual(fitness(float("nan"), "minimize"), 0.0)

    def test_matmul_hostile_artifact_and_budget_rejections(self) -> None:
        spec = self.write("mm.toml", matmul_spec())
        floaty = self.write(
            "float.py",
            "def solve():\n    return {'factors': [[[0.5, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]]}\n",
        )
        res = evaluate_candidate(floaty, spec)
        self.assertFalse(res.ok)
        self.assertTrue(
            (res.rejection_reason or "").startswith("invalid_candidate_artifact: factors[0][0][0]")
        )
        spec5 = self.write("mm5.toml", matmul_spec("{ n = 5, m = 5, p = 5 }"))
        dos = self.write(
            "dos.py", "def solve():\n    return {'factors': [[[1] * 25, [1] * 25, [1] * 25]] * 129}\n"
        )
        res_dos = evaluate_candidate(dos, spec5)
        self.assertEqual(
            res_dos.rejection_reason, "artifact_too_large: tensor work 2015625 exceeds budget 2000000"
        )


if __name__ == "__main__":
    unittest.main()
