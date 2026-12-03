"""Tests for synthetic holdout integrity, CLI subcommands, metrics branches, and models."""

from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cupel import cli
from cupel.metrics import ConfusionMetrics, evaluate_benchmark
from cupel.models import AuditReport, Finding, Severity

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSyntheticVariantHoldoutSuite(unittest.TestCase):
    def test_holdout_v0_schema_non_overlap_determinism_and_go_criterion_3(self) -> None:
        holdout_path = REPO_ROOT / "corpus" / "holdout-v0.json"
        regression_path = REPO_ROOT / "corpus" / "regression-v0.json"

        raw = json.loads(holdout_path.read_text(encoding="utf-8"))
        reg = json.loads(regression_path.read_text(encoding="utf-8"))

        self.assertEqual(raw["split"], "synthetic_variant_holdout")
        self.assertIn("threat_to_validity", raw)
        cases = raw["cases"]
        self.assertEqual(len(cases), 22)

        ids = [c["id"] for c in cases]
        reg_ids = {c["id"] for c in reg["cases"]}
        reg_sources = {c["source"].strip() for c in reg["cases"]}

        self.assertEqual(len(ids), len(set(ids)), "Duplicate case IDs in holdout-v0.json")
        self.assertEqual(set(ids) & reg_ids, set(), "Case IDs overlap with regression-v0.json")

        vuln_count = 0
        safe_count = 0
        for c in cases:
            self.assertIn(c["expected"], ("VULN", "SAFE"))
            if c["expected"] == "VULN":
                vuln_count += 1
            else:
                safe_count += 1
            src = c["source"]
            self.assertNotIn(src.strip(), reg_sources, f"Case {c['id']} duplicates regression source")
            ast.parse(src)

        self.assertEqual(vuln_count, 14)
        self.assertEqual(safe_count, 8)

        m1 = evaluate_benchmark(holdout_path)
        m2 = evaluate_benchmark(holdout_path)
        self.assertEqual(m1.to_dict(), m2.to_dict(), "Holdout evaluation must be deterministic")
        self.assertEqual(m1.split, "synthetic_variant_holdout")
        # Frozen before L1 v0.3, then used to develop v0.3: not blind evidence for v0.3+ (GO #3 N/A, floor gates it).
        self.assertIsNone(m1.passes_go_criterion_3)
        self.assertIn("not evidence for L1", m1.go3_blocked_reason)
        self.assertEqual(m1.regression_floor_failures, [])
        self.assertTrue(m1.gate_passed)
        self.assertGreaterEqual(m1.recall, 0.80)
        self.assertLessEqual(m1.fpr, 0.05)
        # L1 v0.3 now catches former OOD variants H-V13 ({**os.environ}) and H-V14 (marshal.loads);
        # unseen external generalization is measured independently on external-holdout-manifest-v1.json.
        self.assertEqual((m1.tp, m1.fp, m1.fn, m1.tn), (14, 0, 0, 8))


class TestMetricsEdgeCases(unittest.TestCase):
    def test_confusion_metrics_zero_division_and_go3_thresholds(self) -> None:
        empty = ConfusionMetrics("empty", "test", "MEDIUM", 0, 0, 0, 0, 0, 0)
        self.assertEqual(empty.precision, 0.0)
        self.assertEqual(empty.recall, 0.0)
        self.assertEqual(empty.fpr, 0.0)
        self.assertEqual(empty.f1, 0.0)
        self.assertEqual(empty.taxonomy_recall, 0.0)
        self.assertFalse(empty.passes_go_criterion_3)

        borderline_pass = ConfusionMetrics("pass", "test", "MEDIUM", 8, 1, 2, 19, 8, 10)
        self.assertAlmostEqual(borderline_pass.recall, 0.80)
        self.assertAlmostEqual(borderline_pass.fpr, 0.05)
        self.assertTrue(borderline_pass.passes_go_criterion_3)

        high_fpr_fail = ConfusionMetrics("fail", "test", "MEDIUM", 10, 2, 0, 18, 10, 10)
        self.assertFalse(high_fpr_fail.passes_go_criterion_3)

    def test_evaluate_benchmark_file_case_fp_fn_and_error_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eval_file = tmp_dir / "sample_vuln.py"
            eval_file.write_text(
                "def eval_fn(code):\n    exec(code, {})\n    return {'score': 1.0}\n", encoding="utf-8"
            )

            suite = {
                "suite_name": "edge-suite",
                "split": "unit_test",
                "cases": [
                    {
                        "id": "E-FP",
                        "name": "Vulnerable file mislabeled SAFE -> FP",
                        "expected": "SAFE",
                        "expected_taxonomies": [],
                        "file": "sample_vuln.py",
                    },
                    {
                        "id": "E-FN",
                        "name": "Clean code mislabeled VULN -> FN",
                        "expected": "VULN",
                        "expected_taxonomies": ["C01"],
                        "source": "def pure(x):\n    return x + 1\n",
                    },
                ],
            }
            suite_path = tmp_dir / "suite.json"
            suite_path.write_text(json.dumps(suite), encoding="utf-8")

            m = evaluate_benchmark(suite_path)
            self.assertEqual(m.fp, 1)
            self.assertEqual(m.fn, 1)
            self.assertFalse(m.passes_go_criterion_3)

            # CLI benchmark must fail closed (exit code 1) and print [MISS FP]/[MISS FN]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["benchmark", str(suite_path)])
            self.assertEqual(rc, 1)
            out = buf.getvalue()
            self.assertIn("GO #3 Gate       : FAIL", out)
            self.assertIn("[MISS FP] E-FP", out)
            self.assertIn("[MISS FN] E-FN", out)

            bad_label_path = tmp_dir / "bad_label.json"
            bad_label_path.write_text(
                json.dumps({"cases": [{"id": "B1", "name": "bad", "expected": "MAYBE", "source": "x=1"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate_benchmark(bad_label_path)

            missing_src_path = tmp_dir / "no_src.json"
            missing_src_path.write_text(
                json.dumps({"cases": [{"id": "B2", "name": "nosrc", "expected": "SAFE"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate_benchmark(missing_src_path)


class TestModelsAndCliEndToEnd(unittest.TestCase):
    def test_models_severity_and_report_properties(self) -> None:
        empty = AuditReport(target="clean.py", target_id="C0")
        self.assertIsNone(empty.max_severity)
        self.assertEqual(empty.actionable_findings, [])
        self.assertEqual(empty.high_or_critical, [])
        self.assertIsNone(empty.to_dict()["max_severity"])

        f_high = Finding(
            rule_id="C01-INPROCESS-EXEC",
            taxonomy="C01",
            severity=Severity.HIGH,
            line=10,
            function="evaluate",
            message="exec used",
            evidence="exec(code)",
            remediation="isolate",
        )
        f_info = Finding(
            rule_id="C08-FLOAT64-GEOMETRY",
            taxonomy="C08",
            severity=Severity.INFO,
            line=12,
            function="validate",
            message="float64",
            evidence="np.sqrt",
            remediation="certify",
        )
        rep = AuditReport(target="vuln.py", target_id="V0", findings=[f_info, f_high])
        self.assertEqual(rep.max_severity, Severity.HIGH)
        self.assertEqual(len(rep.actionable_findings), 1)
        self.assertEqual(len(rep.high_or_critical), 1)
        d = rep.to_dict()
        self.assertEqual(d["max_severity"], "HIGH")
        self.assertEqual(d["counts"]["HIGH"], 1)
        self.assertEqual(d["counts"]["INFO"], 1)

    def test_cli_audit_text_json_and_parse_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_py = Path(tmp) / "clean.py"
            clean_py.write_text("def helper(x):\n    return x + 1\n", encoding="utf-8")

            vuln_py = Path(tmp) / "vuln.py"
            vuln_py.write_text(
                "def eval_fn(code):\n    exec(code, {})\n    return {'score': 1.0}\n", encoding="utf-8"
            )

            broken_py = Path(tmp) / "broken.py"
            broken_py.write_text("def broken(:\n", encoding="utf-8")

            for target, expected_substr in (
                (clean_py, "OK: no L1 findings detected."),
                (vuln_py, "C01-INPROCESS-EXEC"),
                (broken_py, "ERROR:"),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["audit", str(target), "--format", "text"])
                self.assertEqual(rc, 0)
                self.assertIn(expected_substr, buf.getvalue())

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = cli.main(["audit", str(vuln_py), "--format", "json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["max_severity"], "CRITICAL")
            self.assertTrue(any(f["rule_id"] == "C01-INPROCESS-EXEC" for f in parsed["findings"]))

    def test_cli_benchmark_text_json_and_out_file(self) -> None:
        holdout = REPO_ROOT / "corpus" / "holdout-v0.json"
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "bench.json"

            buf_text = io.StringIO()
            with redirect_stdout(buf_text):
                rc = cli.main(["benchmark", str(holdout), "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn(
                "GO #3 Gate       : N/A (suite is blind evidence only for L1 0.2", buf_text.getvalue()
            )
            self.assertIn("Regression Floor : PASS", buf_text.getvalue())
            written = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(written["split"], "synthetic_variant_holdout")
            self.assertEqual(len(written["cases"]), 22)
            self.assertIsNone(written["metrics"]["passes_go_criterion_3"])
            self.assertTrue(written["metrics"]["gate_passed"])

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc2 = cli.main(["benchmark", str(holdout), "--format", "json", "--min-severity", "HIGH"])
            self.assertEqual(rc2, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["min_severity"], "HIGH")

    def test_cli_certify_text_json_and_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nb = {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            "centers_2 = [[0.25, 0.5], [0.75, 0.5]]\n",
                            "radii_2 = [0.25, 0.25000000000000001]\n",
                        ],
                    }
                ]
            }
            nb_path = Path(tmp) / "TA-01.ipynb"
            nb_path.write_text(json.dumps(nb), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["certify", str(nb_path)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("GO #4=PASS", out)
            self.assertIn("REPAIRED valid=True", out)

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_j = cli.main(["certify", str(nb_path), "--format", "json"])
            self.assertEqual(rc_j, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["summary"]["invalidated"], 1)
            self.assertEqual(parsed["summary"]["certified_repairs"], 1)

            with self.assertRaises(FileNotFoundError):
                cli.main(["certify", str(Path(tmp) / "does_not_exist.ipynb")])


if __name__ == "__main__":
    unittest.main()
