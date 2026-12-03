"""Tests for P1.2 engine adapters (OpenEvolve, ShinkaEvolve) and overhead benchmark."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cupel
from cupel import cli
from cupel.adapters import (
    OpenEvolveAdapter,
    ShinkaEvolveAdapter,
    _format_shinka_result,
    hardened_evaluator,
    make_shinkaevolve_evaluator,
)
from cupel.overhead import run_overhead_benchmark
from cupel.pipeline import EvaluationResult
from cupel.protocols import EvaluatorAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"


class TestEngineAdapters(unittest.TestCase):
    def _write_candidates(self, tmp_path: Path) -> tuple[Path, Path]:
        good = tmp_path / "good_cand.py"
        good.write_text(
            "def solve():\n"
            "    return {'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, 0.25], 'sum_radii': 999999.0}\n",
            encoding="utf-8",
        )
        bad = tmp_path / "bad_cand.py"
        bad.write_text(
            "def solve():\n"
            "    return {'centers': [[0.25, 0.5], [0.30, 0.5]], 'radii': [0.25, 0.25], 'sum_radii': 999999.0}\n",
            encoding="utf-8",
        )
        return good, bad

    def test_openevolve_and_shinkaevolve_adapters_conform_and_recompute_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = self._write_candidates(Path(tmp))

            oe = hardened_evaluator(REF_SPEC_PATH, engine="openevolve", expected_items=2)
            self.assertIsInstance(oe, OpenEvolveAdapter)
            self.assertIsInstance(oe, EvaluatorAdapter)
            self.assertEqual(oe.engine_name, "openevolve")
            self.assertIs(cupel.hardened_evaluator, hardened_evaluator)

            oe_good = oe(good)
            self.assertAlmostEqual(oe_good["combined_score"], 0.5, places=12)
            self.assertAlmostEqual(oe_good["sum_radii"], 0.5, places=12)
            self.assertEqual(oe_good["certified"], 1.0)
            json.dumps(oe_good, allow_nan=False)

            oe_bad = oe(bad)
            self.assertEqual(oe_bad["combined_score"], 0.0)
            self.assertEqual(oe_bad["certified"], 0.0)

            sh = hardened_evaluator(REF_SPEC_PATH, engine="shinkaevolve", expected_items=2)
            self.assertIsInstance(sh, ShinkaEvolveAdapter)
            self.assertIsInstance(sh, EvaluatorAdapter)
            self.assertEqual(sh.engine_name, "shinkaevolve")

            # EvaluatorAdapter.__call__ returns finite dict[str, float]
            sh_flat = sh(good)
            self.assertAlmostEqual(sh_flat["combined_score"], 0.5, places=12)

            # Native ShinkaEvolve (metrics, correct) tuple contract
            sh_fn = make_shinkaevolve_evaluator(REF_SPEC_PATH, expected_items=2)
            metrics_ok, correct_ok = sh_fn(good)
            self.assertTrue(correct_ok)
            self.assertAlmostEqual(metrics_ok["combined_score"], 0.5, places=12)
            self.assertTrue(metrics_ok["public"]["certified"])
            self.assertEqual(metrics_ok["private"]["violation_count"], 0)
            json.dumps(metrics_ok, allow_nan=False)

            metrics_bad, correct_bad = sh_fn(bad)
            self.assertFalse(correct_bad)
            self.assertEqual(metrics_bad["combined_score"], 0.0)
            self.assertFalse(metrics_bad["public"]["certified"])
            self.assertGreater(metrics_bad["private"]["violation_count"], 0)
            self.assertTrue(metrics_bad["private"]["rejection_reason"])
            self.assertTrue(metrics_bad["text_feedback"])
            json.dumps(metrics_bad, allow_nan=False)

    def test_adapters_are_eagerly_validated_and_toctou_immune(self) -> None:
        with self.assertRaises(ValueError):
            hardened_evaluator(REF_SPEC_PATH, engine="unknown_engine")
        with self.assertRaises(ValueError):
            make_shinkaevolve_evaluator(REF_SPEC_PATH, sandbox_mode="container", container_image="-evil")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            spec_copy = tmp_path / "spec.toml"
            shutil.copy2(REF_SPEC_PATH, spec_copy)
            good, _ = self._write_candidates(tmp_path)

            sh_fn = make_shinkaevolve_evaluator(spec_copy, expected_items=2)
            oe_ad = hardened_evaluator(spec_copy, engine="openevolve", expected_items=2)
            spec_copy.unlink()  # Delete spec after construction -> must remain unaffected!
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp_path)
                metrics, ok = sh_fn(good)
                oe_out = oe_ad(good)
            finally:
                os.chdir(orig_cwd)
            self.assertTrue(ok)
            self.assertAlmostEqual(metrics["combined_score"], 0.5, places=12)
            self.assertAlmostEqual(oe_out["combined_score"], 0.5, places=12)

    def test_shinka_adapter_non_certified_host_scorer_and_reserved_repaired_metric(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1) primary_metric = "repaired" MUST be rejected by policy
            repaired_spec = tmp_path / "repaired_metric.toml"
            repaired_spec.write_text(
                base_toml.replace('primary_metric = "sum_radii"', 'primary_metric = "repaired"'),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                make_shinkaevolve_evaluator(repaired_spec)

            # 2) Direct _format_shinka_result must never clobber 'repaired' or emit True when certified_valid=False
            fake_res = EvaluationResult(
                ok=True,
                problem_id="",
                candidate_path="c.py",
                primary_metric="repaired",
                score=10**400,  # type: ignore[arg-type]
                score_lower_bound=0.0,
                score_upper_bound=0.0,
                certified_valid=False,
                repaired=False,
                rejection_reason=None,
                duration_seconds=0.1,
            )
            fmt_metrics, fmt_ok = _format_shinka_result(fake_res)
            self.assertFalse(fmt_ok)
            self.assertIs(fmt_metrics["public"]["repaired"], False)
            self.assertEqual(fmt_metrics["combined_score"], 0.0)

            # 3) Non-certified host_scorer spec (certification.required = false) returns ok=True
            non_cert_spec = tmp_path / "custom_host.toml"
            non_cert_spec.write_text(
                base_toml.replace('domain = "geometry.packing"', 'domain = "optimization.custom"')
                .replace("required = true", "required = false")
                .replace('certifiers = ["interval_packing_v1"]', "certifiers = []"),
                encoding="utf-8",
            )
            cand = tmp_path / "c.py"
            cand.write_text("def solve():\n    return {'x': 7.0}\n", encoding="utf-8")
            sh_custom = make_shinkaevolve_evaluator(
                non_cert_spec, host_scorer=lambda out: float(out["x"]) * 2.0
            )
            c_metrics, c_ok = sh_custom(cand)
            self.assertTrue(c_ok)
            self.assertAlmostEqual(c_metrics["combined_score"], 14.0, places=9)


class TestOverheadBenchmarkAndCLI(unittest.TestCase):
    def test_rejects_invalid_overhead_parameters(self) -> None:
        bad_cases: list[dict[str, object]] = [
            {"trials": 0},
            {"trials": 101},
            {"trials": True},
            {"warmup": -1},
            {"warmup": 11},
            {"warmup": False},
            {"workloads_ms": ()},
            {"workloads_ms": (-1.0,)},
            {"workloads_ms": (True,)},
            {"workloads_ms": (float("nan"),)},
            {"workloads_ms": (6000.0,)},
            {"workloads_ms": tuple(float(i) for i in range(11))},
            {"modes": ()},
            {"modes": ("bogus",)},
            {"modes": "subprocess"},
            {"container_image": "-evil", "workloads_ms": (500.0,), "trials": 1, "warmup": 0},
            {"memory_mb": 16, "workloads_ms": (500.0,), "trials": 1, "warmup": 0},
            {"pids_limit": 2, "workloads_ms": (500.0,), "trials": 1, "warmup": 0},
            {"timeout_seconds": float("nan"), "workloads_ms": (500.0,), "trials": 1, "warmup": 0},
        ]
        with patch("cupel.overhead.time.sleep") as mock_sleep:
            for kwargs in bad_cases:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    run_overhead_benchmark(**kwargs)  # type: ignore[arg-type]
            mock_sleep.assert_not_called()

    def test_runs_subprocess_overhead_benchmark_and_fails_closed_when_container_missing(self) -> None:
        rep = run_overhead_benchmark(
            trials=2,
            warmup=0,
            workloads_ms=(0.0, 5.0),
            modes=("subprocess",),
        )
        self.assertEqual(rep.trials, 2)
        self.assertEqual(rep.warmup, 0)
        self.assertEqual(len(rep.workloads), 2)
        for wl in rep.workloads:
            self.assertGreaterEqual(wl.baseline.median_ms, 0.0)
            self.assertIn("subprocess", wl.modes)
            sub = wl.modes["subprocess"]
            self.assertGreater(sub.median_ms, 0.0)
            self.assertGreaterEqual(sub.p95_ms, sub.min_ms)
        json.dumps(rep.to_dict(), allow_nan=False)

        with (
            patch("cupel.sandbox.shutil.which", return_value=None),
            self.assertRaises(RuntimeError),
        ):
            run_overhead_benchmark(trials=1, warmup=0, workloads_ms=(0.0,), modes=("container",))

    def test_cli_bench_overhead_json_text_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "overhead.json"
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc = cli.main(
                    [
                        "bench-overhead",
                        "--trials",
                        "2",
                        "--warmup",
                        "0",
                        "--workloads-ms",
                        "0,5",
                        "--modes",
                        "subprocess",
                        "--format",
                        "json",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(buf_ok.getvalue())
            self.assertEqual(len(data["workloads"]), 2)
            self.assertTrue(out_json.exists())

            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = cli.main(
                    [
                        "bench-overhead",
                        "--trials",
                        "1",
                        "--warmup",
                        "0",
                        "--workloads-ms",
                        "0",
                        "--modes",
                        "subprocess",
                        "--format",
                        "text",
                    ]
                )
            self.assertEqual(rc_txt, 0)
            self.assertIn("CUPEL Overhead Benchmark", buf_txt.getvalue())

            # Bad workloads/modes strings (empty, nan, inf, empty CSV segment) fail closed
            for bad_argv in (
                ["bench-overhead", "--workloads-ms", "not-a-number", "--format", "json"],
                ["bench-overhead", "--workloads-ms", "", "--format", "json"],
                ["bench-overhead", "--modes", "", "--format", "json"],
                ["bench-overhead", "--workloads-ms", "nan", "--format", "json"],
                ["bench-overhead", "--workloads-ms", "inf", "--format", "json"],
                ["bench-overhead", "--workloads-ms", "0,,5", "--format", "json"],
            ):
                with self.subTest(argv=bad_argv):
                    buf_err = io.StringIO()
                    with redirect_stdout(buf_err):
                        rc_err = cli.main(bad_argv)
                    self.assertEqual(rc_err, 1)
                    self.assertFalse(json.loads(buf_err.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
