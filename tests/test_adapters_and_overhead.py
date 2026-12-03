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
from cupel.overhead import OverheadReport, WorkloadOverhead, _summarize_samples, run_overhead_benchmark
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

        # Ratio is defined only for baselines >= 1 ms; delta is always reported.
        noisy, _ = _summarize_samples([10.0, 12.0], baseline_median_ms=0.0005)
        self.assertIsNone(noisy.overhead_ratio)
        self.assertAlmostEqual(noisy.delta_ms, 10.9995, places=4)
        real, _ = _summarize_samples([10.0, 12.0], baseline_median_ms=5.0)
        self.assertAlmostEqual(real.overhead_ratio, 1.2, places=4)
        edge, _ = _summarize_samples([3.0], baseline_median_ms=1.0)
        self.assertAlmostEqual(edge.overhead_ratio, 2.0, places=4)
        base_low, _ = _summarize_samples([0.0005])
        self.assertIsNone(
            base_low.overhead_ratio, "Baseline row below 1 ms must not claim a measured 0.0 ratio"
        )
        base_ok, _ = _summarize_samples([1.0])
        self.assertEqual(base_ok.overhead_ratio, 0.0)

        with (
            patch("cupel.sandbox.shutil.which", return_value=None),
            self.assertRaises(RuntimeError),
        ):
            run_overhead_benchmark(trials=1, warmup=0, workloads_ms=(0.0,), modes=("container",))

    def test_cli_overhead_ratio_suppressed_below_1ms_with_controlled_measurements(self) -> None:
        def workload(base_ms: float, mode_ms: float) -> WorkloadOverhead:
            base, base_med = _summarize_samples([base_ms])
            mode, _ = _summarize_samples([mode_ms], baseline_median_ms=base_med)
            return WorkloadOverhead(0.0, base, {"subprocess": mode})

        report = OverheadReport(
            trials=1,
            warmup=0,
            workloads=(workload(0.0005, 32.0), workload(0.99999, 40.0), workload(1.0, 3.0)),
        )
        with patch("cupel.cli.run_overhead_benchmark", return_value=report):
            buf_txt, buf_json = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = cli.main(["bench-overhead", "--format", "text"])
            with redirect_stdout(buf_json):
                rc_json = cli.main(["bench-overhead", "--format", "json"])
        self.assertEqual((rc_txt, rc_json), (0, 0))
        txt = buf_txt.getvalue()
        self.assertEqual(txt.count("ratio=n/a (baseline < 1 ms)"), 2)
        self.assertEqual(txt.count("unrounded median < 1 ms: ratios not computed"), 2)
        # 0.99999 ms rounds to 1.0000 for display, but eligibility uses the unrounded median.
        self.assertIn("baseline median=1.0000ms (unrounded median < 1 ms: ratios not computed)", txt)
        self.assertIn("ratio=2.00x", txt)
        rows = json.loads(buf_json.getvalue())["workloads"]
        for row in rows[:2]:
            self.assertIsNone(row["baseline"]["overhead_ratio"])
            self.assertIsNone(row["modes"]["subprocess"]["overhead_ratio"])
        self.assertEqual(rows[2]["baseline"]["overhead_ratio"], 0.0)
        self.assertEqual(rows[2]["modes"]["subprocess"]["overhead_ratio"], 2.0)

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
