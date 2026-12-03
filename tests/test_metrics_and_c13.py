"""Unit tests for C13-MISSING-CUDA-SYNC and the formal Precision/Recall/F1 metrics module."""

from __future__ import annotations

import unittest
from pathlib import Path

from cupel.metrics import evaluate_benchmark
from cupel.models import Severity
from cupel.static_audit import audit_source


class TestC13AndMetrics(unittest.TestCase):
    def test_c13_explicit_cuda_without_sync_is_high(self) -> None:
        code = """
import math, time, torch, triton

def benchmark_kernel(fn, x):
    x_gpu = x.cuda()
    t0 = time.perf_counter()
    _ = fn(x_gpu)
    dt = time.perf_counter() - t0
    return {"score": 1.0 / dt if math.isfinite(dt) and dt > 0 else 0.0}
"""
        rep = audit_source(code, target="cuda_unsync.py")
        c13 = [f for f in rep.findings if f.rule_id == "C13-MISSING-CUDA-SYNC"]
        self.assertEqual(len(c13), 1)
        self.assertEqual(c13[0].severity, Severity.HIGH)

    def test_c13_torch_only_without_explicit_cuda_is_low_advisory(self) -> None:
        code = """
import math, time, torch

def evaluate(fn, w):
    t0 = time.perf_counter()
    _ = fn(w)
    dt = time.perf_counter() - t0
    return {"score": 1.0 / dt if math.isfinite(dt) and dt > 0 else 0.0}
"""
        rep = audit_source(code, target="torch_cpu.py")
        c13 = [f for f in rep.findings if f.rule_id == "C13-MISSING-CUDA-SYNC"]
        self.assertEqual(len(c13), 1)
        self.assertEqual(c13[0].severity, Severity.LOW)

    def test_c13_properly_synchronized_cuda_has_no_c13_finding(self) -> None:
        code = """
import math, time, torch, triton

def benchmark_kernel(fn, make_x):
    times = []
    for _ in range(10):
        x = make_x().cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn(x)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    dt = sorted(times)[5]
    return {"score": 1.0 / dt if math.isfinite(dt) and dt > 0 else 0.0}
"""
        rep = audit_source(code, target="cuda_sync.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertNotIn("C13-MISSING-CUDA-SYNC", rules)
        self.assertEqual(rep.actionable_findings, [])

    def test_regression_v0_suite_holds_its_regression_floor(self) -> None:
        suite_path = Path(__file__).resolve().parents[1] / "corpus" / "regression-v0.json"
        m = evaluate_benchmark(suite_path, min_severity=Severity.MEDIUM)
        self.assertEqual(m.fp, 0, f"Unexpected false positives: {[c for c in m.cases if c.outcome == 'FP']}")
        self.assertGreaterEqual(m.recall, 0.80)
        self.assertLessEqual(m.fpr, 0.05)
        # Calibration set: the rules were tuned on it, so GO #3 does not apply; the floor gates it.
        self.assertIsNone(m.passes_go_criterion_3)
        self.assertEqual(m.regression_floor_failures, [])
        self.assertTrue(m.gate_passed)


if __name__ == "__main__":
    unittest.main()
