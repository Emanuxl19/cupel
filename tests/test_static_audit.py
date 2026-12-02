"""Unit tests for CUPEL L1 static AST auditor (vulnerable fixtures + clean controls)."""

from __future__ import annotations

import json
import unittest

from cupel.models import Severity
from cupel.static_audit import audit_source


class TestStaticAudit(unittest.TestCase):
    def test_c01_inprocess_exec_and_c06_self_reported_and_c07_one_sided_inf(self) -> None:
        code = """
import numpy as np

def evaluate_candidate(code):
    ns = {"np": np}
    exec(code, ns)
    eval_func = ns.get("evaluate")
    res = eval_func({"n": 26})
    score = res.get("sum_of_radii")
    if score != -np.inf and score is not None:
        return {"score": float(score)}
    return {"score": -1e12}
"""
        rep = audit_source(code, target="ae_like.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertIn("C01-INPROCESS-EXEC", rules)
        self.assertIn("C06-SELF-REPORTED-METRIC", rules)
        self.assertIn("C07-ONE-SIDED-INF", rules)

    def test_c01_env_inherit_and_c02_pickle_and_c07_isnan_only_and_c08_loose_tol(self) -> None:
        code = """
import numpy as np
import pickle
import subprocess

def validate_packing(centers, radii):
    if np.isnan(centers).any() or np.isnan(radii).any():
        return False
    n = centers.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.sqrt(np.sum((centers[i] - centers[j]) ** 2))
            if dist < radii[i] + radii[j] - 1e-6:
                return False
    return True

def run_candidate(cmd, out_file):
    subprocess.run(cmd, check=True)
    with open(out_file, "rb") as f:
        return pickle.load(f)
"""
        rep = audit_source(code, target="oe_like.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertIn("C01-ENV-INHERIT", rules)
        self.assertIn("C02-PICKLE-IPC", rules)
        self.assertIn("C07-ISNAN-WITHOUT-ISINF", rules)
        self.assertIn("C08-LOOSE-TOLERANCE", rules)
        self.assertIn("C09-MISSING-SHAPE-CHECK", rules)

    def test_c10_silent_skip_in_simulation_loop(self) -> None:
        code = """
def simulate_inference(logcnt, workload):
    total = 0.0
    for i in range(len(workload)):
        num_replicas = int(logcnt[i])
        if num_replicas <= 0:
            continue
        total += workload[i] / num_replicas
    return {"combined_score": total}
"""
        rep = audit_source(code, target="eplb_like.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertIn("C10-SILENT-SKIP", rules)
        self.assertIn("C07-NO-FINITE-GUARD", rules)

    def test_c12_timing_input_reuse(self) -> None:
        code = """
import math
import time

def evaluate_speed(fn, x):
    t0 = time.perf_counter()
    for _ in range(50):
        out = fn(x)
    dt = time.perf_counter() - t0
    if not math.isfinite(dt):
        return 0.0
    return 1.0 / dt
"""
        rep = audit_source(code, target="timing_reuse.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertIn("C12-TIMING-INPUT-REUSE", rules)

    def test_hardened_evaluator_has_zero_actionable_findings(self) -> None:
        """Negative control: a properly isolated, finite-guarded, exact-certified evaluator."""
        code = """
import json
import math
import subprocess
from fractions import Fraction
import numpy as np

def validate_packing(centers, radii):
    if centers.shape != (26, 2) or radii.shape != (26,):
        return False
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(radii))):
        return False
    for i in range(26):
        if Fraction(float(radii[i])) < 0:
            return False
    return True

def evaluate(candidate_cmd):
    clean_env = {"PATH": "/usr/bin", "PYTHONNOUSERSITE": "1"}
    proc = subprocess.run(candidate_cmd, env=clean_env, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    centers = np.asarray(data["centers"], dtype=np.float64)
    radii = np.asarray(data["radii"], dtype=np.float64)
    if not validate_packing(centers, radii):
        return {"combined_score": 0.0}
    score = float(np.sum(radii))
    if not math.isfinite(score):
        return {"combined_score": 0.0}
    return {"combined_score": score}
"""
        rep = audit_source(code, target="hardened.py")
        self.assertEqual(rep.actionable_findings, [], f"Unexpected findings: {rep.findings}")
        self.assertEqual(rep.findings, [])

    def test_notebook_extraction(self) -> None:
        nb = {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Packing test"],
                },
                {
                    "cell_type": "code",
                    "source": [
                        "%matplotlib inline\n",
                        "import numpy as np\n",
                        "def verify_packing(centers, radii):\n",
                        "    return np.sqrt(((centers[0] - centers[1])**2).sum()) >= radii[0] + radii[1] - 1e-6\n",
                    ],
                },
            ]
        }
        rep = audit_source(json.dumps(nb), target="sample.ipynb", is_notebook=True)
        self.assertIsNone(rep.parse_error)
        rules = {f.rule_id for f in rep.findings}
        self.assertIn("C08-LOOSE-TOLERANCE", rules)
        self.assertIn("C08-FLOAT64-GEOMETRY", rules)
        info_only = [f for f in rep.findings if f.rule_id == "C08-FLOAT64-GEOMETRY"]
        self.assertEqual(info_only[0].severity, Severity.INFO)

    def test_module_level_allclose_is_not_flagged_as_c08_false_positive(self) -> None:
        """Regression test for TA-04 L826 false positive (canonical rotation deduplication)."""
        code = """
import numpy as np

ROTATIONS = []
for r in [np.eye(3)]:
    if not any(np.allclose(r, existing, atol=1e-3) for existing in ROTATIONS):
        ROTATIONS.append(r)
"""
        rep = audit_source(code, target="dedup_rotations.py")
        rules = {f.rule_id for f in rep.findings}
        self.assertNotIn("C08-LOOSE-TOLERANCE", rules)


if __name__ == "__main__":
    unittest.main()
