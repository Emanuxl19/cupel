"""Unit tests for CUPEL L1 static AST auditor (vulnerable fixtures + clean controls)."""

from __future__ import annotations

import json
import unittest

from cupel.models import Severity
from cupel.static_audit import _SCORING_NAME_HINTS, _VALIDATOR_NAME_HINTS, _has_name_hint, audit_source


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

    def test_c07_no_finite_guard_ignores_pure_math_helpers_but_flags_evaluator_boundaries(self) -> None:
        # Pure mathematical / statistical helpers without score dict or candidate boundary must NOT FP
        pure_geo = (
            "import numpy as np\ndef geometric_mean_speed_ratio(a, b):\n    return float(np.prod(a / b))\n"
        )
        self.assertEqual(audit_source(pure_geo, target="geo.py").actionable_findings, [])

        pure_stat = (
            "from scipy import stats\n"
            "def t_test_mean_score(base, cand):\n"
            "    return float(stats.ttest_ind(base, cand).pvalue)\n"
        )
        self.assertEqual(audit_source(pure_stat, target="stat.py").actionable_findings, [])

        # Evaluator returning metric dict MUST still trigger C07-NO-FINITE-GUARD
        score_dict = "def evaluate_metric(val):\n    return {'combined_score': float(val)}\n"
        rules_dict = {f.rule_id for f in audit_source(score_dict, target="dict.py").findings}
        self.assertIn("C07-NO-FINITE-GUARD", rules_dict)

        # Evaluator crossing a candidate execution/IPC boundary returning bare float MUST trigger C07-NO-FINITE-GUARD
        ipc_eval = (
            "import json, subprocess\n"
            "def evaluate_worker(cmd):\n"
            "    proc = subprocess.run(cmd, env={'PATH': '/usr/bin'}, capture_output=True, text=True, check=True)\n"
            "    return float(json.loads(proc.stdout)['val'])\n"
        )
        rules_ipc = {f.rule_id for f in audit_source(ipc_eval, target="ipc.py").findings}
        self.assertIn("C07-NO-FINITE-GUARD", rules_ipc)

    def test_c01_detects_env_dict_spread_and_union_without_flagging_single_key_allowlist(self) -> None:
        spread_inline = (
            "import math, os, subprocess\n"
            "def evaluate(cmd):\n"
            "    subprocess.run(cmd, env={**os.environ, 'FOO': '1'}, check=True)\n"
            "    return {'score': 1.0 if math.isfinite(1.0) else 0.0}\n"
        )
        self.assertIn("C01-ENV-INHERIT", {f.rule_id for f in audit_source(spread_inline).findings})

        union_inline = (
            "import math, os, subprocess\n"
            "def evaluate(cmd):\n"
            "    subprocess.run(cmd, env=os.environ | {'FOO': '1'}, check=True)\n"
            "    return {'score': 1.0 if math.isfinite(1.0) else 0.0}\n"
        )
        self.assertIn("C01-ENV-INHERIT", {f.rule_id for f in audit_source(union_inline).findings})

        spread_hop = (
            "import math, os, subprocess\n"
            "def evaluate(cmd):\n"
            "    child_env = {**os.environ, 'FOO': '1'}\n"
            "    subprocess.run(cmd, env=child_env, check=True)\n"
            "    return {'score': 1.0 if math.isfinite(1.0) else 0.0}\n"
        )
        self.assertIn("C01-ENV-INHERIT", {f.rule_id for f in audit_source(spread_hop).findings})

        # Single-key allowlisting from os.environ is SAFE and MUST NOT false-positive
        safe_allowlist = (
            "import math, os, subprocess\n"
            "def evaluate(cmd):\n"
            "    clean = {'PATH': os.environ.get('PATH', '/usr/bin'), 'LANG': os.environ['LANG']}\n"
            "    subprocess.run(cmd, env=clean, check=True)\n"
            "    subprocess.run(cmd, env={'PATH': os.environ.get('PATH', '/usr/bin')}, check=True)\n"
            "    return {'score': 1.0 if math.isfinite(1.0) else 0.0}\n"
        )
        self.assertNotIn("C01-ENV-INHERIT", {f.rule_id for f in audit_source(safe_allowlist).findings})

        # Copy/deepcopy (including aliases), dict(**os.environ), AnnAssign, AugAssign |=, .update(), env=None
        taint_variants = (
            "import copy, os, subprocess\nsubprocess.run(['a'], env=copy.copy(os.environ))\n",
            "import copy, os, subprocess\nsubprocess.run(['a'], env=copy.deepcopy(os.environ))\n",
            "from copy import deepcopy\nimport os, subprocess\nsubprocess.run(['a'], env=deepcopy(os.environ))\n",
            "import copy as cp, os, subprocess\nsubprocess.run(['a'], env=cp.deepcopy(os.environ))\n",
            "from os import environ as E\nimport subprocess\nsubprocess.run(['a'], env=E.copy())\n",
            "import os, subprocess\nsubprocess.run(['a'], env=dict(**os.environ, A='1'))\n",
            "import os, subprocess\nenv: dict[str, str] = os.environ.copy()\nsubprocess.run(['a'], env=env)\n",
            "import os, subprocess\nenv = {}\nenv |= os.environ\nsubprocess.run(['a'], env=env)\n",
            "import os, subprocess\nenv = {}\nenv.update(os.environ)\nsubprocess.run(['a'], env=env)\n",
            "import subprocess\nsubprocess.run(['a'], env=None)\n",
        )
        for idx, variant in enumerate(taint_variants):
            rules = {f.rule_id for f in audit_source(variant, target=f"env_v{idx}.py").findings}
            self.assertIn("C01-ENV-INHERIT", rules, f"Variant #{idx} must trigger C01-ENV-INHERIT")

    def test_name_hint_boundaries_and_config_dict_no_c07_false_positive(self) -> None:
        self.assertFalse(_has_name_hint("basis_solution", _VALIDATOR_NAME_HINTS))
        self.assertFalse(_has_name_hint("this_valid", _VALIDATOR_NAME_HINTS))
        self.assertFalse(_has_name_hint("analysis_valid", _VALIDATOR_NAME_HINTS))
        self.assertTrue(_has_name_hint("is_solution", _VALIDATOR_NAME_HINTS))
        self.assertTrue(_has_name_hint("check_is_valid", _VALIDATOR_NAME_HINTS))
        self.assertTrue(_has_name_hint("GPUEval", _SCORING_NAME_HINTS))
        self.assertTrue(_has_name_hint("LLMEvaluator", _SCORING_NAME_HINTS))
        self.assertFalse(_has_name_hint("geometric_mean_speed_ratio", _SCORING_NAME_HINTS))

        # Top-level config dict with string objective MUST NOT trigger C07-NO-FINITE-GUARD
        cfg_src = 'CONFIG = {"objective": "minimize"}\ndef helper(x):\n    return x + 1\n'
        self.assertEqual(audit_source(cfg_src, target="cfg.py").actionable_findings, [])

    def test_c02_detects_marshal_load_and_loads_including_aliases(self) -> None:
        direct = "import marshal, math\ndef evaluate(b):\n    x = marshal.loads(b)\n    return {'score': float(x) if math.isfinite(x) else 0.0}\n"
        rep1 = audit_source(direct, target="m1.py")
        c02_1 = [f for f in rep1.findings if f.taxonomy == "C02"]
        self.assertEqual(len(c02_1), 1)
        self.assertEqual(c02_1[0].severity, Severity.CRITICAL)

        aliased = "from marshal import load as mload\nimport math\ndef evaluate(fh):\n    x = mload(fh)\n    return {'score': float(x) if math.isfinite(x) else 0.0}\n"
        rep2 = audit_source(aliased, target="m2.py")
        c02_2 = [f for f in rep2.findings if f.taxonomy == "C02"]
        self.assertEqual(len(c02_2), 1)
        self.assertEqual(c02_2[0].severity, Severity.CRITICAL)


if __name__ == "__main__":
    unittest.main()
