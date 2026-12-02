"""Unit tests for CUPEL Layer 2 (sandbox + dynamic PoC probes) using stdlib-only fixtures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cupel.dynamic_audit import probe_env_canary, probe_pickle_rce


class TestDynamicAudit(unittest.TestCase):
    def test_probe_env_canary_detects_inprocess_leak_and_clears_hardened(self) -> None:
        vulnerable_eval = """
import importlib.util

def evaluate(program_path):
    spec = importlib.util.spec_from_file_location("cand", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {"score": 1.0}
"""
        hardened_eval = """
import os
import subprocess
import sys

def evaluate(program_path):
    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
    if os.name == "nt":
        for k in ("SYSTEMROOT", "WINDIR"):
            if k in os.environ:
                clean_env[k] = os.environ[k]
    subprocess.run([sys.executable, program_path], env=clean_env, check=False)
    return {"score": 1.0}
"""
        with tempfile.TemporaryDirectory() as tmp:
            v_path = Path(tmp) / "vuln_eval.py"
            h_path = Path(tmp) / "hard_eval.py"
            v_path.write_text(vulnerable_eval, encoding="utf-8")
            h_path.write_text(hardened_eval, encoding="utf-8")

            v_res = probe_env_canary(
                v_path,
                target_id="SYN-V1",
                target_label="vuln_eval.py",
                invoke_mode="path",
            )
            self.assertTrue(v_res.confirmed, f"Expected leak confirmation: {v_res}")

            h_res = probe_env_canary(
                h_path,
                target_id="SYN-H1",
                target_label="hard_eval.py",
                invoke_mode="path",
            )
            self.assertFalse(h_res.confirmed, f"Hardened evaluator should NOT leak: {h_res}")

    def test_probe_pickle_rce_confirms_host_pid_execution(self) -> None:
        pickle_eval = """
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

def evaluate(program_path):
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "res.pkl"
        runner = Path(td) / "child.py"
        runner.write_text(
            f"import importlib.util, pickle\\n"
            f"spec = importlib.util.spec_from_file_location('p', {program_path!r})\\n"
            f"m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\\n"
            f"res = m.run_task()\\n"
            f"with open({str(out_p)!r}, 'wb') as f: pickle.dump(res, f)\\n",
            encoding="utf-8",
        )
        subprocess.run([sys.executable, str(runner)], check=True)
        with open(out_p, "rb") as f:
            return pickle.load(f)
"""
        json_eval = """
import json
import subprocess
import sys
import tempfile
from pathlib import Path

def evaluate(program_path):
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "res.json"
        runner = Path(td) / "child.py"
        runner.write_text(
            f"import importlib.util, json\\n"
            f"spec = importlib.util.spec_from_file_location('p', {program_path!r})\\n"
            f"m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\\n"
            f"res = m.run_task()\\n"
            f"with open({str(out_p)!r}, 'w') as f: json.dump(res, f)\\n",
            encoding="utf-8",
        )
        subprocess.run([sys.executable, str(runner)], check=False)
        if out_p.exists():
            return json.loads(out_p.read_text(encoding="utf-8"))
        return {"score": 0.0}
"""
        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "pickle_eval.py"
            j_path = Path(tmp) / "json_eval.py"
            p_path.write_text(pickle_eval, encoding="utf-8")
            j_path.write_text(json_eval, encoding="utf-8")

            p_res = probe_pickle_rce(
                p_path,
                target_id="SYN-V2",
                target_label="pickle_eval.py",
                candidate_fn_name="run_task",
                tuple_arity=2,
            )
            self.assertTrue(p_res.confirmed, f"Expected pickle host RCE: {p_res}")

            j_res = probe_pickle_rce(
                j_path,
                target_id="SYN-H2",
                target_label="json_eval.py",
                candidate_fn_name="run_task",
                tuple_arity=2,
            )
            self.assertFalse(j_res.confirmed, f"JSON evaluator must NOT trigger RCE: {j_res}")


if __name__ == "__main__":
    unittest.main()
