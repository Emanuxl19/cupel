"""Regression tests for structural hardening, recursion DoS, and security-parity fixes.

Covers deep-AST RecursionError DoS and source-order parity in static_audit,
bool coercion in _const_float, exact tail retention in sandbox pipe draining,
iterative _count_elements cap accounting, symlink fail-closed behavior in
scan_corpus, sibling_files path traversal & Windows device hygiene in
dynamic_audit, direct unit tests for _safe_io/_notebook, CLI allow_nan=False
enforcement, and positive/negative controls for AST architecture barriers.
"""

from __future__ import annotations

import ast
import errno
import io
import json
import stat
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_architecture import _collect_module_constants, _find_nested_ast_walk_violations

from cupel import cli
from cupel._notebook import extract_notebook_code_cells
from cupel._safe_io import SafeReadError, read_regular_file_bounded
from cupel.certifier import CertificationResult, _count_elements
from cupel.corpus_runner import scan_corpus
from cupel.dynamic_audit import _parse_driver_json, _run_probe_driver
from cupel.metrics import evaluate_benchmark
from cupel.sandbox import _drain_stream_bounded
from cupel.static_audit import audit_source


class TestStructuralHardeningRegressions(unittest.TestCase):
    def test_static_audit_survives_deep_expression_and_attribute_chains_without_recursion_error(
        self,
    ) -> None:
        deep_binop = "def f():\n    return " + " + ".join(["1"] * 1200) + "\n"
        rep1 = audit_source(deep_binop, target="deep_binop.py")
        self.assertIsNone(rep1.parse_error)

        deep_attr = "a" + ".b" * 1200 + "()\n"
        rep2 = audit_source(deep_attr, target="deep_attr.py")
        self.assertIsNone(rep2.parse_error)

        deep_assign = "x = " + " + ".join(["1"] * 1200) + "\n"
        rep3 = audit_source(deep_assign, target="deep_assign.py")
        self.assertIsNone(rep3.parse_error)

    def test_static_audit_preserves_top_down_source_order_for_timer_and_return_lines(self) -> None:
        src = (
            "import time\n"
            "def evaluate(x):\n"
            "    t0 = time.perf_counter()\n"
            "    y = x + 1\n"
            "    t1 = time.perf_counter()\n"
            "    if x < 0:\n"
            "        return {'score': 0.0}\n"
            "    return {'score': y}\n"
        )
        rep = audit_source(src, target="order_check.py")
        by_rule = {f.rule_id: f for f in rep.findings}
        self.assertEqual(by_rule["C14-SINGLE-RUN-TIMING"].line, 3)
        self.assertIn("t0 = time.perf_counter()", by_rule["C14-SINGLE-RUN-TIMING"].evidence)
        self.assertEqual(by_rule["C07-NO-FINITE-GUARD"].line, 7)
        self.assertIn("return {'score': 0.0}", by_rule["C07-NO-FINITE-GUARD"].evidence)

    def test_static_audit_does_not_treat_bool_atol_as_float_tolerance(self) -> None:
        src = "import numpy as np\ndef validate(a, b):\n    return np.allclose(a, b, atol=True)\n"
        rep = audit_source(src, target="bool_atol.py")
        c08 = [f for f in rep.findings if f.rule_id == "C08-LOOSE-TOLERANCE"]
        self.assertEqual(c08, [], "Boolean literal atol=True must not be coerced to float 1.0")

    def test_sandbox_drain_retains_exact_tail_bytes(self) -> None:
        payload = b"A" * 10_000 + b"B" * 10_480
        stream = io.BytesIO(payload)
        out: list[bytes] = []
        _drain_stream_bounded(stream, 10_240, out)
        self.assertEqual(len(out[0]), 10_240)
        self.assertEqual(out[0], payload[-10_240:])

    def test_certifier_count_elements_accounts_for_dict_keys_and_values_strictly(self) -> None:
        nested = {i: [1, 2, 3] for i in range(10)}
        self.assertGreater(_count_elements(nested, cap=5), 5)
        self.assertEqual(_count_elements([1, [2, 3]], cap=100), 5)
        deep: list[object] = []
        cur = deep
        for _ in range(1200):
            nxt: list[object] = []
            cur.append(nxt)
            cur = nxt
        self.assertGreater(_count_elements(deep, cap=50), 50)

    def test_scan_corpus_fails_closed_on_symlink_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache = tmp_path / "cache"
            cache.mkdir()
            mpath = tmp_path / "m.json"
            mpath.write_text(
                json.dumps(
                    {
                        "evaluators": [
                            {"id": "T1", "ecosystem": "E", "repo": "o/r", "path": "a.py"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("cupel.corpus_runner._fetch_via_gh", return_value="x = 1\n"),
                patch(
                    "cupel.corpus_runner._write_cache_atomic",
                    side_effect=ValueError("Refusing to write through symlink"),
                ),
                self.assertRaises(ValueError),
            ):
                scan_corpus(mpath, cache, refresh=True)

    def test_dynamic_audit_rejects_sibling_file_traversal_windows_devices_and_deep_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "eval.py"
            ev.write_text("def evaluate(_):\n    return {}\n", encoding="utf-8")
            for bad_name in (
                "../escape.py",
                "sub/../../escape.py",
                "/abs/escape.py",
                "C:drive_rel.py",
                "sub\\back\\slash.py",
                "NUL",
                "CON.py",
                "sub/COM1.txt",
                "",
            ):
                with self.assertRaises(ValueError, msg=f"Must reject sibling path {bad_name!r}"):
                    _run_probe_driver(
                        ev,
                        "x = 1\n",
                        "print('CUPEL_DRIVER_JSON:{}')\n",
                        sibling_files={bad_name: "x = 1"},
                    )
        # Deeply nested driver JSON must fail closed cleanly (return None, never crash with RecursionError)
        deep_json = "CUPEL_DRIVER_JSON:" + "[" * 2000 + "]" * 2000
        self.assertIsNone(_parse_driver_json(deep_json))

    def test_metrics_evaluate_benchmark_rejects_dot_and_parent_file_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            suite_path = Path(tmp) / "suite.json"
            for bad_file in (".", "../outside.py"):
                suite_path.write_text(
                    json.dumps(
                        {
                            "cases": [
                                {
                                    "id": "C1",
                                    "name": "bad",
                                    "file": bad_file,
                                    "expected": "SAFE",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError, msg=f"Must reject file={bad_file!r}"):
                    evaluate_benchmark(suite_path)

    def test_safe_io_bounded_reader_invariants(self) -> None:
        with self.assertRaises(SafeReadError) as ctx_nul:
            read_regular_file_bounded("bad\x00path.py", 1024)
        self.assertEqual(ctx_nul.exception.code, "nul_path")

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "exact.bin"
            f.write_bytes(b"12345")
            self.assertEqual(read_regular_file_bounded(f, 5), b"12345")

            with self.assertRaises(SafeReadError) as ctx_big:
                read_regular_file_bounded(f, 4)
            self.assertEqual(ctx_big.exception.code, "too_large")

            with (
                patch.object(Path, "is_symlink", return_value=True),
                self.assertRaises(SafeReadError) as ctx_sym,
            ):
                read_regular_file_bounded(f, 1024)
            self.assertEqual(ctx_sym.exception.code, "symlink")

            with (
                patch("cupel._safe_io.os.open", side_effect=OSError(errno.ELOOP, "Too many links")),
                self.assertRaises(SafeReadError) as ctx_eloop,
            ):
                read_regular_file_bounded(f, 1024)
            self.assertEqual(ctx_eloop.exception.code, "symlink")

            fake_fifo = SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_size=0)
            with (
                patch("cupel._safe_io.os.fstat", return_value=fake_fifo),
                self.assertRaises(SafeReadError) as ctx_reg,
            ):
                read_regular_file_bounded(f, 1024)
            self.assertEqual(ctx_reg.exception.code, "not_regular")

    def test_notebook_extractor_invariants(self) -> None:
        with self.assertRaises(ValueError):
            extract_notebook_code_cells("[]")
        with self.assertRaises(ValueError):
            extract_notebook_code_cells('{"cells": "not-a-list"}')
        raw = json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["# ignore"]},
                    {"cell_type": "code", "source": ["%matplotlib inline\n", "!ls\n", "?len\n", "x = 1\n"]},
                    {"cell_type": "code", "source": "y = 2\n"},
                    {"cell_type": "code", "source": 123},
                ]
            }
        )
        cells = extract_notebook_code_cells(raw)
        self.assertEqual(len(cells), 2)
        self.assertIn("# [ipython-magic] %matplotlib inline", cells[0])
        self.assertIn("# [ipython-magic] !ls", cells[0])
        self.assertIn("# [ipython-magic] ?len", cells[0])
        self.assertIn("x = 1", cells[0])
        self.assertEqual(cells[1], "y = 2")

    def test_cli_certify_and_audit_reject_non_finite_json_output(self) -> None:
        # CWD-independent valid audit check
        sample = Path(__file__).resolve().parent / "test_static_audit.py"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["audit", str(sample), "--format", "json"])
        self.assertEqual(rc, 0)
        json.loads(buf.getvalue())

        # Direct _dump_json fail-closed checks for NaN and Inf
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                cli._dump_json({"score": bad_val})

        # Injected non-finite score in certify CLI MUST raise ValueError (allow_nan=False)
        bad_cert = CertificationResult(
            target_id="bad",
            problem_type="circle_packing",
            certified_valid=True,
            num_items=1,
            score_lower_bound=float("nan"),
            score_upper_bound=1.0,
        )
        with (
            patch("cupel.cli.audit_tao_path", return_value=[bad_cert]),
            self.assertRaises(ValueError),
        ):
            cli.main(["certify", str(sample), "--format", "json"])

    def test_architecture_barrier_helpers_positive_and_negative_controls(self) -> None:
        single_walk = ast.parse("def f(t):\n    for n in ast.walk(t):\n        pass\n")
        self.assertEqual(_find_nested_ast_walk_violations(single_walk, "ok"), [])

        nested_for = ast.parse(
            "def f(t):\n    for n in ast.walk(t):\n        for m in ast.walk(n):\n            pass\n"
        )
        self.assertEqual(len(_find_nested_ast_walk_violations(nested_for, "bad")), 1)

        nested_comp = ast.parse("def f(t):\n    return [m for n in ast.walk(t) for m in ast.walk(n)]\n")
        self.assertEqual(len(_find_nested_ast_walk_violations(nested_comp, "bad_comp")), 1)

        mod = ast.parse("SHARED_CONST: frozenset[str] = frozenset({'a'})\nPLAIN_CONST = 123\n")
        names = [k for k, _ in _collect_module_constants(mod, "sample")]
        self.assertEqual(names, ["SHARED_CONST", "PLAIN_CONST"])

    def test_package_version_and_ci_quality_gate_hardening_invariants(self) -> None:
        import cupel

        repo_root = Path(__file__).resolve().parent.parent
        pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(cupel.__version__, pyproject["project"]["version"])

        readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"v{cupel.__version__}", readme_text)

        ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("persist-credentials: false", ci_text)
        self.assertIn("ruff==", ci_text)
        self.assertIn("mypy==", ci_text)
        self.assertIn("coverage==", ci_text)
        self.assertIn("ruff check src tests", ci_text)
        self.assertIn("ruff format --check src tests", ci_text)
        self.assertIn("mypy --ignore-missing-imports --check-untyped-defs --warn-unused-ignores", ci_text)
        self.assertIn("coverage run --branch --source=src/cupel", ci_text)
        self.assertIn("line_pct < 90.0 or branch_pct < 81.0", ci_text)

        # Every GitHub Action `uses:` across workflows must be pinned to a 40-char commit SHA,
        # and every individual `actions/checkout` step must set `with.persist-credentials: false`.
        from test_release_v040 import _parse_workflow_yaml

        for wf_name in ("ci.yml", "l2-linux.yml", "release.yml"):
            wf_text = (repo_root / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
            parsed = _parse_workflow_yaml(wf_text)
            uses_refs: list[str] = []
            for job_name, job in parsed["jobs"].items():
                for idx, step in enumerate(job["steps"]):
                    uses = step.get("uses")
                    if not uses:
                        continue
                    uses_refs.append(uses)
                    self.assertRegex(
                        uses,
                        r"@[0-9a-f]{40}\Z",
                        f"Action {uses!r} in {wf_name}:{job_name}[{idx}] must be pinned to a 40-char commit SHA",
                    )
                    if uses.startswith("actions/checkout@"):
                        self.assertEqual(
                            step.get("with", {}).get("persist-credentials"),
                            "false",
                            f"Checkout step {wf_name}:{job_name}[{idx}] must set persist-credentials: false",
                        )
            self.assertGreaterEqual(len(uses_refs), 2)


if __name__ == "__main__":
    unittest.main()
