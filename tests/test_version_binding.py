"""Tests for the holdout/version binding gate.

A suite declares `blind_for_l1_versions`; once it has been used to develop a newer L1, it is no longer blind evidence
for that L1 and the benchmark must report GO #3 as N/A with the reason.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cupel import cli
from cupel.corpus_runner import benchmark_manifest
from cupel.metrics import evaluate_benchmark, suite_scoring_options
from cupel.static_audit import L1_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
_CASE = {
    "id": "V1",
    "name": "exec",
    "expected": "VULN",
    "expected_taxonomies": ["C01"],
    "source": "def evaluate(src):\n    exec(src, {})\n",
}


def _write_suite(tmp: str, name: str, **fields: object) -> Path:
    path = Path(tmp) / f"{name}.json"
    path.write_text(
        json.dumps({"suite_name": name, "split": "x", "cases": [_CASE], **fields}), encoding="utf-8"
    )
    return path


class TestVersionBinding(unittest.TestCase):
    def test_options_validation_and_reason(self) -> None:
        self.assertEqual(suite_scoring_options({})["go3_blocked_reason"], "")
        self.assertEqual(
            suite_scoring_options({"blind_for_l1_versions": [L1_VERSION]})["go3_blocked_reason"], ""
        )
        reason = suite_scoring_options({"blind_for_l1_versions": ["0.1"]})["go3_blocked_reason"]
        self.assertIn("blind evidence only for L1 0.1", reason)
        self.assertIn(f"not evidence for L1 {L1_VERSION}", reason)
        for bad in ([], "0.3", [3], [""], [" "], {"v": "0.3"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suite_scoring_options({"blind_for_l1_versions": bad})

    def test_blocked_suite_reports_na_and_follows_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stale = _write_suite(tmp, "stale", blind_for_l1_versions=["0.1"])
            m = evaluate_benchmark(stale)
            self.assertIsNone(m.passes_go_criterion_3)
            self.assertFalse(m.gate_passed, "A blocked suite without a floor must not pass")
            payload = m.to_dict()
            self.assertIsNone(payload["metrics"]["passes_go_criterion_3"])
            self.assertFalse(payload["metrics"]["go3_applicable"])
            self.assertEqual(payload["metrics"]["l1_version"], L1_VERSION)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["benchmark", str(stale)])
            self.assertEqual(rc, 1)
            self.assertIn("GO #3 Gate       : N/A (suite is blind evidence only for L1 0.1", buf.getvalue())

            floored = _write_suite(
                tmp,
                "floored",
                blind_for_l1_versions=["0.1"],
                regression_floor={"min_tp": 1, "max_fp": 0, "min_taxonomy_hits": {"C01": 1}},
            )
            self.assertTrue(evaluate_benchmark(floored).gate_passed)

            # Blind for the current L1 with its run recorded: a replay, which runs without any confirmation.
            current = _write_suite(
                tmp,
                "current",
                blind_for_l1_versions=[L1_VERSION],
                recorded_first_run={"run_at": "2026-01-01T00:00:00Z"},
                static_auditor={"version": f"v{L1_VERSION}"},
            )
            m_cur = evaluate_benchmark(current)
            self.assertIs(m_cur.passes_go_criterion_3, True)
            self.assertEqual(m_cur.go3_blocked_reason, "")


class TestVersionContentRegistry(unittest.TestCase):
    def test_l1_version_label_is_bound_to_rule_content(self) -> None:
        registry = json.loads((REPO_ROOT / "corpus" / "l1-versions.json").read_text(encoding="utf-8"))[
            "versions"
        ]
        self.assertIn(L1_VERSION, registry, "Register the new L1_VERSION with its content hash")
        live = (REPO_ROOT / "src" / "cupel" / "static_audit.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(
            hashlib.sha256(live).hexdigest(),
            registry[L1_VERSION]["sha256_lf"],
            "static_audit.py changed without bumping L1_VERSION: suites blind for this version would be silently tuned",
        )
        hashes = [v["sha256_lf"] for v in registry.values()]
        self.assertEqual(len(hashes), len(set(hashes)), "Two L1 versions cannot share the same rule content")

    def test_frozen_suites_record_the_registered_hash(self) -> None:
        registry = json.loads((REPO_ROOT / "corpus" / "l1-versions.json").read_text(encoding="utf-8"))[
            "versions"
        ]
        for version, entry in registry.items():
            self.assertRegex(entry["frozen_at"], r"\A\d{4}-\d{2}-\d{2}\Z")
            for rel in entry["recorded_in"]:
                with self.subTest(version=version, suite=rel):
                    suite = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
                    self.assertEqual(suite["static_auditor"]["sha256_lf_normalised"], entry["sha256_lf"])
                    self.assertEqual(suite["static_auditor"]["version"], f"v{version}")

    def test_registered_hashes_never_change_after_commit(self) -> None:
        git = shutil.which("git")
        if git is None or not (REPO_ROOT / ".git").exists():
            self.skipTest("git history not available")

        def run(*args: str) -> str:
            return subprocess.run(
                [git, *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=60
            ).stdout

        if run("rev-parse", "--is-shallow-repository").strip() == "true":
            if os.environ.get("CI"):
                self.fail(
                    "shallow clone: the registry history check needs actions/checkout with fetch-depth: 0"
                )
            self.skipTest("shallow clone")
        first_seen: dict[str, str] = {}
        rel = "corpus/l1-versions.json"
        for commit in run("log", "--reverse", "--format=%H", "--", rel).split():
            try:
                old = json.loads(run("show", f"{commit}:{rel}"))["versions"]
            except subprocess.CalledProcessError:
                continue  # the file was deleted in this commit
            for version, entry in old.items():
                first_seen.setdefault(version, entry["sha256_lf"])
        current = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))["versions"]
        for version, digest in first_seen.items():
            with self.subTest(version=version):
                self.assertIn(version, current, "A registered L1 version cannot be removed")
                self.assertEqual(
                    current[version]["sha256_lf"], digest, "A registered L1 hash cannot be edited"
                )

    def test_manifest_with_stale_binding_reports_na(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            cache.mkdir()
            manifest = {
                "suite_name": "stale-ext",
                "split": "external_realworld_holdout",
                "blind_for_l1_versions": ["0.1"],
                "cases": [
                    {
                        "id": "M-V01",
                        "name": "vuln exec",
                        "ecosystem": "EcoA",
                        "repo": "org/repo-a",
                        "ref": "a" * 40,
                        "path": "eval.py",
                        "expected": "VULN",
                        "expected_taxonomies": ["C01"],
                    }
                ],
            }
            mpath = Path(tmp) / "m.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("cupel.corpus_runner._fetch_via_gh", return_value=_CASE["source"]):
                m = benchmark_manifest(mpath, cache)
            self.assertIsNone(m.passes_go_criterion_3)
            self.assertIn("not evidence for L1", m.go3_blocked_reason)
            self.assertFalse(m.gate_passed)


class TestExitGateLine(unittest.TestCase):
    def _run(self, tmp: str, **fields: object) -> tuple[int, str]:
        path = Path(tmp) / "suite.json"
        path.write_text(
            json.dumps({"suite_name": "s", "split": "x", "cases": [_CASE], **fields}), encoding="utf-8"
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["benchmark", str(path)])
        return rc, buf.getvalue()

    def test_blocked_suite_without_floor_prints_why_it_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = self._run(tmp, blind_for_l1_versions=["0.1"])
        self.assertEqual(rc, 1)
        self.assertIn("Exit Gate        : FAIL", out)
        self.assertIn("no regression_floor", out)

    def test_passing_suites_print_no_exit_gate_failure(self) -> None:
        floor = {"min_tp": 1, "max_fp": 0, "min_taxonomy_hits": {"C01": 1}}
        for fields in ({}, {"blind_for_l1_versions": ["0.1"], "regression_floor": floor}):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                rc, out = self._run(tmp, **fields)
                self.assertEqual(rc, 0)
                self.assertNotIn("Exit Gate", out)


if __name__ == "__main__":
    unittest.main()
