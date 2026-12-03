"""Tests for scripts/check_preregistration.py: a frozen holdout's pre-registration commit must exist, be an ancestor of
HEAD, carry no recorded run, hash to the frozen case list, and contain the auditor the corpus says it froze."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "check_preregistration", REPO_ROOT / "scripts" / "check_preregistration.py"
)
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)

_GIT = shutil.which("git")
_AUDITOR = "def audit():\n    return []\n"
_CASES = [{"id": "H3-1", "expected": "VULN", "expected_taxonomies": ["C01"], "source": "exec(x)\n"}]


@unittest.skipIf(_GIT is None, "git not available")
class TestCheckPreregistration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.repo = Path(self._tmp.name)
        self._env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
        self._git("init", "-q")
        self._git("config", "core.autocrlf", "false")
        (self.repo / "corpus").mkdir()
        (self.repo / "src" / "cupel").mkdir(parents=True)
        (self.repo / "src" / "cupel" / "static_audit.py").write_bytes(_AUDITOR.encode())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        assert _GIT is not None
        out = subprocess.run(
            [_GIT, *args],
            cwd=self.repo,
            env=self._env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        return out.stdout.strip()

    def _write(self, data: dict[str, object]) -> None:
        (self.repo / "corpus" / "h3.json").write_bytes((json.dumps(data, indent=2) + "\n").encode())

    def _commit(self, msg: str) -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "-m", msg)
        return self._git("rev-parse", "HEAD")

    def _frozen(self, cases: list[dict[str, object]] | None = None) -> dict[str, object]:
        cases = _CASES if cases is None else cases
        return {
            "suite_name": "h3",
            "frozen_cases_sha256": checker.cases_sha256(cases),
            "static_auditor": {"sha256_lf_normalised": hashlib.sha256(_AUDITOR.encode()).hexdigest()},
            "cases": cases,
        }

    def _preregister_then_record(self, frozen: dict[str, object] | None = None) -> dict[str, object]:
        data = frozen or self._frozen()
        self._write(data)
        sha = self._commit("pre-register")
        recorded = {**data, "preregistration_commit": sha, "recorded_first_run": {"MEDIUM": {"TP": 1}}}
        self._write(recorded)
        self._commit("record run")
        return recorded

    def _errors(self) -> list[str]:
        return checker.check_repository(self.repo)

    def test_valid_preregistration_passes_and_main_exits_zero(self) -> None:
        self._preregister_then_record()
        self.assertEqual(self._errors(), [])
        self.assertEqual(checker.main(["--repo", str(self.repo)]), 0)

    def test_corpus_without_preregistration_is_ignored(self) -> None:
        self._write({"suite_name": "plain", "cases": _CASES})
        self._commit("plain")
        self.assertEqual(self._errors(), [])

    def test_run_recorded_in_the_preregistration_commit_fails(self) -> None:
        data = {**self._frozen(), "recorded_first_run": {"MEDIUM": {"TP": 1}}}
        self._write(data)
        sha = self._commit("frozen with run already in it")
        self._write({**data, "preregistration_commit": sha})
        self._commit("point at it")
        self.assertTrue(any("already has recorded_first_run" in e for e in self._errors()))

    def test_cases_edited_after_freeze_fail(self) -> None:
        recorded = self._preregister_then_record()
        edited = [{**_CASES[0], "expected": "SAFE"}]
        self._write({**recorded, "cases": edited})
        self._commit("edit a case")
        self.assertTrue(any("current cases" in e for e in self._errors()))

    def test_hash_mismatch_at_the_commit_fails(self) -> None:
        bad = {**self._frozen(), "frozen_cases_sha256": "0" * 64}
        self._preregister_then_record(bad)
        self.assertTrue(any("cases at the pre-registration commit" in e for e in self._errors()))

    def test_auditor_changed_before_preregistration_fails(self) -> None:
        (self.repo / "src" / "cupel" / "static_audit.py").write_bytes(b"def audit():\n    return [1]\n")
        self._preregister_then_record()
        self.assertTrue(any("static_audit.py at the pre-registration commit" in e for e in self._errors()))

    def test_unknown_or_non_ancestor_commit_fails(self) -> None:
        self._write(self._frozen())
        self._commit("base")
        self._git("checkout", "-q", "-b", "side")
        self._write({**self._frozen(), "side": True})
        side = self._commit("side branch")
        self._git("checkout", "-q", "-")
        self._write({**self._frozen(), "preregistration_commit": side, "recorded_first_run": {}})
        self._commit("record with a non-ancestor commit")
        self.assertTrue(any("not an ancestor of HEAD" in e for e in self._errors()))
        self._write({**self._frozen(), "preregistration_commit": "f" * 40, "recorded_first_run": {}})
        self._commit("record with an unknown commit")
        self.assertTrue(any("does not exist" in e for e in self._errors()))
        self._write({**self._frozen(), "preregistration_commit": "abc123", "recorded_first_run": {}})
        self._commit("record with a short sha")
        self.assertTrue(any("full 40-character" in e for e in self._errors()))

    def test_shallow_or_missing_repository_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(checker.main(["--repo", empty]), 1)


if __name__ == "__main__":
    unittest.main()
