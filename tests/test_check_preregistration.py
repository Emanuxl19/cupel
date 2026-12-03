"""Tests for scripts/check_preregistration.py, on temporary git repositories.

A registered corpus must be frozen at its pre-registration commit (first-parent history, no recorded run, inline cases,
the frozen auditor that an earlier freeze commit introduced), and a recorded run must name that auditor, be listed in the
L1 registry and come after the CI run created by the push. The registry is append-only and fail-closed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "check_preregistration", REPO_ROOT / "scripts" / "check_preregistration.py"
)
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checker)

_GIT = shutil.which("git")
_AUDITOR = b"def audit():\n    return []\n"
_CASES = [{"id": "H3-1", "expected": "VULN", "expected_taxonomies": ["C01"], "source": "exec(x)\n"}]
_REL = "corpus/h3.json"


@unittest.skipIf(_GIT is None, "git not available")
class _Repo(unittest.TestCase):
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
        self.git("init", "-q", "-b", "main")
        self.git("config", "core.autocrlf", "false")
        (self.repo / "corpus").mkdir()
        (self.repo / "src" / "cupel").mkdir(parents=True)
        self.put("src/cupel/static_audit.py", _AUDITOR)
        self.put("corpus/l1-versions.json", {"versions": {"9.9": {"sha256_lf": self.lf, "recorded_in": []}}})
        self.put(checker.REGISTRY, {"registered": {}})
        self.freeze = self.commit("freeze auditor")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @property
    def lf(self) -> str:
        return hashlib.sha256(_AUDITOR).hexdigest()

    def git(self, *args: str) -> str:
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

    def put(self, rel: str, data: object) -> None:
        raw = data if isinstance(data, bytes) else (json.dumps(data, indent=2) + "\n").encode()
        (self.repo / rel).write_bytes(raw)

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def frozen(self, **over: object) -> dict[str, object]:
        data: dict[str, object] = {
            "suite_name": "h3",
            "frozen_cases_sha256": checker.cases_sha256(_CASES),
            "static_auditor": {
                "git_blob": self.git("rev-parse", f"{self.freeze}:src/cupel/static_audit.py"),
                "sha256_lf_normalised": self.lf,
                "last_changed_in_commit": self.freeze[:7],
                "version": "v9.9",
            },
            "cases": _CASES,
        }
        data.update(over)
        return data

    def preregister(self, data: dict[str, object] | None = None) -> tuple[str, dict[str, object]]:
        frozen = data or self.frozen()
        self.put(_REL, frozen)
        return self.commit("pre-register"), frozen

    def record(
        self, sha: str, frozen: dict[str, object], *, commit: bool = True, **over: object
    ) -> dict[str, object]:
        recorded: dict[str, object] = {
            **frozen,
            "preregistration_commit": sha,
            "preregistration_timestamp": {
                "ci_run": "https://github.com/o/r/actions/runs/42",
                "ci_run_created_at": "2026-01-01T10:00:00Z",
            },
            "recorded_first_run": {
                "run_at": "2026-01-01T10:01:00Z",
                "static_auditor_git_blob": frozen["static_auditor"]["git_blob"],  # type: ignore[index]
                "MEDIUM": {"TP": 1, "FP": 0, "FN": 0, "TN": 0},
            },
        }
        recorded.update(over)
        self.put(_REL, recorded)
        self.put(
            checker.REGISTRY,
            {"registered": {_REL: {"preregistration_commit": sha, "repository": "o/r", "branch": "main"}}},
        )
        self.put(
            "corpus/l1-versions.json", {"versions": {"9.9": {"sha256_lf": self.lf, "recorded_in": [_REL]}}}
        )
        if commit:
            self.commit("record run")
        return recorded

    def errors(self, **kw: bool) -> list[str]:
        return checker.check_repository(self.repo, **kw)

    def assertError(self, fragment: str, **kw: bool) -> None:  # noqa: N802
        errs = self.errors(**kw)
        self.assertTrue(any(fragment in e for e in errs), f"expected {fragment!r} in {errs}")


class TestValidAndRegistry(_Repo):
    def test_valid_preregistration_passes_and_main_exits_zero(self) -> None:
        self.record(*self.preregister())
        self.assertEqual(self.errors(), [])
        self.assertEqual(checker.main(["--repo", str(self.repo)]), 0)

    def test_pending_registration_without_a_run_is_valid(self) -> None:
        sha, frozen = self.preregister()
        self.put(_REL, {**frozen, "preregistration_commit": sha})
        self.put(
            checker.REGISTRY,
            {"registered": {_REL: {"preregistration_commit": sha, "repository": "o/r", "branch": "main"}}},
        )
        self.commit("register before the run")
        self.assertEqual(self.errors(), [])

    def test_missing_or_malformed_registry_fails(self) -> None:
        (self.repo / checker.REGISTRY).unlink()
        self.assertError("is missing")
        self.put(checker.REGISTRY, b"{not json")
        self.assertError("invalid JSON")
        self.put(checker.REGISTRY, [1, 2])
        self.assertError("top level must be a JSON object")
        self.put(checker.REGISTRY, {"registered": []})
        self.assertError("'registered' must be an object")

    def test_marker_removed_or_corpus_missing_fails(self) -> None:
        recorded = self.record(*self.preregister())
        self.put(_REL, {k: v for k, v in recorded.items() if k != "preregistration_commit"})
        self.assertError("differs from")
        (self.repo / _REL).unlink()
        self.assertError("registered corpus is missing")

    def test_unregistered_marker_fails(self) -> None:
        sha, frozen = self.preregister()
        self.put(_REL, {**frozen, "preregistration_commit": sha})
        self.assertError("not listed in")

    def test_registry_entries_are_append_only(self) -> None:
        self.record(*self.preregister())
        self.put(checker.REGISTRY, {"registered": {}})
        self.commit("drop the entry")
        self.assertError("was removed or changed")


class TestFreezeAndOrder(_Repo):
    def test_run_recorded_in_the_preregistration_commit_fails(self) -> None:
        sha, frozen = self.preregister(self.frozen(recorded_first_run={"run_at": "x"}))
        self.record(sha, frozen)
        self.assertError("already has recorded_first_run")

    def test_cases_edited_or_not_inline_fail(self) -> None:
        recorded = self.record(*self.preregister())
        self.put(_REL, {**recorded, "cases": [{**_CASES[0], "expected": "SAFE"}]})
        self.assertError("cases do not hash")
        self.put(_REL, {**recorded, "cases": [{"id": "x", "path": "fixture.py"}]})
        self.assertError("inline, non-empty source")

    def test_auditor_changed_after_freeze_fails(self) -> None:
        self.put("src/cupel/static_audit.py", b"def audit():\n    return [1]\n")
        self.commit("tweak the auditor before pre-registration")
        self.record(*self.preregister())
        self.assertError("at the pre-registration commit is not the frozen blob")

    def test_unknown_freeze_commit_fails(self) -> None:
        frozen = self.frozen()
        frozen["static_auditor"] = {**frozen["static_auditor"], "last_changed_in_commit": "f" * 40}  # type: ignore[dict-item]
        self.record(*self.preregister(frozen))
        self.assertError("does not exist")

    def test_side_branch_commit_merged_later_fails(self) -> None:
        self.git("checkout", "-q", "-b", "side")
        sha, frozen = self.preregister()
        self.git("checkout", "-q", "main")
        self.put("other.txt", b"x\n")
        self.commit("main moves on")
        self.git("merge", "-q", "--no-ff", "-m", "merge side", "side")
        self.record(sha, frozen)
        self.assertError("not on the first-parent history")

    def test_recorded_run_needs_complete_metadata_and_order(self) -> None:
        sha, frozen = self.preregister()
        recorded = self.record(sha, frozen)
        self.put(_REL, {k: v for k, v in recorded.items() if k != "preregistration_timestamp"})
        self.assertError("needs preregistration_timestamp")
        late_ci = {
            "ci_run": "https://github.com/o/r/actions/runs/42",
            "ci_run_created_at": "2026-01-01T11:00:00Z",
        }
        self.put(_REL, {**recorded, "preregistration_timestamp": late_ci})
        self.assertError("not after the CI run")
        self.put(_REL, {**recorded, "recorded_first_run": {"run_at": "yesterday"}})
        self.assertError("expected a UTC time")

    def test_l1_registry_must_list_the_corpus(self) -> None:
        self.record(*self.preregister())
        self.put("corpus/l1-versions.json", {"versions": {"9.9": {"sha256_lf": self.lf, "recorded_in": []}}})
        self.assertError("does not list this corpus")


class TestRemoteAndCli(_Repo):
    def _api(self, payload: dict[str, object]) -> object:
        return patch.object(
            checker.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
        )

    def test_remote_verification_matches_or_fails(self) -> None:
        sha, frozen = self.preregister()
        self.record(sha, frozen)
        good = {
            "id": 42,
            "head_sha": sha,
            "event": "push",
            "head_branch": "main",
            "created_at": "2026-01-01T10:00:00Z",
            "repository": {"full_name": "o/r", "private": False},
            "head_repository": {"full_name": "o/r"},
        }
        with self._api(good):
            self.assertEqual(self.errors(verify_remote=True), [])
        bad = {
            "head_sha": {**good, "head_sha": "0" * 40},
            "event": {**good, "event": "workflow_dispatch"},
            "id": {**good, "id": 43},
            "repository": {**good, "repository": {"full_name": "x/y", "private": False}},
            "head_repository": {**good, "head_repository": {"full_name": "fork/r"}},
            "repository_private": {**good, "repository": {"full_name": "o/r", "private": True}},
        }
        for key, payload in bad.items():
            with self.subTest(field=key), self._api(payload):
                self.assertError(f"GitHub reports {key}=", verify_remote=True)

    def test_remote_failure_is_fail_closed(self) -> None:
        self.record(*self.preregister())
        offline = urllib.error.URLError("offline")
        with (
            patch.object(checker.urllib.request, "urlopen", side_effect=offline),
            patch.object(checker.time, "sleep"),
        ):
            self.assertError("could not fetch", verify_remote=True)

    def test_non_root_or_missing_repository_exits_nonzero(self) -> None:
        (self.repo / "sub").mkdir()
        self.assertEqual(checker.main(["--repo", str(self.repo / "sub")]), 1)
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(checker.main(["--repo", empty]), 1)


class TestHardening(_Repo):
    def _recorded(self) -> tuple[str, dict[str, object]]:
        sha, frozen = self.preregister()
        return sha, self.record(sha, frozen)

    def test_a_committed_record_cannot_be_rolled_back_or_edited(self) -> None:
        _, recorded = self._recorded()
        pending = {
            k: v for k, v in recorded.items() if k not in ("recorded_first_run", "preregistration_timestamp")
        }
        self.put(_REL, pending)
        with patch.object(checker.urllib.request, "urlopen") as api:
            self.assertError("recorded_first_run differs from the record first committed", verify_remote=True)
            api.assert_not_called()
        run = {**recorded["recorded_first_run"], "run_at": "2026-01-01T10:02:00Z"}  # type: ignore[dict-item]
        self.put(_REL, {**recorded, "recorded_first_run": run})
        self.assertError("recorded_first_run differs from the record first committed")

    def test_registry_history_is_append_only_across_snapshots(self) -> None:
        sha, _ = self._recorded()
        entry = {"preregistration_commit": sha, "repository": "o/r", "branch": "main"}
        self.put(checker.REGISTRY, {"registered": {}})
        self.commit("remove the entry")
        self.put(checker.REGISTRY, {"registered": {_REL: entry}})
        self.commit("restore the entry")
        self.assertError("was removed or changed at")

    def test_malformed_historical_registry_snapshot_fails(self) -> None:
        self.put(checker.REGISTRY, {"registered": [1]})
        self.commit("bad snapshot")
        self.put(checker.REGISTRY, {"registered": {}})
        self.commit("fixed")
        self.assertError("'registered' must be an object")

    def test_unreadable_history_fails_closed(self) -> None:
        self._recorded()
        real = checker._git

        def no_log(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
            if args and args[0] == "rev-list":
                return subprocess.CompletedProcess(list(args), 128, b"", b"fatal")
            return real(repo, *args)

        with patch.object(checker, "_git", no_log):
            self.assertError("the history cannot be verified")

    def test_run_counts_and_dates_are_validated(self) -> None:
        _, recorded = self._recorded()
        run = recorded["recorded_first_run"]
        assert isinstance(run, dict)
        cases = {
            "boolean TP": {**run, "MEDIUM": {"TP": True, "FP": 0, "FN": 0, "TN": 0}},
            "negative FP": {**run, "MEDIUM": {"TP": 1, "FP": -1, "FN": 0, "TN": 1}},
            "null HIGH": {**run, "HIGH": None},
            "totals": {**run, "MEDIUM": {"TP": 1, "FP": 0, "FN": 1, "TN": 0}},
            "no MEDIUM": {k: v for k, v in run.items() if k != "MEDIUM"},
            "impossible date": {**run, "run_at": "2026-13-45T10:00:00Z"},
        }
        expected = {
            "boolean TP": "non-negative integer",
            "negative FP": "non-negative integer",
            "null HIGH": "HIGH must be an object",
            "totals": "does not add up",
            "no MEDIUM": "needs the MEDIUM",
            "impossible date": "impossible date",
        }
        for name, bad in cases.items():
            with self.subTest(case=name):
                self.put(_REL, {**recorded, "recorded_first_run": bad})
                self.assertIn(expected[name], " ".join(self.errors()))

    def test_timestamps_are_validated_in_both_states(self) -> None:
        sha, frozen = self.preregister()
        self.put(_REL, {**frozen, "preregistration_commit": sha, "preregistration_timestamp": [1]})
        self.put(
            checker.REGISTRY,
            {"registered": {_REL: {"preregistration_commit": sha, "repository": "o/r", "branch": "main"}}},
        )
        self.assertError("preregistration_timestamp must be an object")
        stamp = {"ci_run": None, "ci_run_created_at": "2026-01-01T10:00:00Z"}
        self.put(_REL, {**frozen, "preregistration_commit": sha, "preregistration_timestamp": stamp})
        self.assertError("is not a run URL of o/r")

    def test_version_binding_is_exact(self) -> None:
        self._recorded()
        self.put(
            "corpus/l1-versions.json", {"versions": {"99": {"sha256_lf": self.lf, "recorded_in": [_REL]}}}
        )
        self.assertError("has no entry 9.9")
        self.put(
            "corpus/l1-versions.json",
            {"versions": {"9.9": {"sha256_lf": self.lf, "recorded_in": f"x{_REL}x"}}},
        )
        self.assertError("does not list this corpus under version 9.9")

    def test_benchmark_policy_is_frozen(self) -> None:
        _, recorded = self._recorded()
        self.put(_REL, {**recorded, "go3_applicable": False})
        self.assertError("go3_applicable changed after the pre-registration commit")
        self.put(_REL, {**recorded, "regression_floor": {"min_tp": 0, "max_fp": 99}})
        self.assertError("regression_floor changed after the pre-registration commit")


class TestHistoryAndClaims(_Repo):
    def _recorded(self) -> tuple[str, dict[str, object]]:
        sha, frozen = self.preregister()
        return sha, self.record(sha, frozen)

    def test_rollback_hidden_in_a_merge_fails_before_any_api_call(self) -> None:
        sha, recorded = self._recorded()
        pending = {k: v for k, v in recorded.items() if k not in checker.RECORD_KEYS}
        self.git("checkout", "-q", "-b", "side", sha)
        self.put("side.txt", b"x\n")
        self.commit("side work")
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "--no-commit", "side")
        self.put(_REL, pending)
        self.commit("merge that reverts the record")
        self.put(_REL, recorded)
        self.commit("restore the record")
        with patch.object(checker.urllib.request, "urlopen") as api:
            self.assertError("changed at", verify_remote=True)
            api.assert_not_called()

    def test_linear_remove_then_restore_of_a_record_fails(self) -> None:
        _, recorded = self._recorded()
        self.put(_REL, {k: v for k, v in recorded.items() if k not in checker.RECORD_KEYS})
        self.commit("remove the record")
        self.put(_REL, recorded)
        self.commit("restore it")
        self.assertError("recorded_first_run changed at")

    def test_git_read_errors_fail_closed(self) -> None:
        self._recorded()
        real = checker._git

        def failing(cmd: str):  # type: ignore[no-untyped-def]
            def fake(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
                if args and args[0] == cmd:
                    return subprocess.CompletedProcess(list(args), 128, b"", b"fatal")
                return real(repo, *args)

            return fake

        for cmd in ("show", "ls-tree", "rev-list"):
            with self.subTest(command=cmd), patch.object(checker, "_git", failing(cmd)):
                self.assertError("the history cannot be verified")

    def test_stated_figures_must_match_the_counts(self) -> None:
        sha, frozen = self.preregister()
        recorded = self.record(sha, frozen, commit=False)
        run = recorded["recorded_first_run"]
        assert isinstance(run, dict)
        medium = run["MEDIUM"]
        assert isinstance(medium, dict)
        honest = {**medium, "recall": 1.0, "fpr": 0.0, "passes_go_criterion_3": True}
        self.put(
            _REL,
            {
                **recorded,
                "recorded_first_run": {**run, "MEDIUM": honest, "recall_ci95_medium": [0.2065, 1.0]},
            },
        )
        self.assertEqual(self.errors(), [])
        lies = {
            "passes_go_criterion_3": {**honest, "passes_go_criterion_3": False},
            "fpr": {**honest, "fpr": 0.9},
            "recall": {**honest, "recall": 0.5},
        }
        for key, bad in lies.items():
            with self.subTest(field=key):
                self.put(_REL, {**recorded, "recorded_first_run": {**run, "MEDIUM": bad}})
                self.assertError(f"MEDIUM.{key} disagrees")
        self.put(_REL, {**recorded, "recorded_first_run": {**run, "recall_ci95_medium": [0.99, 1.0]}})
        self.assertError("recall_ci95_medium disagrees")

    def test_registry_fields_are_type_strict(self) -> None:
        sha, _ = self._recorded()
        for branch in (None, True, 1):
            with self.subTest(branch=branch):
                entry = {"preregistration_commit": sha, "repository": "o/r", "branch": branch}
                self.put(checker.REGISTRY, {"registered": {_REL: entry}})
                self.assertError("bad branch")

    def test_policy_comparison_is_type_strict(self) -> None:
        sha, frozen = self.preregister(self.frozen(go3_applicable=True))
        recorded = self.record(sha, frozen)
        self.put(_REL, {**recorded, "go3_applicable": 1})
        self.assertError("go3_applicable changed after the pre-registration commit")

    def test_remote_private_must_be_json_false(self) -> None:
        sha, _ = self._recorded()
        payload = {
            "id": 42,
            "head_sha": sha,
            "event": "push",
            "head_branch": "main",
            "created_at": "2026-01-01T10:00:00Z",
            "repository": {"full_name": "o/r", "private": 0},
            "head_repository": {"full_name": "o/r"},
        }
        with patch.object(
            checker.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
        ):
            self.assertError("GitHub reports repository_private=", verify_remote=True)


if __name__ == "__main__":
    unittest.main()
