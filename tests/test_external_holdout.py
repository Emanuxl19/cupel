"""Offline integrity and behavior tests for external real-world holdout manifest benchmarking.

Verifies zero overlap between ``corpus/external-holdout-manifest-v0.json`` and
``corpus/manifest-v0.json``, pinned 40-char commit SHAs, fail-closed fetch/parse
handling in ``corpus_runner.benchmark_manifest``, ref-scoped atomic symlink-safe
caching, strict ``_fetch_via_gh`` / ``download_url`` validation, and CLI
``cupel benchmark-manifest`` exit codes — 100% offline with zero network calls.
"""

from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cupel import cli
from cupel.corpus_runner import _fetch_via_gh, _safe_cache_path, benchmark_manifest, scan_corpus
from cupel.models import Severity

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_V0 = REPO_ROOT / "corpus" / "manifest-v0.json"
EXT_HOLDOUT_MANIFEST = REPO_ROOT / "corpus" / "external-holdout-manifest-v0.json"
EXT_HOLDOUT_MANIFEST_V1 = REPO_ROOT / "corpus" / "external-holdout-manifest-v1.json"
_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")


class TestExternalHoldoutManifestIntegrity(unittest.TestCase):
    def test_external_holdout_manifest_has_zero_repo_overlap_and_pinned_shas(self) -> None:
        m0 = json.loads(MANIFEST_V0.read_text(encoding="utf-8"))
        ext = json.loads(EXT_HOLDOUT_MANIFEST.read_text(encoding="utf-8"))

        self.assertEqual(ext["split"], "external_realworld_holdout")
        cases = ext["cases"]
        self.assertEqual(len(cases), 20)

        m0_repos = {e["repo"].lower() for e in m0["evaluators"]}
        ext_repos = {c["repo"].lower() for c in cases}
        self.assertEqual(
            m0_repos & ext_repos,
            set(),
            f"External holdout MUST have zero repo overlap with manifest-v0: {m0_repos & ext_repos}",
        )
        self.assertGreaterEqual(len(ext_repos), 6)

        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate case IDs in external holdout manifest")

        vuln_count = sum(1 for c in cases if c["expected"] == "VULN")
        safe_count = sum(1 for c in cases if c["expected"] == "SAFE")
        self.assertEqual(vuln_count, 10)
        self.assertEqual(safe_count, 10)

        for c in cases:
            self.assertRegex(c["ref"], _HEX40_RE, f"Case {c['id']} must pin a 40-char commit SHA")
            self.assertTrue(c["path"].endswith(".py"))
            self.assertTrue(c["rationale"].strip())
            if c["expected"] == "VULN":
                self.assertGreaterEqual(len(c["expected_taxonomies"]), 1)
            else:
                self.assertEqual(c["expected_taxonomies"], [])

    def test_external_holdout_manifest_v1_has_zero_overlap_with_v0_and_manifest_v0(self) -> None:
        m0 = json.loads(MANIFEST_V0.read_text(encoding="utf-8"))
        ext0 = json.loads(EXT_HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
        ext1 = json.loads(EXT_HOLDOUT_MANIFEST_V1.read_text(encoding="utf-8"))

        self.assertEqual(ext1["split"], "external_realworld_holdout_v1")
        cases = ext1["cases"]
        self.assertEqual(len(cases), 20)

        prior_repos = {e["repo"].lower() for e in m0["evaluators"]} | {
            c["repo"].lower() for c in ext0["cases"]
        }
        ext1_repos = {c["repo"].lower() for c in cases}
        self.assertEqual(
            prior_repos & ext1_repos,
            set(),
            f"External holdout v1 MUST have zero repo overlap with prior manifests: {prior_repos & ext1_repos}",
        )
        self.assertGreaterEqual(len(ext1_repos), 6)

        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(1 for c in cases if c["expected"] == "VULN"), 10)
        self.assertEqual(sum(1 for c in cases if c["expected"] == "SAFE"), 10)

        seen_vuln_tax: set[str] = set()
        for c in cases:
            self.assertRegex(c["ref"], _HEX40_RE, f"Case {c['id']} must pin a 40-char commit SHA")
            self.assertTrue(c["path"].endswith(".py"))
            self.assertTrue(c["rationale"].strip())
            if c["expected"] == "VULN":
                self.assertGreaterEqual(len(c["expected_taxonomies"]), 1)
                seen_vuln_tax.update(c["expected_taxonomies"])
            else:
                self.assertEqual(c["expected_taxonomies"], [])
        self.assertTrue({"C01", "C02", "C07"}.issubset(seen_vuln_tax))


class TestBenchmarkManifestRunnerAndCli(unittest.TestCase):
    def test_fetch_via_gh_and_safe_cache_path_reject_malformed_inputs(self) -> None:
        bad_targets = [
            ("bad repo/name", "a.py", None),
            ("./repo", "a.py", None),
            ("owner/.", "a.py", None),
            ("-owner/repo", "a.py", None),
            ("owner/-repo", "a.py", None),
            ("owner/repo", "../etc/passwd", None),
            ("owner/repo", "a.py?ref=evil", None),
            ("owner/repo", "a&ref=evil.py", None),
            ("owner/repo", "a b/c.py", None),
            ("owner/repo", "a.py", "main; rm -rf /"),
            ("owner/repo", "a.py", "."),
            ("owner/repo", "a.py", "a//b"),
            ("owner/repo", "a.py", "-flag"),
        ]
        for repo, fpath, ref in bad_targets:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {(repo, fpath, ref)!r}"):
                _fetch_via_gh(repo, fpath, ref=ref)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_id, fpath in (
                ("../escape", "a.py"),
                ("CON", "a.py"),
                ("NUL", "a.py"),
                ("COM1", "a.py"),
                ("CON.foo", "a.py"),
                (".", "a.py"),
                ("foo.", "a.py"),
                (".hidden", "a.py"),
                ("T1", "Makefile"),
                ("T1", "notes.txt"),
            ):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {(bad_id, fpath)!r}"):
                    _safe_cache_path(root, bad_id, fpath)

    def test_benchmark_manifest_ref_scoped_cache_dedup_symlink_and_cli_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache = tmp_path / "cache"
            cache.mkdir()
            manifest_path = tmp_path / "ext.json"
            ref_a = "a" * 40
            ref_b = "b" * 40
            manifest = {
                "suite_name": "mini-ext-holdout",
                "split": "external_realworld_holdout",
                "cases": [
                    {
                        "id": "M-V01",
                        "name": "vuln exec",
                        "ecosystem": "EcoA",
                        "repo": "org/repo-a",
                        "ref": ref_a,
                        "path": "eval.py",
                        "expected": "VULN",
                        "expected_taxonomies": ["C01"],
                    },
                    {
                        "id": "M-S01",
                        "name": "safe math",
                        "ecosystem": "EcoB",
                        "repo": "org/repo-b",
                        "ref": ref_b,
                        "path": "score.py",
                        "expected": "SAFE",
                        "expected_taxonomies": [],
                    },
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            p_v = _safe_cache_path(cache, "M-V01", "eval.py", repo="org/repo-a", ref=ref_a)
            p_s = _safe_cache_path(cache, "M-S01", "score.py", repo="org/repo-b", ref=ref_b)
            p_v.write_text("def evaluate(src):\n    exec(src, {})\n", encoding="utf-8")
            p_s.write_text(
                "import math\ndef score(x):\n    return float(x) if math.isfinite(x) else 0.0\n",
                encoding="utf-8",
            )

            metrics = benchmark_manifest(manifest_path, cache, min_severity=Severity.MEDIUM)
            self.assertEqual((metrics.tp, metrics.tn, metrics.fp, metrics.fn), (1, 1, 0, 0))
            self.assertTrue(metrics.passes_go_criterion_3)

            # Changing pinned ref MUST invalidate cache and trigger fresh fetch!
            manifest_new_ref = json.loads(json.dumps(manifest))
            manifest_new_ref["cases"][0]["ref"] = "c" * 40
            m_ref2 = tmp_path / "ext_ref2.json"
            m_ref2.write_text(json.dumps(manifest_new_ref), encoding="utf-8")
            with patch(
                "cupel.corpus_runner._fetch_via_gh",
                return_value="def evaluate(src):\n    exec(src, {})\n",
            ) as mock_fetch:
                m2 = benchmark_manifest(m_ref2, cache)
            self.assertEqual(mock_fetch.call_count, 1)
            self.assertEqual(m2.tp, 1)

            # Duplicate case IDs MUST fail closed with ValueError
            dup_m = tmp_path / "dup.json"
            dup_m.write_text(
                json.dumps({"cases": [manifest["cases"][0], manifest["cases"][0]]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                benchmark_manifest(dup_m, cache)

            # Symlinked cache file MUST be rejected (no arbitrary read or overwrite)
            with (
                patch.object(Path, "is_symlink", return_value=True),
                self.assertRaises(ValueError),
            ):
                benchmark_manifest(manifest_path, cache)

            # CLI pass (exit 0) in JSON and text modes
            out_json = tmp_path / "report.json"
            buf_j = io.StringIO()
            with redirect_stdout(buf_j):
                rc = cli.main(
                    [
                        "benchmark-manifest",
                        str(manifest_path),
                        "--cache-dir",
                        str(cache),
                        "--format",
                        "json",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf_j.getvalue())["metrics"]["passes_go_criterion_3"])
            self.assertTrue(out_json.exists())

            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                rc_t = cli.main(["benchmark-manifest", str(manifest_path), "--cache-dir", str(cache)])
            self.assertEqual(rc_t, 0)
            self.assertIn("PASS", buf_t.getvalue())

            # Malformed manifest schemas must return structured CLI exit 1 (never uncaught traceback!)
            for label, payload in (
                ("root_list", ["not", "a", "dict"]),
                ("empty_cases", {"cases": []}),
                ("case_not_dict", {"cases": ["oops"]}),
                ("missing_id", {"cases": [{"name": "x", "repo": "o/r", "path": "a.py", "expected": "SAFE"}]}),
                ("missing_expected", {"cases": [{"id": "A1", "name": "x", "repo": "o/r", "path": "a.py"}]}),
            ):
                bm = tmp_path / f"{label}.json"
                bm.write_text(json.dumps(payload), encoding="utf-8")
                buf_e = io.StringIO()
                with redirect_stdout(buf_e):
                    rc_e = cli.main(
                        ["benchmark-manifest", str(bm), "--cache-dir", str(cache), "--format", "json"]
                    )
                self.assertEqual(rc_e, 1, f"{label} must fail closed")
                self.assertIn("error", json.loads(buf_e.getvalue()))

            # Fail closed on syntax/parse error
            p_s.write_text("def broken(:\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                benchmark_manifest(manifest_path, cache)

            buf_err_txt = io.StringIO()
            with redirect_stdout(buf_err_txt):
                rc_err_txt = cli.main(["benchmark-manifest", str(manifest_path), "--cache-dir", str(cache)])
            self.assertEqual(rc_err_txt, 1)
            self.assertIn("ERROR", buf_err_txt.getvalue())

    def test_fetch_via_gh_security_guards_and_scan_corpus_mocked_offline(self) -> None:
        sha40 = "a" * 40
        b64 = base64.b64encode(b"x = 1\n").decode("ascii")
        ok_proc = SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"encoding": "base64", "content": b64}),
            stderr="",
        )
        with patch("cupel.corpus_runner.subprocess.run", return_value=ok_proc) as mock_run:
            txt = _fetch_via_gh("org/repo", "sub/eval.py", ref=sha40)
        self.assertEqual(txt, "x = 1\n")
        called_cmd = mock_run.call_args.args[0]
        self.assertEqual(called_cmd[:3], ["gh", "api", "--"])
        self.assertEqual(called_cmd[3], f"repos/org/repo/contents/sub/eval.py?ref={sha40}")

        # download_url pinned to exact repo + ref succeeds
        p1 = SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"download_url": f"https://raw.githubusercontent.com/org/repo/{sha40}/a.py"}),
            stderr="",
        )
        p2 = SimpleNamespace(returncode=0, stdout="y = 2\n", stderr="")
        with patch("cupel.corpus_runner.subprocess.run", side_effect=[p1, p2]):
            self.assertEqual(_fetch_via_gh("org/repo", "a.py", ref=sha40), "y = 2\n")

        # Cross-repo / wrong-ref / query-token / non-GitHub download_url MUST be rejected!
        for bad_url in (
            "https://evil.example/org/repo/a.py",
            "https://raw.githubusercontent.com/victim-org/private-repo/main/secret.py",
            f"https://raw.githubusercontent.com/org/repo/{'b' * 40}/a.py",
            f"https://raw.githubusercontent.com/org/repo/{sha40}/a.py?token=xyz",
            f"https://raw.githubusercontent.com/org/repo/{sha40}/%2e%2e/secret.py",
            f"https://raw.githubusercontent.com:/org/repo/{sha40}/a.py",
            "https://user:pass@raw.githubusercontent.com/org/repo/main/a.py",
        ):
            p_bad = SimpleNamespace(returncode=0, stdout=json.dumps({"download_url": bad_url}), stderr="")
            with (
                patch("cupel.corpus_runner.subprocess.run", return_value=p_bad),
                self.assertRaises(RuntimeError, msg=f"Must reject download_url {bad_url!r}"),
            ):
                _fetch_via_gh("org/repo", "a.py", ref=sha40)

        # Unhandled gh api anomalies: TimeoutExpired, directory JSON list, non-str base64, non-zero rc
        with (
            patch("cupel.corpus_runner.subprocess.run", side_effect=subprocess.TimeoutExpired(["gh"], 60)),
            self.assertRaises(RuntimeError),
        ):
            _fetch_via_gh("org/repo", "a.py")

        for bad_stdout in (
            json.dumps([{"name": "dir_entry"}]),
            json.dumps({"encoding": "base64", "content": 12345}),
            "not json {",
        ):
            p_anom = SimpleNamespace(returncode=0, stdout=bad_stdout, stderr="")
            with (
                patch("cupel.corpus_runner.subprocess.run", return_value=p_anom),
                self.assertRaises(RuntimeError),
            ):
                _fetch_via_gh("org/repo", "a.py")

        fail_proc = SimpleNamespace(returncode=1, stdout="", stderr="404 Not Found")
        with (
            patch("cupel.corpus_runner.subprocess.run", return_value=fail_proc),
            self.assertRaises(RuntimeError),
        ):
            _fetch_via_gh("org/repo", "missing.py")

        # scan_corpus offline with cached + fetch error record + duplicate id guard
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache = tmp_path / "c"
            cache.mkdir()
            (cache / "T1.py").write_text("def evaluate(s):\n    exec(s, {})\n", encoding="utf-8")
            mpath = tmp_path / "m.json"
            mpath.write_text(
                json.dumps(
                    {
                        "evaluators": [
                            {"id": "T1", "ecosystem": "E", "repo": "o/r", "path": "a.py"},
                            {"id": "T2", "ecosystem": "E", "repo": "o/r", "path": "b.py"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch("cupel.corpus_runner._fetch_via_gh", side_effect=RuntimeError("offline")):
                reps, summary = scan_corpus(mpath, cache)
            self.assertEqual(len(reps), 2)
            self.assertEqual(summary["total_targets"], 2)
            self.assertIn("FetchError", reps[1].parse_error or "")


if __name__ == "__main__":
    unittest.main()
