"""Tests for declarative ``problem.toml`` loader, security validator, and runner bridge.

Covers schema validation, path traversal and Windows filename hygiene,
security invariants (C01, C02, C06, C07, C08), bounded fail-closed TOML
parsing, and CLI ``validate-spec`` / ``run-isolated --spec`` enforcement.
"""

from __future__ import annotations

import copy
import errno
import io
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from cupel import cli
from cupel.spec_loader import _is_safe_relative_path, load_and_validate_spec, validate_spec_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"


def _load_ref_dict() -> dict[str, Any]:
    return tomllib.loads(REF_SPEC_PATH.read_text(encoding="utf-8"))


class TestProblemSpecValidator(unittest.TestCase):
    def test_reference_problem_spec_v0_is_valid(self) -> None:
        rep = load_and_validate_spec(REF_SPEC_PATH)
        self.assertTrue(rep.valid, f"Reference spec must be valid, issues={rep.issues}")
        self.assertEqual(rep.issues, ())
        self.assertIsNotNone(rep.spec)
        assert rep.spec is not None
        self.assertEqual(rep.spec.problem_id, "circle_packing_unit_square_n26")
        self.assertEqual(rep.spec.entrypoint, "solve")
        self.assertEqual(rep.spec.primary_metric, "sum_radii")
        self.assertEqual(rep.spec.timeout_seconds, 20.0)
        self.assertEqual(rep.spec.ipc, "json_or_npz_no_pickle")
        self.assertEqual(rep.spec.seed_file, "seed.py")
        self.assertEqual(rep.spec.output_schema, "schemas/packing.json")
        self.assertEqual(rep.spec.host_module, "evaluator_host.py")
        self.assertEqual(rep.spec.filesystem, "readonly")
        self.assertEqual(rep.spec.certifiers, ("interval_packing_v1",))
        self.assertEqual(rep.spec.auto_repair_ulps, 0)
        self.assertIn(("openevolve", "adapters/openevolve.py"), rep.spec.adapters)

        d = rep.to_dict()
        self.assertTrue(d["valid"])
        self.assertEqual(d["spec"]["problem_id"], "circle_packing_unit_square_n26")
        self.assertEqual(d["spec"]["adapters"]["openevolve"], "adapters/openevolve.py")

    def test_rejects_security_invariant_violations(self) -> None:
        mutations: list[tuple[str, Any, str]] = [
            ("bad_schema", lambda d: d.__setitem__("schema_version", "9.9"), "SPEC-SCHEMA-VERSION"),
            ("unknown_top", lambda d: d.__setitem__("certificaton", {}), "SPEC-UNKNOWN-KEY"),
            (
                "unknown_in_cert",
                lambda d: d["certification"].__setitem__("exact_tolerence", 0.5),
                "SPEC-UNKNOWN-KEY",
            ),
            (
                "unknown_in_budget",
                lambda d: d["budget"].__setitem__("max_cost_typo", 10.0),
                "SPEC-UNKNOWN-KEY",
            ),
            (
                "unknown_in_sandbox",
                lambda d: d["sandbox"].__setitem__("netwrok", "allow"),
                "SPEC-UNKNOWN-KEY",
            ),
            ("in_process", lambda d: d["sandbox"].__setitem__("mode", "in_process"), "SPEC-C01-SANDBOX-MODE"),
            ("net_allow", lambda d: d["sandbox"].__setitem__("network", "allow"), "SPEC-C01-NETWORK"),
            (
                "fs_list_crash_guard",
                lambda d: d["sandbox"].__setitem__("filesystem", ["readonly"]),
                "SPEC-C01-FILESYSTEM",
            ),
            (
                "fs_dict_crash_guard",
                lambda d: d["sandbox"].__setitem__("filesystem", {"mode": "readonly"}),
                "SPEC-C01-FILESYSTEM",
            ),
            (
                "env_not_list",
                lambda d: d["sandbox"].__setitem__("env_allowlist", "FOO"),
                "SPEC-C01-ENV-ALLOWLIST",
            ),
            (
                "env_secret",
                lambda d: d["sandbox"].__setitem__("env_allowlist", ["OPENAI_API_KEY"]),
                "SPEC-C01-ENV-SECRET",
            ),
            ("env_star", lambda d: d["sandbox"].__setitem__("env_allowlist", ["*"]), "SPEC-C01-ENV-SECRET"),
            (
                "env_hijack_python",
                lambda d: d["sandbox"].__setitem__("env_allowlist", ["PYTHONPATH"]),
                "SPEC-C01-ENV-HIJACK",
            ),
            (
                "env_hijack_ld",
                lambda d: d["sandbox"].__setitem__("env_allowlist", ["LD_PRELOAD"]),
                "SPEC-C01-ENV-HIJACK",
            ),
            (
                "env_malformed",
                lambda d: d["sandbox"].__setitem__("env_allowlist", ["FOO=1\nBAR=2"]),
                "SPEC-C01-ENV-INVALID",
            ),
            (
                "env_trailing_newline",
                lambda d: d["sandbox"].__setitem__("env_allowlist", ["OMP_NUM_THREADS\n"]),
                "SPEC-C01-ENV-INVALID",
            ),
            ("pickle_ipc", lambda d: d["sandbox"].__setitem__("ipc", "pickle"), "SPEC-C02-UNSAFE-IPC"),
            (
                "self_score",
                lambda d: d["evaluator"].__setitem__("recomputes_score", False),
                "SPEC-C06-SELF-SCORE",
            ),
            (
                "allow_nan",
                lambda d: d["evaluator"].__setitem__("reject_non_finite", False),
                "SPEC-C07-NON-FINITE",
            ),
            ("bad_obj", lambda d: d["evaluator"].__setitem__("objective", "explode"), "SPEC-EVAL-OBJECTIVE"),
            (
                "bad_metric_ws",
                lambda d: d["evaluator"].__setitem__("primary_metric", " sum_radii "),
                "SPEC-EVAL-METRIC",
            ),
            (
                "loose_tol",
                lambda d: d["certification"].__setitem__("exact_tolerance", 1e-3),
                "SPEC-C08-LOOSE-TOL",
            ),
            (
                "neg_tol",
                lambda d: d["certification"].__setitem__("exact_tolerance", -1e-9),
                "SPEC-C08-LOOSE-TOL",
            ),
            (
                "huge_tol_overflow",
                lambda d: d["certification"].__setitem__("exact_tolerance", 10**400),
                "SPEC-C08-LOOSE-TOL",
            ),
            (
                "geom_no_cert",
                lambda d: d["certification"].__setitem__("required", False),
                "SPEC-C08-CERT-REQUIRED",
            ),
            (
                "geom_case_bypass",
                lambda d: (
                    d["problem"].__setitem__("domain", "Geometry.packing"),
                    d["certification"].__setitem__("required", False),
                ),
                "SPEC-C08-CERT-REQUIRED",
            ),
            (
                "geom_missing_cert",
                lambda d: d.pop("certification"),
                "SPEC-C08-CERT-REQUIRED",
            ),
            (
                "cert_empty_certifiers",
                lambda d: d["certification"].__setitem__("certifiers", []),
                "SPEC-CERT-CERTIFIERS",
            ),
            (
                "cert_bad_certifiers",
                lambda d: d["certification"].__setitem__("certifiers", [123]),
                "SPEC-CERT-CERTIFIERS",
            ),
            (
                "cert_bad_required",
                lambda d: d["certification"].__setitem__("required", "yes"),
                "SPEC-CERT-REQUIRED",
            ),
            (
                "cert_bad_ulps",
                lambda d: d["certification"].__setitem__("auto_repair_ulps", -1),
                "SPEC-CERT-ULPS",
            ),
            (
                "cert_not_table",
                lambda d: d.__setitem__("certification", "none"),
                "SPEC-CERT-TYPE",
            ),
            (
                "bad_ep",
                lambda d: d["candidate"].__setitem__("entrypoint", "solve(); import os"),
                "SPEC-CAND-ENTRYPOINT",
            ),
            (
                "kw_ep",
                lambda d: d["candidate"].__setitem__("entrypoint", "import"),
                "SPEC-CAND-ENTRYPOINT",
            ),
            (
                "ws_lang_bypass",
                lambda d: (
                    d["candidate"].__setitem__("language", " python "),
                    d["candidate"].__setitem__("entrypoint", "solve(); import os"),
                ),
                "SPEC-CAND-LANGUAGE",
            ),
            (
                "bad_mutable_regions",
                lambda d: d["candidate"].__setitem__("mutable_regions", [""]),
                "SPEC-CAND-REGIONS",
            ),
            (
                "path_trav",
                lambda d: d["candidate"].__setitem__("seed_file", "../../etc/passwd"),
                "SPEC-PATH-UNSAFE",
            ),
            (
                "abs_path",
                lambda d: d["evaluator"].__setitem__("host_module", "/tmp/evil.py"),
                "SPEC-PATH-UNSAFE",
            ),
            (
                "bad_adapter_path",
                lambda d: d["adapters"].__setitem__("evil", "..\\evil.py"),
                "SPEC-PATH-UNSAFE",
            ),
            (
                "adapters_not_table",
                lambda d: d.__setitem__("adapters", ["a.py"]),
                "SPEC-ADAPTERS-TYPE",
            ),
            (
                "bool_timeout",
                lambda d: d["sandbox"].__setitem__("timeout_seconds", True),
                "SPEC-SANDBOX-TIMEOUT",
            ),
            (
                "huge_timeout_overflow",
                lambda d: d["sandbox"].__setitem__("timeout_seconds", 10**400),
                "SPEC-SANDBOX-TIMEOUT",
            ),
            (
                "low_mem",
                lambda d: d["sandbox"].__setitem__("memory_mb", 4),
                "SPEC-SANDBOX-MEMORY",
            ),
            (
                "bool_mem",
                lambda d: d["sandbox"].__setitem__("memory_mb", True),
                "SPEC-SANDBOX-MEMORY",
            ),
            ("neg_budget", lambda d: d["budget"].__setitem__("max_llm_cost_usd", -1.0), "SPEC-BUDGET-COST"),
            ("bool_iter", lambda d: d["budget"].__setitem__("max_iterations", True), "SPEC-BUDGET-ITER"),
            ("dup_seeds", lambda d: d["budget"].__setitem__("seeds", [0, 0, 1]), "SPEC-BUDGET-SEEDS"),
            ("empty_seeds", lambda d: d["budget"].__setitem__("seeds", []), "SPEC-BUDGET-SEEDS"),
            (
                "bad_tokens_flag",
                lambda d: d["budget"].__setitem__("track_tokens_by_role", "yes"),
                "SPEC-BUDGET-TOKENS",
            ),
            ("budget_not_table", lambda d: d.__setitem__("budget", 10), "SPEC-BUDGET-TYPE"),
            ("bad_prob_id", lambda d: d["problem"].__setitem__("id", "bad id"), "SPEC-PROBLEM-ID"),
            ("bad_domain", lambda d: d["problem"].__setitem__("domain", ""), "SPEC-PROBLEM-DOMAIN"),
            ("bad_summary", lambda d: d["problem"].__setitem__("summary", 42), "SPEC-PROBLEM-SUMMARY"),
            ("bad_license", lambda d: d["problem"].__setitem__("license", 123), "SPEC-PROBLEM-LICENSE"),
            (
                "bad_src_repo",
                lambda d: d["problem"].__setitem__("source_repo", 123),
                "SPEC-PROBLEM-SOURCE_REPO",
            ),
            ("bad_adapter_key", lambda d: d["adapters"].__setitem__("bad key", "a.py"), "SPEC-ADAPTERS-KEY"),
            ("missing_sandbox", lambda d: d.pop("sandbox"), "SPEC-MISSING-SECTION"),
        ]
        for label, mutate, expected_code in mutations:
            data = copy.deepcopy(_load_ref_dict())
            mutate(data)
            rep = validate_spec_dict(data, source_path=f"{label}.toml")
            self.assertFalse(rep.valid, f"Mutation {label} MUST fail validation")
            codes = {i.code for i in rep.issues}
            self.assertIn(expected_code, codes, f"Mutation {label} expected {expected_code}, got {codes}")

    def test_non_dict_root_and_clean_env_allowlist_and_non_geometry_domain(self) -> None:
        rep_root = validate_spec_dict(["not", "a", "table"])  # type: ignore[arg-type]
        self.assertFalse(rep_root.valid)
        self.assertEqual(rep_root.issues[0].code, "SPEC-ROOT-TYPE")

        data = _load_ref_dict()
        data["problem"]["domain"] = "algorithms.sorting"
        data.pop("certification")
        data["sandbox"]["env_allowlist"] = ["OMP_NUM_THREADS"]
        rep_ok = validate_spec_dict(data)
        self.assertTrue(rep_ok.valid, f"Expected valid spec, got {rep_ok.issues}")
        assert rep_ok.spec is not None
        self.assertEqual(rep_ok.spec.env_allowlist, ("OMP_NUM_THREADS",))
        self.assertFalse(rep_ok.spec.certification_required)

    def test_safe_relative_path_hygiene_blocks_bypasses(self) -> None:
        unsafe_paths: list[Any] = [
            None,
            123,
            "",
            "   ",
            " /etc/passwd",
            " ~root/a.py",
            "seed.py ",
            "seed.py\n",
            "seed.py\x1b[31m",
            "seed.py\x00.txt",
            "seed.py:ads",
            "foo:bar/baz.py",
            "C:foo.py",
            "C:\\evil.py",
            "\\\\server\\share\\a.py",
            "\\\\?\\C:\\evil.py",
            ".",
            "./",
            "a/./b.py",
            "a//b.py",
            "a/../b.py",
            "a\\..\\b.py",
            "sub/foo./bar.py",
            "sub/foo /bar.py",
            "CON",
            "sub/NUL.py",
            "COM1.txt",
            "LPT9",
            "dir/",
        ]
        for bad in unsafe_paths:
            self.assertFalse(_is_safe_relative_path(bad), f"Expected unsafe path rejected: {bad!r}")

        for good in ("seed.py", "schemas/packing.json", "adapters/openevolve.py", "a/b/c_1.py"):
            self.assertTrue(_is_safe_relative_path(good), f"Expected valid relative path accepted: {good!r}")

    def test_rejects_malformed_adversarial_toml_and_filesystem_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            bad = tmp_path / "broken.toml"
            bad.write_text("schema_version = [unclosed\n", encoding="utf-8")
            rep_bad = load_and_validate_spec(bad)
            self.assertFalse(rep_bad.valid)
            self.assertEqual(rep_bad.issues[0].code, "SPEC-PARSE-ERROR")

            # Deeply nested TOML triggers RecursionError in tomllib.loads
            deep_arr = tmp_path / "deep_arr.toml"
            deep_arr.write_text("a = " + ("[" * 1500) + ("]" * 1500) + "\n", encoding="utf-8")
            rep_deep = load_and_validate_spec(deep_arr)
            self.assertFalse(rep_deep.valid)
            self.assertEqual(rep_deep.issues[0].code, "SPEC-PARSE-ERROR")

            # 5000-digit int triggers CPython ValueError (> 4300 digits)
            big_int = tmp_path / "big_int.toml"
            big_int.write_text("x = " + ("1" * 5000) + "\n", encoding="utf-8")
            rep_big = load_and_validate_spec(big_int)
            self.assertFalse(rep_big.valid)
            self.assertEqual(rep_big.issues[0].code, "SPEC-PARSE-ERROR")

            # Invalid UTF-8 bytes
            bad_utf8 = tmp_path / "bad_utf8.toml"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            rep_utf8 = load_and_validate_spec(bad_utf8)
            self.assertFalse(rep_utf8.valid)
            self.assertEqual(rep_utf8.issues[0].code, "SPEC-PARSE-ERROR")

            # Oversized file (> 256 KiB)
            huge = tmp_path / "huge.toml"
            huge.write_text("# " + ("A" * 300_000) + "\n", encoding="utf-8")
            rep_huge = load_and_validate_spec(huge)
            self.assertFalse(rep_huge.valid)
            self.assertEqual(rep_huge.issues[0].code, "SPEC-TOO-LARGE")

            # Missing file
            rep_miss = load_and_validate_spec(tmp_path / "nope.toml")
            self.assertFalse(rep_miss.valid)
            self.assertEqual(rep_miss.issues[0].code, "SPEC-IO-ERROR")

            # Directory (non-regular file)
            rep_dir = load_and_validate_spec(tmp_path)
            self.assertFalse(rep_dir.valid)
            self.assertEqual(rep_dir.issues[0].code, "SPEC-IO-ERROR")

            # Embedded NUL byte in path
            rep_nul = load_and_validate_spec("foo\x00bar.toml")
            self.assertFalse(rep_nul.valid)
            self.assertEqual(rep_nul.issues[0].code, "SPEC-IO-ERROR")

            # Symlink detection via is_symlink() and ELOOP race fallback
            with patch.object(Path, "is_symlink", return_value=True):
                rep_sym = load_and_validate_spec(REF_SPEC_PATH)
            self.assertFalse(rep_sym.valid)
            self.assertEqual(rep_sym.issues[0].code, "SPEC-SYMLINK")

            with (
                patch.object(Path, "is_symlink", return_value=False),
                patch.object(os, "open", side_effect=OSError(errno.ELOOP, "Too many symbolic links")),
            ):
                rep_eloop = load_and_validate_spec(REF_SPEC_PATH)
            self.assertFalse(rep_eloop.valid)
            self.assertEqual(rep_eloop.issues[0].code, "SPEC-SYMLINK")


class TestCliValidateSpecAndRunnerBridge(unittest.TestCase):
    def test_cli_validate_spec_pass_and_fail_closed_text_and_json(self) -> None:
        buf_ok = io.StringIO()
        with redirect_stdout(buf_ok):
            rc_ok = cli.main(["validate-spec", str(REF_SPEC_PATH), "--format", "json"])
        self.assertEqual(rc_ok, 0)
        parsed = json.loads(buf_ok.getvalue())
        self.assertTrue(parsed["valid"])

        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            rc_txt = cli.main(["validate-spec", str(REF_SPEC_PATH)])
        self.assertEqual(rc_txt, 0)
        self.assertIn("VALID", buf_txt.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            bad_spec = Path(tmp) / "unsafe.toml"
            bad_spec.write_text(
                REF_SPEC_PATH.read_text(encoding="utf-8").replace(
                    'ipc = "json_or_npz_no_pickle"', 'ipc = "pickle"'
                ),
                encoding="utf-8",
            )
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = cli.main(["validate-spec", str(bad_spec), "--format", "json"])
            self.assertEqual(rc_fail, 1)
            fail_data = json.loads(buf_fail.getvalue())
            self.assertFalse(fail_data["valid"])
            self.assertTrue(any(i["code"] == "SPEC-C02-UNSAFE-IPC" for i in fail_data["issues"]))

            buf_fail_txt = io.StringIO()
            with redirect_stdout(buf_fail_txt):
                rc_fail_txt = cli.main(["validate-spec", str(bad_spec)])
            self.assertEqual(rc_fail_txt, 1)
            self.assertIn("INVALID", buf_fail_txt.getvalue())
            self.assertIn("SPEC-C02-UNSAFE-IPC", buf_fail_txt.getvalue())

    def test_cli_run_isolated_with_spec_bridge_enforces_strict_contract(self) -> None:
        base_toml = REF_SPEC_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand = tmp_path / "cand.py"
            cand.write_text("def solve():\n    return {'sum_radii': 2.5, 'extra': 1.0}\n", encoding="utf-8")

            # Valid execution with spec + tighter timeout + additional --require-key (union)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "run-isolated",
                        str(cand),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--timeout",
                        "5",
                        "--require-key",
                        "extra",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["entrypoint"], "solve")
            self.assertEqual(out["output"]["sum_radii"], 2.5)

            # Passing --require-key must NOT drop spec.primary_metric ("sum_radii")
            missing_primary = tmp_path / "missing_primary.py"
            missing_primary.write_text("def solve():\n    return {'extra': 1.0}\n", encoding="utf-8")
            buf_mp = io.StringIO()
            with redirect_stdout(buf_mp):
                rc_mp = cli.main(
                    [
                        "run-isolated",
                        str(missing_primary),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--require-key",
                        "extra",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_mp, 1)
            self.assertEqual(json.loads(buf_mp.getvalue())["rejection_reason"], "missing_score_key")

            # --timeout exceeding spec.timeout_seconds must fail closed
            buf_to = io.StringIO()
            with redirect_stdout(buf_to):
                rc_to = cli.main(
                    [
                        "run-isolated",
                        str(cand),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--timeout",
                        "999",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_to, 1)
            self.assertIn("spec_policy_violation", json.loads(buf_to.getvalue())["rejection_reason"])

            # Conflicting --entrypoint must fail closed
            buf_ep = io.StringIO()
            with redirect_stdout(buf_ep):
                rc_ep = cli.main(
                    [
                        "run-isolated",
                        str(cand),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--entrypoint",
                        "other_fn",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_ep, 1)
            self.assertIn("spec_policy_violation", json.loads(buf_ep.getvalue())["rejection_reason"])

            # Unsupported spec policies: non-Python language, npz_no_pickle IPC, bwrap/container, non-empty env_allowlist
            policy_cases = [
                ("rust_lang", base_toml.replace('language = "python"', 'language = "rust"')),
                ("npz_ipc", base_toml.replace('ipc = "json_or_npz_no_pickle"', 'ipc = "npz_no_pickle"')),
                ("bwrap_mode", base_toml.replace('mode = "auto"', 'mode = "bwrap"')),
                ("env_allow", base_toml.replace("env_allowlist = []", 'env_allowlist = ["OMP_NUM_THREADS"]')),
            ]
            for label, toml_text in policy_cases:
                sp = tmp_path / f"{label}.toml"
                sp.write_text(toml_text, encoding="utf-8")
                buf_p = io.StringIO()
                with redirect_stdout(buf_p):
                    rc_p = cli.main(["run-isolated", str(cand), "--spec", str(sp), "--format", "json"])
                self.assertEqual(rc_p, 1, f"Policy {label} MUST fail closed")
                self.assertIn(
                    "unsupported_spec_policy",
                    json.loads(buf_p.getvalue())["rejection_reason"],
                    f"Policy {label} unexpected reason",
                )

            # Invalid spec in text mode must fail closed cleanly
            bad_spec = tmp_path / "unsafe.toml"
            bad_spec.write_text(
                base_toml.replace('ipc = "json_or_npz_no_pickle"', 'ipc = "pickle"'),
                encoding="utf-8",
            )
            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = cli.main(["run-isolated", str(cand), "--spec", str(bad_spec)])
            self.assertEqual(rc_txt, 1)
            self.assertIn("REJECTED (invalid_spec:", buf_txt.getvalue())


if __name__ == "__main__":
    unittest.main()
