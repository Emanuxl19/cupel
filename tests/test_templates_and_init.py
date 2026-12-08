"""Tests for SPEC-020 (P3.2): contract item count, ``cupel-guard init`` templates and README framing."""

from __future__ import annotations

import io
import json
import math
import os
import shlex
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from test_architecture import (
    FORBIDDEN_EXEC_CALLS,
    FORBIDDEN_PURE_IMPORTS,
    SRC_ROOT,
    _find_direct_calls,
    _parse_imports,
    _top_internal_deps,
)

from cupel import _safe_io, cli
from cupel._safe_io import SafeWriteError, write_new_files
from cupel.pipeline import compile_pipeline_config, evaluate_candidate
from cupel.spec_loader import load_and_validate_spec, validate_spec_dict
from cupel.templates import TEMPLATE_NAMES, render_template

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_TOML = (REPO_ROOT / "docs" / "problem-spec-v0.toml").read_text(encoding="utf-8")
FILES = ("problem.toml", "seed.py", "README.md")


def run_cli(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(list(argv))
    return code, buf.getvalue()


def circle_spec(expected: str | None, *, required: bool = True) -> str:
    text = BASE_TOML
    if expected is not None:
        text = text.replace("auto_repair_ulps = 0", f"auto_repair_ulps = 0\nexpected_items = {expected}")
    if not required:
        text = (
            text.replace("required = true", "required = false")
            .replace('certifiers = ["interval_packing_v1"]', "certifiers = []")
            .replace('domain = "geometry.packing"', 'domain = "algebra.misc"')
        )
    return text


def grid_candidate(count: int) -> str:
    return (
        "def solve():\n"
        f"    n = {count}\n"
        "    return {'centers': [[(k + 0.5) / n, 0.5] for k in range(n)], 'radii': [0.4 / n] * n}\n"
    )


class _TmpDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.write_bytes(text.encode("utf-8"))
        return path


class TestContractExpectedItems(_TmpDirCase):
    def test_loader_accepts_and_stores_expected_items(self) -> None:
        rep = load_and_validate_spec(self.write("ok.toml", circle_spec("26")))
        self.assertTrue(rep.valid, rep.issues)
        assert rep.spec is not None
        self.assertEqual(rep.spec.expected_items, 26)
        self.assertEqual(rep.spec.to_dict()["expected_items"], 26)
        base = load_and_validate_spec(self.write("base.toml", circle_spec(None)))
        assert base.spec is not None
        self.assertIsNone(base.spec.expected_items)

    def test_loader_rejects_invalid_expected_items(self) -> None:
        for bad in ("0", "-1", "1000001", "true", "26.0", '"26"', "[26]", "nan"):
            rep = load_and_validate_spec(self.write("bad.toml", circle_spec(bad)))
            self.assertFalse(rep.valid, f"expected_items = {bad} must be rejected")
            self.assertIn(("SPEC-CERT-EXPECTED-ITEMS", "HIGH"), {(i.code, i.severity) for i in rep.issues})
        ok_max = load_and_validate_spec(self.write("max.toml", circle_spec("1000000")))
        self.assertTrue(ok_max.valid, ok_max.issues)

    def test_contract_count_is_enforced_without_any_cli_flag(self) -> None:
        spec = self.write("c.toml", circle_spec("26"))
        ok = evaluate_candidate(self.write("ok.py", grid_candidate(26)), spec)
        self.assertTrue(ok.ok, ok)
        res = evaluate_candidate(self.write("more.py", grid_candidate(27)), spec)
        self.assertEqual(res.rejection_reason, "cardinality_mismatch: expected 26 items, got 27")

    def test_cli_flag_may_only_repeat_the_contract_value(self) -> None:
        spec = self.write("c.toml", circle_spec("26"))
        self.assertEqual(compile_pipeline_config(spec, expected_items=26).expected_items, 26)
        self.assertEqual(compile_pipeline_config(spec).expected_items, 26)
        with self.assertRaises(ValueError) as cm:
            compile_pipeline_config(spec, expected_items=27)
        self.assertEqual(
            str(cm.exception),
            "spec_policy_violation: --expected-items 27 conflicts with spec certification.expected_items 26",
        )
        no_contract = self.write("n.toml", circle_spec(None))
        self.assertEqual(compile_pipeline_config(no_contract, expected_items=27).expected_items, 27)
        code, out = run_cli(
            "evaluate",
            str(self.write("ok.py", grid_candidate(26))),
            "--spec",
            str(spec),
            "--expected-items",
            "25",
        )
        self.assertEqual(code, 1)
        self.assertIn("spec_policy_violation", out)

    def test_contract_count_outside_backend_range_or_without_certification_fails_at_compile(self) -> None:
        with self.assertRaises(ValueError) as cm:
            compile_pipeline_config(self.write("big.toml", circle_spec("501")))
        self.assertIn("invalid_spec_params: certification.expected_items 501", str(cm.exception))
        tammes = circle_spec("1").replace(
            'certifiers = ["interval_packing_v1"]', 'certifiers = ["interval_tammes_v1"]'
        )
        with self.assertRaises(ValueError) as cm2:
            compile_pipeline_config(self.write("tm.toml", tammes))
        self.assertIn("invalid_spec_params:", str(cm2.exception))
        with self.assertRaises(ValueError) as cm3:
            compile_pipeline_config(
                self.write("opt.toml", circle_spec("26", required=False)), host_scorer=lambda o: 1.0
            )
        self.assertIn("invalid_spec_params: certification.expected_items requires", str(cm3.exception))

    def test_out_of_range_override_is_a_policy_conflict_and_non_int_is_invalid(self) -> None:
        spec = self.write("c.toml", circle_spec("26"))
        for bad in (501, 0, -5):
            with self.assertRaises(ValueError) as cm:
                compile_pipeline_config(spec, expected_items=bad)
            self.assertTrue(str(cm.exception).startswith("spec_policy_violation:"), (bad, str(cm.exception)))
        for junk in (True, "26", 26.0):
            with self.assertRaises(ValueError) as cm2:
                compile_pipeline_config(spec, expected_items=junk)  # type: ignore[arg-type]
            self.assertTrue(str(cm2.exception).startswith("invalid_input:"), (junk, str(cm2.exception)))

    def test_contract_count_holds_through_cli_factory_and_adapters(self) -> None:
        from cupel.adapters import make_shinkaevolve_evaluator
        from cupel.pipeline import make_openevolve_evaluator

        spec = self.write("c.toml", circle_spec("26"))
        good, more = self.write("ok.py", grid_candidate(26)), self.write("more.py", grid_candidate(27))
        self.assertEqual(run_cli("evaluate", str(good), "--spec", str(spec), "--expected-items", "26")[0], 0)
        code, out = run_cli("evaluate", str(more), "--spec", str(spec))
        self.assertEqual(code, 1)
        self.assertIn("cardinality_mismatch: expected 26 items, got 27", out)
        oe = make_openevolve_evaluator(spec)
        self.assertEqual(oe(more)["certified"], 0.0)
        self.assertEqual(oe(good)["certified"], 1.0)
        sh = make_shinkaevolve_evaluator(spec)
        self.assertFalse(sh(more)[1])
        self.assertTrue(sh(good)[1])
        with self.assertRaises(ValueError):
            make_openevolve_evaluator(spec, expected_items=27)
        with self.assertRaises(ValueError):
            make_shinkaevolve_evaluator(spec, expected_items=27)

    def test_optional_certification_reports_the_count_contradiction_first(self) -> None:
        text = (
            circle_spec("26")
            .replace("required = true", "required = false")
            .replace('domain = "geometry.packing"', 'domain = "algebra.misc"')
        )
        with self.assertRaises(ValueError) as cm:
            compile_pipeline_config(self.write("o.toml", text), host_scorer=lambda o: 1.0)
        self.assertIn("invalid_spec_params: certification.expected_items requires", str(cm.exception))

    def test_run_isolated_is_documented_as_a_runner_diagnostic(self) -> None:
        target = self.tmp / "mm"
        self.assertEqual(run_cli("init", str(target), "--template", "matmul-tensor")[0], 0)
        code, out = run_cli("run-isolated", str(target / "seed.py"), "--spec", str(target / "problem.toml"))
        self.assertEqual(code, 1)  # pre-existing behavior: --spec requires the primary metric key
        self.assertIn("missing_score_key", out)
        self.assertIn("does not certify", out)
        self.assertIn("cupel-guard evaluate", out)


class TestTemplateRendering(unittest.TestCase):
    def test_templates_render_three_valid_deterministic_files(self) -> None:
        self.assertEqual(TEMPLATE_NAMES, ("cap-set", "circle-packing", "matmul-tensor"))
        for name in TEMPLATE_NAMES:
            files = render_template(name)
            self.assertEqual(tuple(files), FILES)
            self.assertEqual(files, render_template(name))
            for text in files.values():
                self.assertNotIn("\r", text)
                self.assertTrue(text.endswith("\n"))
            rep = validate_spec_dict(tomllib.loads(files["problem.toml"]))
            self.assertTrue(rep.valid, (name, rep.issues))
            seed = files["seed.py"]
            self.assertIn("# EVOLVE-BLOCK-START", seed)
            self.assertIn("# EVOLVE-BLOCK-END", seed)
            self.assertIn("def solve():", seed)
            self.assertNotIn("score", seed.split("# EVOLVE-BLOCK-START", 1)[1])
            compile(seed, "seed.py", "exec")

    def test_contract_facts_per_template(self) -> None:
        def spec_of(name: str, **params: int) -> Any:
            rep = validate_spec_dict(tomllib.loads(render_template(name, **params)["problem.toml"]))
            assert rep.spec is not None
            return rep.spec

        cp = spec_of("circle-packing", items=7)
        self.assertEqual(
            (cp.certifiers, cp.objective, cp.expected_items), (("interval_packing_v1",), "maximize", 7)
        )
        cs = spec_of("cap-set", dimension=5)
        self.assertEqual(
            (cs.certifiers, cs.objective, cs.certification_params),
            (("exact_cap_set_v1",), "maximize", (("dimension", 5),)),
        )
        mm = spec_of("matmul-tensor", n=2, m=3, p=4)
        self.assertEqual(mm.objective, "minimize")
        self.assertEqual(mm.certification_params, (("m", 3), ("n", 2), ("p", 4)))
        self.assertIsNone(mm.expected_items)

    def test_sandbox_mode_is_rendered_with_an_honest_caveat(self) -> None:
        auto = render_template("cap-set")
        self.assertIn('mode = "auto"', auto["problem.toml"])
        self.assertIn("NOT a security sandbox", auto["problem.toml"])
        self.assertIn("--sandbox-mode container", auto["README.md"])
        box = render_template("cap-set", sandbox_mode="container")
        self.assertIn('mode = "container"', box["problem.toml"])
        self.assertIn("--sandbox container", box["problem.toml"])
        rep = validate_spec_dict(tomllib.loads(box["problem.toml"]))
        self.assertTrue(rep.valid, rep.issues)
        assert rep.spec is not None
        self.assertEqual(rep.spec.sandbox_mode, "container")
        self.assertEqual(box["seed.py"], auto["seed.py"])
        bwrap_box = render_template("cap-set", sandbox_mode="bwrap")
        self.assertIn('mode = "bwrap"', bwrap_box["problem.toml"])
        self.assertIn("--sandbox bwrap", bwrap_box["problem.toml"])
        bwrap_rep = validate_spec_dict(tomllib.loads(bwrap_box["problem.toml"]))
        self.assertTrue(bwrap_rep.valid, bwrap_rep.issues)
        assert bwrap_rep.spec is not None
        self.assertEqual(bwrap_rep.spec.sandbox_mode, "bwrap")
        self.assertEqual(bwrap_box["seed.py"], auto["seed.py"])
        for bad in ("subprocess", "docker", "", "Container", "Bwrap"):
            with self.assertRaises(ValueError):
                render_template("cap-set", sandbox_mode=bad)

    def test_invalid_template_or_params_raise_value_error(self) -> None:
        bad_calls: list[tuple[str, dict[str, Any]]] = [
            ("nope", {}),
            ("circle-packing", {"items": 0}),
            ("circle-packing", {"items": 501}),
            ("circle-packing", {"items": True}),
            ("circle-packing", {"dimension": 4}),
            ("cap-set", {"dimension": 0}),
            ("cap-set", {"dimension": 11}),
            ("cap-set", {"dimension": 4.0}),
            ("cap-set", {"items": 3}),
            ("matmul-tensor", {"n": 6}),
            ("matmul-tensor", {"p": 0}),
            ("matmul-tensor", {"dimension": 2}),
        ]
        for name, params in bad_calls:
            with self.assertRaises(ValueError, msg=f"{name} {params}"):
                render_template(name, **params)


class TestInitCommand(_TmpDirCase):
    def init(self, directory: Path, *args: str) -> tuple[int, str]:
        return run_cli("init", str(directory), *args)

    def test_default_scaffolds_validate_and_certify_end_to_end(self) -> None:
        expected = {
            "circle-packing": 26 * 0.99 * min(1 / 12, 1 / 10),
            "cap-set": 256.0,
            "matmul-tensor": 8.0,
        }
        for name, score in expected.items():
            first, second = self.tmp / f"{name}-a", self.tmp / f"{name}-b"
            code, out = self.init(first, "--template", name)
            self.assertEqual(code, 0, out)
            self.assertEqual(sorted(p.name for p in first.iterdir()), sorted(FILES))
            code2, out2 = self.init(second, "--template", name)
            self.assertEqual(code2, 0, out2)
            for fname in FILES:
                self.assertEqual((first / fname).read_bytes(), (second / fname).read_bytes())
                self.assertEqual((first / fname).read_bytes(), render_template(name)[fname].encode("utf-8"))
            self.assertEqual(run_cli("validate-spec", str(first / "problem.toml"))[0], 0)
            code, out = run_cli(
                "evaluate", str(first / "seed.py"), "--spec", str(first / "problem.toml"), "--format", "json"
            )
            self.assertEqual(code, 0, (name, out))
            payload = json.loads(out)
            self.assertTrue(payload["ok"] and payload["certified_valid"], (name, payload))
            self.assertAlmostEqual(payload["score"], score, places=12)
            if name == "matmul-tensor":
                self.assertAlmostEqual(payload["openevolve_metrics"]["combined_score"], 1 / 9, places=12)
                self.assertEqual(payload["openevolve_metrics"]["rank"], 8.0)

    def test_parameter_sweeps_certify(self) -> None:
        cases: list[tuple[str, list[str], float]] = []
        for items in (1, 2, 7, 26, 100, 500):
            cols = math.ceil(math.sqrt(items))
            rows = math.ceil(items / cols)
            cases.append(
                (
                    "circle-packing",
                    ["--items", str(items)],
                    items * 0.99 * min(1 / (2 * cols), 1 / (2 * rows)),
                )
            )
        cases += [("cap-set", ["--dimension", str(d)], float(2**d)) for d in (1, 5, 10)]
        cases += [
            ("matmul-tensor", ["--n", str(n), "--m", str(m), "--p", str(p)], float(n * m * p))
            for n, m, p in ((1, 1, 1), (2, 3, 4), (5, 5, 5))
        ]
        for i, (name, extra, score) in enumerate(cases):
            target = self.tmp / f"sweep{i}"
            code, out = self.init(target, "--template", name, *extra)
            self.assertEqual(code, 0, out)
            res = evaluate_candidate(target / "seed.py", target / "problem.toml")
            self.assertTrue(res.ok, (name, extra, res))
            self.assertAlmostEqual(res.score, score, places=9, msg=f"{name} {extra}")

    def test_invalid_arguments_exit_one_and_write_nothing(self) -> None:
        bad: list[list[str]] = [
            ["--template", "circle-packing", "--items", value]
            for value in ("0", "501", "abc", "True", "2.5", "-3", "+3", " 3", "3 ", "\uff13", "12345678", "")
        ]
        bad += [
            ["--template", "circle-packing", "--dimension", "4"],
            ["--template", "cap-set", "--dimension", "0"],
            ["--template", "cap-set", "--dimension", "11"],
            ["--template", "matmul-tensor", "--n", "6"],
            ["--template", "matmul-tensor", "--m", "x"],
            ["--template", "nope"],
            ["--template", "cap-set", "--sandbox", "subprocess"],
            [],
        ]
        for i, args in enumerate(bad):
            target = self.tmp / f"bad{i}"
            code, _ = self.init(target, *args)
            self.assertEqual(code, 1, args)
            self.assertFalse(target.exists(), f"{args} must not create {target}")
        self.assertEqual(run_cli("init", "--template", "cap-set")[0], 1)

    def test_existing_targets_are_never_overwritten(self) -> None:
        for kind in ("file", "dir"):
            for fname in FILES:
                target = self.tmp / f"exists-{kind}-{fname}"
                target.mkdir()
                if kind == "file":
                    (target / fname).write_bytes(b"keep me\n")
                else:
                    (target / fname).mkdir()
                code, out = self.init(target, "--template", "cap-set")
                self.assertEqual(code, 1, out)
                self.assertEqual(sorted(p.name for p in target.iterdir()), [fname])
                if kind == "file":
                    self.assertEqual((target / fname).read_bytes(), b"keep me\n")
        missing_parent = self.tmp / "no" / "such" / "dir"
        self.assertEqual(self.init(missing_parent, "--template", "cap-set")[0], 1)
        self.assertFalse((self.tmp / "no").exists())
        a_file = self.write("plain.txt", "x")
        self.assertEqual(self.init(a_file, "--template", "cap-set")[0], 1)
        self.assertEqual(a_file.read_bytes(), b"x")

    def symlink_or_skip(self, src: Path, dst: Path, *, directory: bool = False) -> None:
        try:
            os.symlink(src, dst, target_is_directory=directory)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

    def test_dangling_symlink_target_is_refused(self) -> None:
        target = self.tmp / "links"
        target.mkdir()
        self.symlink_or_skip(self.tmp / "nowhere.txt", target / "README.md")
        self.assertEqual(self.init(target, "--template", "cap-set")[0], 1)
        self.assertFalse((self.tmp / "nowhere.txt").exists())
        self.assertFalse((target / "problem.toml").exists())

    def test_symlinked_target_directory_is_refused_and_ancestors_are_resolved_once(self) -> None:
        real = self.tmp / "real"
        real.mkdir()
        self.symlink_or_skip(real, self.tmp / "alias", directory=True)
        self.assertEqual(self.init(self.tmp / "alias", "--template", "cap-set")[0], 1)
        self.assertEqual(list(real.iterdir()), [])
        # A symlinked ancestor is resolved once (e.g. macOS /tmp -> /private/tmp); files land in the real dir.
        self.assertEqual(self.init(self.tmp / "alias" / "proj", "--template", "cap-set")[0], 0)
        self.assertEqual(sorted(p.name for p in (real / "proj").iterdir()), sorted(FILES))

    def test_list_and_json_output_with_literal_next_steps(self) -> None:
        code, out = run_cli("init", "--list")
        self.assertEqual(code, 0)
        for name in TEMPLATE_NAMES:
            self.assertIn(name, out)
        target = self.tmp / "my pack"
        code, out = self.init(target, "--template", "matmul-tensor", "--format", "json")
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["template"], "matmul-tensor")
        self.assertEqual([Path(f).name for f in payload["files"]], list(FILES))
        validate, evaluate = payload["next_steps"]
        self.assertEqual(validate[:2], ["cupel-guard", "validate-spec"])
        self.assertEqual(evaluate[:2], ["cupel-guard", "evaluate"])
        for argv_path in (validate[2], evaluate[2], evaluate[4]):
            self.assertTrue(os.path.isabs(argv_path) and os.path.isfile(argv_path), argv_path)
        # Text output must quote literally for the shell that prints it, including $, ' and leading -.
        for i, odd in enumerate(("pack$HOME", "it's here", "-dash")):
            code, out = run_cli("init", str(self.tmp / f"q{i}" / odd), "--template", "cap-set")
            if code == 1 and not (self.tmp / f"q{i}").exists():
                (self.tmp / f"q{i}").mkdir()
                code, out = run_cli("init", str(self.tmp / f"q{i}" / odd), "--template", "cap-set")
            self.assertEqual(code, 0, out)
            line = [ln for ln in out.splitlines() if "validate-spec" in ln][0].strip()
            quoted_path = line.split("validate-spec ", 1)[1]
            real = str(Path(os.path.realpath(self.tmp / f"q{i}")) / odd / "problem.toml")
            if os.name == "nt":  # PowerShell literal string: '...' with '' for a quote, or a bare safe path
                parsed = quoted_path[1:-1].replace("''", "'") if quoted_path.startswith("'") else quoted_path
                self.assertEqual(parsed, real)
                if "$" in real or "'" in real or " " in real:
                    self.assertTrue(quoted_path.startswith("'"), quoted_path)
            else:
                self.assertEqual(shlex.split(quoted_path), [real])


class TestSafeWriter(_TmpDirCase):
    def entries(self) -> list[str]:
        return sorted(p.name for p in self.tmp.iterdir())

    def failing_write(self, fail_on: int) -> Any:
        calls = {"n": 0}
        real = _safe_io._write_all

        def write(fd: int, data: bytes) -> None:
            calls["n"] += 1
            if calls["n"] == fail_on:
                raise OSError("disk full")
            real(fd, data)

        return write

    def test_publishes_atomically_and_leaves_nothing_on_failure(self) -> None:
        before = self.entries()
        with (
            patch.object(_safe_io, "_write_all", self.failing_write(2)),
            self.assertRaises(SafeWriteError) as cm,
        ):
            write_new_files(self.tmp / "w", {"a.txt": "A\n", "b.txt": "B\n", "c.txt": "C\n"})
        self.assertEqual(cm.exception.code, "io_error")
        self.assertEqual(cm.exception.residual, ())
        self.assertEqual(
            self.entries(), before, "neither the target nor the private staging directory may remain"
        )
        written = write_new_files(self.tmp / "w", {"a.txt": "A\n", "b.txt": "B\n"})
        self.assertEqual([Path(p).name for p in written], ["a.txt", "b.txt"])
        self.assertEqual(self.entries(), [*before, "w"])

    def test_existing_directory_is_refused_untouched(self) -> None:
        existing = self.tmp / "pre"
        existing.mkdir()
        (existing / "theirs.txt").write_bytes(b"theirs\n")
        with self.assertRaises(SafeWriteError) as cm:
            write_new_files(existing, {"a.txt": "A\n"})
        self.assertEqual(cm.exception.code, "exists")
        self.assertEqual(sorted(p.name for p in existing.iterdir()), ["theirs.txt"])

    def test_target_appearing_before_publish_is_never_overwritten(self) -> None:
        target = self.tmp / "late"
        real_create = _safe_io._create_exclusive

        def create(path: str) -> int:
            if not target.exists():
                target.mkdir()
                (target / "intruder.txt").write_bytes(b"intruder\n")
            return real_create(path)

        before = self.entries()
        with patch.object(_safe_io, "_create_exclusive", create), self.assertRaises(SafeWriteError) as cm:
            write_new_files(target, {"a.txt": "A\n", "b.txt": "B\n"})
        self.assertEqual(cm.exception.code, "exists")
        self.assertEqual(sorted(p.name for p in target.iterdir()), ["intruder.txt"])
        self.assertEqual(self.entries(), sorted([*before, "late"]))

    def test_symlink_planted_at_target_before_publish_is_not_followed(self) -> None:
        target, decoy = self.tmp / "t", self.tmp / "decoy"
        decoy.mkdir()
        real_create = _safe_io._create_exclusive

        def create(path: str) -> int:
            if not os.path.lexists(target):
                try:
                    os.symlink(decoy, target, target_is_directory=True)
                except (OSError, NotImplementedError) as exc:
                    self.skipTest(f"symlinks unavailable: {exc}")
            return real_create(path)

        with patch.object(_safe_io, "_create_exclusive", create), self.assertRaises(SafeWriteError):
            write_new_files(target, {"a.txt": "A\n"})
        self.assertEqual(list(decoy.iterdir()), [], "a planted symlink must never redirect the scaffold")

    def test_contents_are_encoded_before_any_write(self) -> None:
        before = self.entries()
        with self.assertRaises(SafeWriteError) as cm:
            write_new_files(self.tmp / "enc", {"a.txt": "ok\n", "b.txt": "bad \ud800\n"})
        self.assertEqual(cm.exception.code, "invalid_content")
        self.assertEqual(self.entries(), before)

    def test_rejects_unsafe_names_and_nul_paths(self) -> None:
        bad_names = (
            "../x",
            "a/b",
            "a\\b",
            "",
            ".",
            "..",
            "x:ads",
            "CON",
            "con.txt",
            "LPT1.md",
            "x.",
            "x ",
            "a\x01",
            "COM\u00b9.txt",
            "lpt\u00b3",
            "CONIN$",
            "conout$.log",
            "CON .txt",
            "nul..txt",
        )
        for name in bad_names:
            with self.assertRaises(SafeWriteError, msg=repr(name)) as cm:
                write_new_files(self.tmp / "n", {name: "x"})
            self.assertEqual(cm.exception.code, "invalid_name", name)
        with self.assertRaises(SafeWriteError) as cm_dup:
            write_new_files(self.tmp / "n", {"A.txt": "x", "a.txt": "y"})
        self.assertEqual(cm_dup.exception.code, "invalid_name")
        self.assertFalse((self.tmp / "n").exists())
        with self.assertRaises(SafeWriteError) as cm2:
            write_new_files(str(self.tmp / "a\x00b"), {"x.txt": "x"})
        self.assertEqual(cm2.exception.code, "nul_path")
        written = write_new_files(self.tmp / "ok", {"x.txt": "ol\u00e1\n", "console.txt": "c\n"})
        self.assertEqual([Path(p).name for p in written], ["x.txt", "console.txt"])
        self.assertEqual((self.tmp / "ok" / "x.txt").read_bytes(), "ol\u00e1\n".encode())


class TestReadmeAndBoundaries(unittest.TestCase):
    def test_readme_positions_l1_as_triage_and_has_contract_first_quickstart(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        quickstart = readme.split("## Quickstart (contract-first)", 1)[1].split("\n---", 1)[0]
        for name in TEMPLATE_NAMES:
            self.assertIn("cupel-guard init", quickstart)
            self.assertIn(f"--template {name}", quickstart)
        self.assertIn("expected_items", quickstart)
        self.assertIn("--sandbox-mode container", quickstart)
        triage = [para for para in readme.split("\n\n") if "triage" in para and "L1" in para]
        self.assertTrue(
            any("20.9%" in para and "MEDIUM" in para for para in triage),
            "the 20.9% holdout v3 number (at MEDIUM) must sit next to L1 triage",
        )
        adapters = readme.split("### Drop-in OpenEvolve & ShinkaEvolve Python Adapters", 1)[1].split(
            "\n---", 1
        )[0]
        self.assertNotIn("expected_items=", adapters)

    def test_templates_module_is_pure(self) -> None:
        path = SRC_ROOT / "templates.py"
        external, internal = _parse_imports(path)
        io_modules = {"os", "io", "pathlib", "shutil", "tempfile", "subprocess", "socket", "glob"}
        self.assertEqual(external & (FORBIDDEN_PURE_IMPORTS | io_modules), set())
        self.assertTrue(_top_internal_deps(internal) <= {"certifier"}, internal)
        self.assertEqual(
            _find_direct_calls(path) & (FORBIDDEN_EXEC_CALLS | {"open", "print", "input"}), set()
        )


class TestReviewCycle3Regressions(_TmpDirCase):
    def test_cleanup_never_deletes_a_substituted_staging_directory(self) -> None:
        marker_dir = self.tmp / "theirs"
        marker_dir.mkdir()
        (marker_dir / "marker.txt").write_bytes(b"keep\n")
        real_chmod = os.chmod

        def swap_then_fail(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
            staging = Path(path)
            if staging.name.startswith(".t.cupel-"):
                staging.rename(self.tmp / "moved-staging")
                marker_dir.rename(staging)
                raise OSError("simulated failure after substitution")
            real_chmod(path, mode, *args, **kwargs)

        with patch.object(_safe_io.os, "chmod", swap_then_fail), self.assertRaises(SafeWriteError) as cm:
            write_new_files(self.tmp / "t", {"a.txt": "A\n"})
        substituted = Path(cm.exception.residual[0])
        self.assertEqual((substituted / "marker.txt").read_bytes(), b"keep\n")
        self.assertFalse((self.tmp / "t").exists())

    def test_posix_and_powershell_quoting_round_trip(self) -> None:
        weird = [
            "/tmp/a\\b/problem.toml",
            "/tmp/it's/x",
            "/tmp/$HOME/x",
            "/tmp/sp ace/x",
            "-x",
            "/tmp/plain/x",
        ]
        with patch.object(cli.sys, "platform", "linux"):
            for arg in weird:
                self.assertEqual(shlex.split(cli._quote_arg(arg)), [arg], arg)
        with patch.object(cli.sys, "platform", "win32"):
            for arg in ("C:\\it's\\x", "C:\\a$b\\x", "C:\\plain\\x"):
                quoted = cli._quote_arg(arg)
                parsed = quoted[1:-1].replace("''", "'") if quoted.startswith("'") else quoted
                self.assertEqual(parsed, arg)
                if "$" in arg or "'" in arg:
                    self.assertTrue(quoted.startswith("'"))

    def test_transient_windows_rename_denial_is_retried_but_bounded(self) -> None:
        real_rename = os.rename
        denials = {"left": 2}

        def flaky_rename(src: Any, dst: Any) -> None:
            if denials["left"] > 0:
                denials["left"] -= 1
                raise PermissionError(13, "Access is denied (antivirus handle)")
            real_rename(src, dst)

        with (
            patch.object(_safe_io, "_RENAME_ATTEMPTS", 5),
            patch.object(_safe_io.time, "sleep", lambda s: None),
            patch.object(_safe_io.os, "rename", flaky_rename),
        ):
            write_new_files(self.tmp / "retry", {"a.txt": "A\n"})
        self.assertEqual((self.tmp / "retry" / "a.txt").read_bytes(), b"A\n")
        before = sorted(p.name for p in self.tmp.iterdir())

        def always_denied(src: Any, dst: Any) -> None:
            raise PermissionError(13, "Access is denied")

        with (
            patch.object(_safe_io, "_RENAME_ATTEMPTS", 3),
            patch.object(_safe_io.time, "sleep", lambda s: None),
            patch.object(_safe_io.os, "rename", always_denied),
            self.assertRaises(SafeWriteError) as cm,
        ):
            write_new_files(self.tmp / "denied", {"a.txt": "A\n"})
        self.assertEqual(cm.exception.code, "io_error")
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), before)

    def test_huge_int_override_is_still_a_structured_policy_conflict(self) -> None:
        spec = self.write("c.toml", circle_spec("26"))
        res = evaluate_candidate(self.write("ok.py", grid_candidate(26)), spec, expected_items=10**5000)
        self.assertFalse(res.ok)
        self.assertTrue(
            (res.rejection_reason or "").startswith("spec_policy_violation:"), res.rejection_reason
        )
        self.assertLess(len(res.rejection_reason or ""), 300)

    def test_invalid_init_format_exits_one_and_writes_nothing(self) -> None:
        target = self.tmp / "fmt"
        self.assertEqual(run_cli("init", str(target), "--template", "cap-set", "--format", "yaml")[0], 1)
        self.assertFalse(target.exists())

    def test_renderer_requires_plain_ints(self) -> None:
        class OddInt(int):
            def __format__(self, spec: str) -> str:
                return "bogus"

        with self.assertRaises(ValueError):
            render_template("circle-packing", items=OddInt(26))

    def test_readme_headline_pins_the_full_holdout_v3_figures(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        head = readme.split("## Security Threat Model", 1)[0]
        for fact in ("20.9%", "14/67", "7.5%", "`HIGH`", "`MEDIUM`", "54 SAFE controls"):
            self.assertIn(fact, head)


if __name__ == "__main__":
    unittest.main()
