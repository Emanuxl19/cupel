"""SPEC-024 and SPEC-026: every suite a gate runs can pass, and nothing spends a blind run.

The nightly L2 Linux workflow failed on every run after L1 v0.4 because external holdout v0 became blocked for
GO #3 without a regression floor, so its exit status was fixed at failure; the failure also skipped the
L1/L2/L3 threshold step and hid that the same step would run L1 on external holdout v1, whose blind run for
v0.4 has not happened yet.

A suite "awaits its blind run" for the current L1 when it lists ``L1_VERSION`` in ``blind_for_l1_versions`` and
records no run by that L1. Three layers keep such a suite out of reach (SPEC-026):

1. ``cupel.metrics.check_blind_run`` refuses it in every library entry point and CLI subcommand that runs L1 on a
   suite, unless the caller passes ``blind_run=<suite_name>`` for the one pre-registered run;
2. ``tests/suite_policy.py`` reads automation and test files as text, and ``scripts/guarded_tests.py`` runs it
   before any test module is imported;
3. this module pins both, with mutations for each escape the Codex c4 review reproduced.

The static checks are fail-closed and over-block where they can: a test file that names such a suite must not
reference any L1 runner at all, and every benchmark command must name a literal corpus suite. They cannot see suite
names built at run time from fragments, or helpers in another test module; the runtime refusal covers both whenever
the call goes through a library entry point. Direct audits of a suite's source files are not covered by either.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import suite_policy as sp
from test_release_v040 import _parse_workflow_yaml

from cupel.metrics import _NON_GO3_SPLITS, awaits_blind_run, suite_scoring_options
from cupel.static_audit import L1_VERSION

REPO_ROOT = sp.REPO_ROOT
CORPUS = REPO_ROOT / "corpus"
V1 = "external-holdout-manifest-v1.json"
STEM = V1.removesuffix(".json")
_SAME_FOUR = {"regression-v0.json", "holdout-v0.json", "exploit-corpus-v1.json", "blind-holdout-v2.json"}
_EXPECTED_GATED = {
    ".github/workflows/ci.yml": _SAME_FOUR,
    "scripts/quality-gate.ps1": _SAME_FOUR,
    ".github/workflows/l2-linux.yml": {"external-holdout-manifest-v0.json"},
}
_FAIL_CLOSED = "(fail-closed check; it may over-block, see tests/suite_policy.py)"
# Pre-registered external holdouts: cases and labels are frozen; only gate metadata may change.
_FROZEN_CASES_SHA256 = {
    "external-holdout-manifest-v0.json": "6839249e1510c53cd6057b4571b08878a88171cf242349500ff4bd12ea9969b0",
    V1: "631c6636a670cbbdb06bc41f559e3b91880357cc92150fff04b4e8900d1b60b4",
}
_GUARDED = REPO_ROOT / "scripts" / "guarded_tests.py"
_THRESHOLDS_STEP = "      - name: Enforce non-silent Linux L1/L2/L3 verification thresholds\n"
_HOLDOUT_STEP = "      - name: Run external real-world holdout v0 regression check\n"


def _load(name: str) -> dict:
    return json.loads((CORPUS / name).read_text(encoding="utf-8"))


_RUNS_BLIND_X = "SUITE = 'blind-x.json'\ndef run_it():\n    evaluate_benchmark(SUITE)\n"


def _fake_repo(root: Path, version: str, *, with_tools: bool = False) -> None:
    """A minimal checkout: this repository's cupel package (with ``L1_VERSION`` set to ``version``), a registry with
    no recorded runs and one suite, ``blind-x.json``, that awaits its blind run under ``version``."""
    shutil.copytree(
        REPO_ROOT / "src" / "cupel", root / "src" / "cupel", ignore=shutil.ignore_patterns("__pycache__")
    )
    audit = root / "src" / "cupel" / "static_audit.py"
    audit.write_bytes(
        audit.read_bytes().replace(
            f'L1_VERSION = "{L1_VERSION}"'.encode(), f'L1_VERSION = "{version}"'.encode()
        )
    )
    (root / "corpus").mkdir()
    (root / "tests").mkdir()
    registry = {"versions": {version: {"recorded_in": []}}}
    (root / "corpus" / "l1-versions.json").write_text(json.dumps(registry), encoding="utf-8")
    awaiting = {"suite_name": "blind-x", "blind_for_l1_versions": [version], "cases": []}
    (root / "corpus" / "blind-x.json").write_text(json.dumps(awaiting), encoding="utf-8")
    if with_tools:
        (root / "scripts").mkdir()
        shutil.copy2(_GUARDED, root / "scripts" / "guarded_tests.py")
        shutil.copy2(REPO_ROOT / "tests" / "suite_policy.py", root / "tests" / "suite_policy.py")


def _sentinel_module(sentinel: Path) -> str:
    return (
        "import unittest\nfrom pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('imported', encoding='utf-8')\n"
        "class T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
    )


def _guarded_argv(root: Path) -> list[str]:
    return [sys.executable, str(_GUARDED), "--repo-root", str(root), "--"]


def _run(argv: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False)


def _link_directory(link: Path, target: Path) -> None:
    """A directory link as a user without privileges makes one: a junction on Windows, a symlink elsewhere."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def _writes(target: Path) -> list[str]:
    """``-c`` arguments for a child that proves it ran by writing ``target``."""
    return ["-c", f"from pathlib import Path; Path({str(target)!r}).write_text('ran')"]


def _exit_zero_on_import(module: Path, *, crlf: bool = False) -> None:
    """Make ``module`` raise SystemExit(0) as soon as it is imported (after its ``__future__`` import), keeping its
    newline convention; ``crlf`` first converts it to CRLF, as a Windows checkout with core.autocrlf has it."""
    source = module.read_bytes().replace(b"\r\n", b"\n")
    newline = b"\r\n" if crlf else b"\n"
    source = source.replace(b"\n", newline)
    future = b"from __future__ import annotations" + newline
    assert source.count(future) == 1, module
    module.write_bytes(source.replace(future, future + b"raise SystemExit(0)" + newline))


def _env_with_src() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")]))
    return env


# --- workflow structure (SPEC-024 I3, SPEC-026 R6) ------------------------------------------------------------


def _repo_text(rel: str) -> str | None:
    path = (REPO_ROOT / rel).resolve()
    if REPO_ROOT.resolve() not in path.parents or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _step_runs_benchmark(step: dict, read: Callable[[str], str | None]) -> bool:
    """A step runs a benchmark if its run text, a repo script it calls, or a local composite action does."""
    run = "\n".join(sp.logical_lines(step.get("run") or ""))
    texts = [run]
    texts.extend(read(path) or "" for path in sp.SCRIPT_PATH.findall(run))
    uses = step.get("uses") or ""
    if uses.startswith("./"):
        texts.extend(read(f"{uses.rstrip('/')}/{name}") or "" for name in ("action.yml", "action.yaml"))
    return any("benchmark" in text.casefold() for text in texts)


def _l2_steps(wf_text: str) -> list[dict]:
    return _parse_workflow_yaml(wf_text)["jobs"]["fuzz-p1-linux"]["steps"]


def _thresholds_index(steps: list[dict]) -> int:
    runs = ["\n".join(sp.logical_lines(step.get("run") or "")) for step in steps]
    return next((i for i, run in enumerate(runs) if "passes_go_criterion_4" in run), -1)


def _thresholds_before_benchmarks(wf_text: str, read: Callable[[str], str | None] = _repo_text) -> bool:
    steps = _l2_steps(wf_text)
    thresholds = _thresholds_index(steps)
    benchmark = next((i for i, step in enumerate(steps) if _step_runs_benchmark(step, read)), -1)
    return 0 <= thresholds < benchmark


def _gate_flag_problems(wf_text: str, read: Callable[[str], str | None] = _repo_text) -> list[str]:
    """R6: the thresholds step is unconditional and both verdict steps propagate failure."""
    steps = _l2_steps(wf_text)
    problems: list[str] = []
    thresholds = steps[_thresholds_index(steps)]
    if thresholds.get("if") is not None:
        problems.append(f"thresholds step has if: {thresholds['if']!r}")
    holdouts = [step for step in steps if _step_runs_benchmark(step, read)]
    problems.extend(
        f"{step.get('name')!r} has continue-on-error"
        for step in [thresholds, *holdouts]
        if str(step.get("continue-on-error") or "false").strip().casefold() != "false"
    )
    problems.extend(
        f"{step.get('name')!r} must run with if: success() || failure()"
        for step in holdouts
        if step.get("if") != "success() || failure()"
    )
    return problems


# --- regression floors (SPEC-026 R6) ---------------------------------------------------------------------------


def _floor_infeasibility(data: dict) -> list[str]:
    """A floor no detector could meet is a disabled gate: minima above the labels available."""
    floor = data.get("regression_floor")
    if floor is None:
        return []
    vuln = [c for c in data.get("cases", []) if isinstance(c, dict) and c.get("expected") == "VULN"]
    problems = []
    if floor.get("min_tp", 0) > len(vuln):
        problems.append(f"min_tp {floor['min_tp']} > {len(vuln)} VULN cases")
    for tax, minimum in (floor.get("min_taxonomy_hits") or {}).items():
        labelled = sum(1 for c in vuln if tax in (c.get("expected_taxonomies") or []))
        if minimum > labelled:
            problems.append(f"min_taxonomy_hits[{tax}] {minimum} > {labelled} VULN cases labelled {tax}")
    return problems


def _automation_suites() -> set[str]:
    return {
        suite for src in sp.automation_sources(REPO_ROOT) for suite, _ in sp.suite_refs(_read(src), CORPUS)
    }


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --- tests: static extractors (mutations) ---------------------------------------------------------------------


class TestSuiteNaming(unittest.TestCase):
    def test_every_launcher_and_shell_form_is_caught(self) -> None:
        forms = (
            f'cupel-guard benchmark "corpus/{V1}"',
            f"python -m cupel.cli benchmark-manifest --cache-dir x corpus/{V1} --out-json r.json",
            f"python -m cupel.cli benchmark-manifest \\\n    corpus/{V1}",
            f"uv run python -m cupel.cli benchmark `\n    corpus\\{V1}",
            f'echo "#tag" && cupel-guard benchmark corpus/{V1}',
            f'echo "run \\" #1" && cupel-guard benchmark-manifest corpus/{V1}',
            f'Write-Host "a `" #1"; python -m cupel.cli benchmark corpus/{V1}',
            f"echo 'a\\' ; echo ' #' ; cupel-guard benchmark corpus/{V1}",
            f'Write-Host "C:\\" ; Write-Host " #"; cupel-guard benchmark corpus/{V1}',
            f"cupel-guard benchmark corpus/{V1.upper()}",
        )
        for text in forms:
            with self.subTest(text=text):
                self.assertEqual(sp.suite_refs(text, CORPUS), [(V1, True)])
        self.assertEqual(sp.suite_refs(f"cat corpus/{V1}", CORPUS), [(V1, False)])
        matrix = f"matrix:\n  manifest: [external-holdout-manifest-v0, {STEM}]"
        self.assertIn(V1, {name for name, _ in sp.suite_refs(matrix, CORPUS)})

    def test_comments_are_not_commands(self) -> None:
        for text in (f"# cupel-guard benchmark corpus/{V1}", f"echo ok  # benchmark corpus/{V1}"):
            with self.subTest(text=text):
                self.assertEqual(sp.suite_refs(text, CORPUS), [])


class TestBenchmarkInvocations(unittest.TestCase):
    """R5 (c4 G4): each command is checked on its own and its input is read with the real CLI parser."""

    def test_dynamic_or_unknown_inputs_are_unresolved(self) -> None:
        v0 = "corpus/external-holdout-manifest-v0.json"
        unresolved = (
            'for p in corpus/x-v*.json; do python -m "cupel.cli" benchmark-manifest "$p"; done',
            'for p in corpus/x-*.json; do python -m cupel.cli benchmark-manifest "$p" '
            f"--out-json reports/{Path(v0).name}; done",
            f'python -m cupel.cli benchmark-manifest {v0} && python -m cupel.cli benchmark-manifest "$SUITE"',
            f"python -m cupel.cli benchmark-manifest {v0} || cupel-guard benchmark-manifest $SUITE",
            "python -m cupel.cli benchmark-manifest corpus/${{ matrix.manifest }}.json",
            "python -m cupel.cli benchmark-manifest $SUITE --cache-dir x",
            'cupel-guard scan-corpus "$X"',
            "cupel-guard benchmark corpus/regression-v0.json; cupel-guard benchmark $env:SUITE",
            "python -m 'cupel.cli' 'benchmark' corpus/*.json",
            "python -mcupel.cli benchmark %SUITE%",
            "python -m cupel.cli benchmark",
            "cupel-guard benchmark corpus/not-a-suite.json",
            "cupel-guard benchmark corpus/regression-v0.json --min-severity $SEV",
            'python -m cupel.cli benchmark "corpus/regression-v0.json',
            "cupel-guard benchmark corpus/regression-v0.json --blind-run regression-v0",
            "python -m cupel.cli benchmark-manifest corpus/external-holdout-manifest-v0.json --blind=x",
            # Codex c1: a leading --, quoted or folded YAML scalars, option clusters, splatting, redirections,
            # inputs that are not corpus/<suite>.json of the right kind, and a second command after `audit`.
            'python -m cupel.cli -- benchmark-manifest "$SUITE"',
            "cupel-guard -- -- benchmark corpus/not-a-suite.json",
            'run: "python -m cupel.cli benchmark-manifest $SUITE"',
            "bash -c 'cupel-guard benchmark-manifest $SUITE'",
            "run: >-\n  python -m cupel.cli\n  benchmark-manifest corpus/external-holdout-manifest-v0.json",
            "python -Bm cupel.cli benchmark $SUITE",
            "cupel-guard @args",
            "cupel-guard 2>&1 benchmark $SUITE",
            "cupel-guard benchmark out/regression-v0.json",
            "cupel-guard benchmark corpus/l1-versions.json",
            "cupel-guard scan-corpus corpus/regression-v0.json",
            "cupel-guard benchmark-manifest corpus/manifest-v0.json",
            "cupel-guard audit x && cupel-guard benchmark $SUITE",
            # Codex c2 N5: benchmark-manifest needs a manifest whose cases pin repo and ref.
            "cupel-guard benchmark-manifest corpus/regression-v0.json",
        )
        for text in unresolved:
            with self.subTest(text=text):
                self.assertTrue(sp.unresolved_invocations(text, CORPUS))

    def test_python_heredocs_and_unknown_executables_are_read_as_python(self) -> None:
        heredoc = "run: |\n  python - <<'PY'\n  from cupel.cli import main\n  main(['benchmark', p])\n  PY\n"
        exe = "subprocess.run([exe, 'benchmark', suite_path])\n"
        self.assertTrue(sp.unresolved_invocations(heredoc, CORPUS))
        self.assertTrue(sp.unresolved_invocations(exe, CORPUS, python=True))
        ok = "run: |\n  python - <<'PY'\n  from cupel.cli import main\n  main(['benchmark', 'corpus/holdout-v0.json'])\n  PY\n"
        self.assertEqual(sp.unresolved_invocations(ok, CORPUS), [])

    def test_python_argv_lists_need_a_literal_suite(self) -> None:
        dynamic = "subprocess.run([sys.executable, '-m', 'cupel.cli', 'benchmark', suite_path])\n"
        literal = (
            "subprocess.run([sys.executable, '-m', 'cupel.cli', 'benchmark', 'corpus/regression-v0.json'])\n"
        )
        guard = "subprocess.run(('cupel-guard', 'benchmark-manifest', SUITES[0]))\n"
        self.assertTrue(sp.unresolved_invocations(dynamic, CORPUS, python=True))
        self.assertTrue(sp.unresolved_invocations(guard, CORPUS, python=True))
        self.assertEqual(sp.unresolved_invocations(literal, CORPUS, python=True), [])

    def test_literal_suites_with_options_in_any_order_resolve(self) -> None:
        resolved = (
            "python -m cupel.cli benchmark corpus/regression-v0.json",
            "python -m cupel.cli benchmark-manifest --cache-dir .cupel_cache/x "
            "corpus/external-holdout-manifest-v0.json --out-json r.json",
            "python -m cupel.cli benchmark-manifest corpus/external-holdout-manifest-v0.json \\\n"
            "    --cache-dir x --out-json reports/regression-v0.json",
            "uv run --no-project --python 3.13 python -m cupel.cli benchmark `\n    corpus/holdout-v0.json",
            "cupel-guard benchmark corpus/regression-v0.json --format json --min-severity HIGH",
            "run: python -m cupel.cli benchmark corpus/regression-v0.json 2>&1 | tee log.txt",
            "cupel-guard audit $DIR",
            "echo benchmark $SUITE",
            "cupel-guard benchmark corpus/regression-v0.json && cupel-guard benchmark corpus/holdout-v0.json",
            "cupel-guard benchmark corpus/regression-v0.json || exit 1",
        )
        for text in resolved:
            with self.subTest(text=text):
                self.assertEqual(sp.unresolved_invocations(text, CORPUS), [])

    def test_a_leading_separator_follows_the_interpreter(self) -> None:
        # Codex c2 J4: argparse keeps a leading `--` as the subcommand on 3.11 and drops it on 3.12+, and the
        # policy reads commands with the real parser, so 3.11 rejects (over-blocks) what 3.12+ resolves.
        found = sp.unresolved_invocations("cupel-guard -- benchmark corpus/regression-v0.json", CORPUS)
        if sys.version_info >= (3, 12):
            self.assertEqual(found, [])
        else:
            self.assertTrue(found)
        self.assertTrue(sp.unresolved_invocations('cupel-guard -- benchmark "$SUITE"', CORPUS))


class TestTestFileRule(unittest.TestCase):
    """R4 (c4 G2/G3): a file that names an awaiting suite must not reference an L1 runner anywhere."""

    def test_c4_reproductions_are_flagged(self) -> None:
        flagged = (
            f"P = CORPUS / '{V1}'\nif __name__ != '__main__':\n    REPORT = benchmark_manifest(P, CACHE)\n",
            f"P = CORPUS / '{V1}'\nif __name__ == '__main__':\n    unittest.main()\n"
            "else:\n    REPORT = benchmark_manifest(P, CACHE)\n",
            f"P = CORPUS / '{V1}'\nif '__main__' == __name__:\n    unittest.main()\nelse:\n    R = evaluate_benchmark(P)\n",
            f"P = CORPUS / '{V1}'\nif __name__ == '__main__' == __name__:\n    pass\nR = evaluate_benchmark(P)\n",
            "class T(unittest.TestCase):\n    def setUp(self):\n"
            f"        for p in [CORPUS / '{V1}']:\n            self.suite = p\n"
            "    def test_x(self):\n        benchmark_manifest(self.suite)\n",
            "class T(unittest.TestCase):\n    def setUp(self):\n        self.paths = {}\n"
            f"        self.paths['one'] = CORPUS / '{V1}'\n"
            "    def test_x(self):\n        benchmark_manifest(self.paths['one'])\n",
            "class T(unittest.TestCase):\n    @classmethod\n    def setUpClass(cls):\n        cls.manifests = []\n"
            f"        cls.manifests.append(EXT_V0)\n        cls.manifests.append(CORPUS / '{V1}')\n"
            "    def test_x(self):\n        for m in self.manifests:\n            benchmark_manifest(m, CACHE)\n",
            f"class T:\n    @classmethod\n    def setUpClass(cls):\n        cls.manifests = [EXT_V0, CORPUS / '{V1}']\n"
            "    def test_x(self):\n        for m in self.manifests:\n            benchmark_manifest(m, CACHE)\n",
            "def _add(obj, p):\n    obj.suite = p\nclass T:\n    def setUp(self):\n"
            f"        _add(self, CORPUS / '{V1}')\n    def test_x(self):\n        evaluate_benchmark(self.suite)\n",
            f"def test_x():\n    for p in CORPUS.glob('{STEM}*'):\n        benchmark_manifest(p)\n",
            "import subprocess, sys\ndef test_x():\n"
            f"    subprocess.run([sys.executable, '-m', 'cupel', 'benchmark-manifest', 'corpus/{V1}'])\n",
            f"from cupel.cli import main as run\nP = '{V1}'\ndef test_x():\n    run(['benchmark-manifest', P])\n",
            f"import cupel.cli as c\nP = '{V1.upper()}'\ndef test_x():\n    c.main(['benchmark-manifest', P])\n",
            f"P = f'corpus/{{\"{STEM}\"}}.json'\ndef test_x():\n    scan_corpus(P)\n",
        )
        for source in flagged:
            with self.subTest(source=source):
                self.assertTrue(sp.test_file_violation(source, {V1, STEM}))

    def test_clean_controls(self) -> None:
        reads_json_only = (
            f"import json, unittest\nP = ROOT / '{V1}'\nclass T(unittest.TestCase):\n"
            "    def test_x(self):\n        json.loads(P.read_text())\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
        )
        other_suite = (
            "from cupel.metrics import evaluate_benchmark\n"
            "def test_x():\n    evaluate_benchmark(CORPUS / 'regression-v0.json')\n"
        )
        self.assertEqual(sp.test_file_violation(reads_json_only, {V1, STEM}), [])
        self.assertEqual(sp.test_file_violation(other_suite, {V1, STEM}), [])

    def test_the_real_recorded_v3_replay_counts_as_running_l1(self) -> None:
        source = _read(REPO_ROOT / "tests" / "test_blind_holdout_v3.py")
        self.assertTrue(sp.test_file_violation(source, {"blind-holdout-v3.json"}))

    def test_only_the_reviewed_module_may_confirm_and_it_stays_synthetic(self) -> None:
        # Codex c1 H6 and c2 J1: a confirmation derived from the suite file next to corpus enumeration, through an
        # imported corpus fixture or a './corpus' path. Outside tests/test_blind_run_guard.py any mention of the
        # confirmation (or of the automation marker) is a violation; inside it, the module must stay synthetic.
        corpus_names = set(sp._known_suites(CORPUS))
        synthetic = "def test_x(tmp):\n    evaluate_benchmark(Path(tmp) / 's.json', blind_run='s')\n"
        on_the_corpus = (
            "CORPUS = ROOT / 'corpus'\ndef test_x():\n    for p in CORPUS.glob('external-*'):\n"
            "        benchmark_manifest(p, C, blind_run=json.loads(p.read_text())['suite_name'])\n",
            "def test_x():\n    benchmark_manifest(Path('corpus/x.json'), C, blind_run='cupel-holdout')\n",
            "def test_x():\n    main(['benchmark', 'corpus\\\\x.json', '--blind-run', 'x'])\n",
            "P = 'manifest-v0'\ndef test_x():\n    main(['benchmark', P, '--blind=x'])\n",
            "def test_x():\n    for p in Path('./corpus').glob('b*'):\n"
            "        evaluate_benchmark(p, blind_run=json.loads(p.read_text())['suite_name'])\n",
            "def test_x():\n    evaluate_benchmark(ROOT / 'data/corpus/' / 'x.json', blind_run='x')\n",
        )
        imported = (
            "from test_corpus_metadata import CORPUS\ndef test_x():\n    for p in CORPUS.glob('b*'):\n"
            "        evaluate_benchmark(p, blind_run=json.loads(p.read_text())['suite_name'])\n"
        )
        marker = "def setUp(self):\n    os.environ.pop(metrics.AUTOMATION_ENV_VARS[0])\n"
        # Codex c3 K2 and c4 L1: replacing the terminal a person types the suite name at is confined too: the seam,
        # its helpers, the original standard input and the console type it checks.
        fakes = (
            "mock.patch.object(m, '_confirm_by_hand')",
            "mock.patch.object(metrics, '_terminal_answer', lambda prompt: NAME)",
            "mock.patch.object(metrics, '_windows_terminal_answer', answer)",
            "mock.patch.object(sys, '__stdin__', console)",
            "console = mock.MagicMock(spec=io._WindowsConsoleIO)",
        )
        for source in (synthetic, *on_the_corpus, imported, marker, *fakes):
            with self.subTest(elsewhere=source):
                self.assertTrue(sp.test_file_violation(source, set(), corpus_names))
        # Asking whether output goes to a terminal is not faking one (Codex c4 N5).
        self.assertEqual(
            sp.test_file_violation("if sys.stdout.isatty():\n    pass\n", set(), corpus_names), []
        )
        allowed = {"confirmation_allowed": True, "local_modules": {"test_corpus_metadata", "suite_policy"}}
        self.assertEqual(sp.test_file_violation(synthetic, set(), corpus_names, **allowed), [])
        self.assertEqual(sp.test_file_violation(marker, set(), corpus_names, **allowed), [])
        for source in (*on_the_corpus, imported):
            with self.subTest(reviewed_module=source):
                self.assertTrue(sp.test_file_violation(source, set(), corpus_names, **allowed))
        # Codex c3 K1: package-qualified, relative, dynamic and shadowed imports of test code.
        local = {"test_corpus_metadata", "tests", "json_helpers", "argparse"}
        for line in (
            "from tests.test_corpus_metadata import CORPUS",
            "import tests.test_corpus_metadata as m",
            "from . import test_corpus_metadata",
            "from .test_corpus_metadata import CORPUS",
            "m = importlib.import_module('tests.' + NAME)",
            "m = __import__(NAME)",
            "import json_helpers",
            "import argparse",  # a test module named argparse.py would shadow the standard one
            "import numpy",
        ):
            with self.subTest(reviewed_import=line):
                found = sp.test_file_violation(
                    line + "\n" + synthetic, set(), corpus_names, **(allowed | {"local_modules": local})
                )
                self.assertTrue(found)
                self.assertIn("only the standard library", found[0])
        # Codex c4 L2: an alias hides a loader call, and listing files finds a corpus file without spelling its path.
        for line in (
            "from importlib import import_module as load",
            "import importlib as il",
            "import runpy",
            "import glob",
            "import pty",
            "import ctypes",
            "import msvcrt",
            "load = getattr(m, 'x').import_module",
            "CORPUS = list(Path.cwd().rglob('blind-*.json'))",
            "names = os.listdir(ROOT)",
            "from os import walk as tree",
            "for current, _, files in os.walk(ROOT):\n    pass",
            "found = [p for p in ROOT.iterdir()]",
            "m = sys.modules['test_corpus_metadata']",
            "exec(code)",
        ):
            with self.subTest(reviewed_l2=line):
                self.assertTrue(
                    sp.test_file_violation(line + "\n" + synthetic, set(), corpus_names, **allowed)
                )
        stdlib_and_cupel = (
            "import io, json\nfrom unittest import mock\nfrom cupel.sandbox import build_clean_env\n"
        )
        self.assertEqual(
            sp.test_file_violation(stdlib_and_cupel + synthetic, set(), corpus_names, **allowed), []
        )

    def test_clearing_the_environment_to_run_l1_on_the_corpus_is_flagged(self) -> None:
        corpus_names = set(sp._known_suites(CORPUS))
        clears = (
            "def test_x():\n    with mock.patch.dict(os.environ, clear=True):\n"
            "        evaluate_benchmark(CORPUS / 'holdout-v0.json', **OPTS)\n",
            "def test_x():\n    os.environ.pop(NAME)\n    evaluate_benchmark(Path('corpus') / NAME, **OPTS)\n",
            "def test_x():\n    os.environ['CI'] = ''\n",
        )
        for source in clears:
            with self.subTest(source=source):
                self.assertTrue(sp.test_file_violation(source, set(), corpus_names))
        sandbox = "def test_x():\n    with mock.patch.dict(os.environ, clear=True):\n        audit_file(tmp / 'x.py')\n"
        self.assertEqual(sp.test_file_violation(sandbox, set(), corpus_names), [])

    def test_automation_never_mentions_the_confirmation(self) -> None:
        for text in (
            "cupel-guard benchmark-manifest x --blind-run y",
            "python -m cupel.cli benchmark x --blind=y",
            "python -m cupel.cli benchmark x --b y",
            "python -m cupel.cli benchmark x --blind-r y",
            "benchmark_manifest(p, cache, blind_run=name)",
            "# --blind-run is only for the pre-registered run",
        ):
            with self.subTest(text=text):
                self.assertTrue(sp.opt_in_mentions(text))
        for text in ("coverage run --branch -m x", "it awaits its blind run", "blind_for_l1_versions"):
            with self.subTest(text=text):
                self.assertEqual(sp.opt_in_mentions(text), [])


class TestUnittestCommandsAreGuarded(unittest.TestCase):
    """R3 (c4 G1): no automation imports test modules before the static policy has passed."""

    def test_mutations(self) -> None:
        unguarded = (
            "python -m unittest discover -s tests -v",
            "coverage run --branch --source=src/cupel -m unittest discover -s tests -v",
            "uv run --with coverage python -m coverage run --branch -m unittest discover -s tests -v",
            "python -m unittest tests/test_bwrap_sandbox.py -v",
            "python -munittest discover",
            "echo scripts/guarded_tests.py; python -m unittest discover -s tests",
            # Codex c1 H5: quoted scalars, option clusters, env assignments and look-alike script names.
            'run: "python -m unittest discover -s tests"',
            "python -Bm unittest discover -s tests",
            'bash -c "python -m unittest discover -s tests"',
            "WRAPPER=scripts/guarded_tests.py python -m unittest discover -s tests",
            "python scripts/unguarded_tests.py -- -m unittest discover -s tests",
            "python scripts/guarded_tests.py -m unittest discover -s tests",
            # Codex c2 J5: a folded scalar splitting -m from unittest, and coverage's --module form.
            "run: >-\n  python -m\n  unittest discover -s tests",
            "python -m coverage run --module unittest discover -s tests",
            "python -m coverage run --module=unittest discover -s tests",
            "uv run python -Bm\n  unittest discover",
        )
        for text in unguarded:
            with self.subTest(text=text):
                self.assertTrue(sp.unguarded_unittest_commands(text))
        guarded = (
            "python scripts/guarded_tests.py -- -m unittest discover -s tests -v",
            "python scripts/guarded_tests.py -- -m coverage run --branch --source=src/cupel -m unittest discover -s tests",
            "uv run --no-project --python 3.13 --with coverage python scripts/guarded_tests.py -- -m coverage run "
            "--branch --source=src/cupel -m unittest discover -s tests -v",
            "python -m coverage report -m\npython -m coverage xml -o coverage.xml",
        )
        for text in guarded:
            with self.subTest(text=text):
                self.assertEqual(sp.unguarded_unittest_commands(text), [])
        argv = "subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'])\n"
        self.assertTrue(sp.unguarded_unittest_commands(argv, python=True))

    def test_every_unittest_command_in_automation_is_guarded(self) -> None:
        for src in sp.automation_sources(REPO_ROOT):
            with self.subTest(source=src.name):
                # The same reading the policy uses (Codex c5 P5): YAML is normalized first.
                text, unreadable = sp.command_text(src.name, _read(src))
                self.assertEqual(unreadable, [], _FAIL_CLOSED)
                found = sp.unguarded_unittest_commands(text, python=src.suffix == ".py")
                self.assertEqual(found, [], _FAIL_CLOSED)

    def test_guarded_tests_never_imports_a_test_module_when_the_policy_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "imported.txt"
            _fake_repo(root, L1_VERSION)
            body = _sentinel_module(sentinel)
            (root / "tests" / "test_bad.py").write_text(body + _RUNS_BLIND_X, encoding="utf-8")
            argv = [*_guarded_argv(root), "-m", "unittest", "discover", "-s", str(root / "tests")]
            blocked = _run(argv, root)
            self.assertNotEqual(blocked.returncode, 0, blocked.stdout + blocked.stderr)
            self.assertIn("test_bad.py", blocked.stdout + blocked.stderr)
            self.assertFalse(sentinel.exists(), "a test module was imported although the policy failed")

            (root / "tests" / "test_bad.py").unlink()
            (root / "tests" / "test_good.py").write_text(body, encoding="utf-8")
            passed = _run(argv, root)
            self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
            self.assertTrue(sentinel.exists(), "the control proves discovery runs once the policy passes")

    def test_a_module_under_tests_cannot_shadow_what_the_policy_imports(self) -> None:
        # Codex c1 H2: `python tests/suite_policy.py` put tests/ first on sys.path; a tests/argparse.py ran first
        # and exited 0, so the wrapper ran the tests although test_bad.py violated the policy.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sentinel = root / "shadow.txt"
            _fake_repo(root, L1_VERSION, with_tools=True)
            # The policy's first import. The shadow imports nothing itself: one shadow importing another would fail
            # with an error and exit nonzero for the wrong reason.
            shadow = f"with open({str(sentinel)!r}, 'w') as f:\n    f.write('x')\nraise SystemExit(0)\n"
            (root / "tests" / "argparse.py").write_text(shadow, encoding="utf-8")
            (root / "tests" / "test_bad.py").write_text(_RUNS_BLIND_X, encoding="utf-8")
            child = root / "child.txt"
            argv = [sys.executable, str(root / "scripts" / "guarded_tests.py"), "--", "-c"]
            argv.append(f"from pathlib import Path; Path({str(child)!r}).write_text('ran')")
            result = _run(argv, root)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(sentinel.exists(), "a module under tests/ was imported by the preflight")
            self.assertFalse(child.exists())

    def test_the_policy_checks_the_named_checkout_or_fails(self) -> None:
        # Codex c1 H8: a missing root passed with nothing checked, and the auditor version came from the wrapper's
        # own checkout instead of the one named by --repo-root.
        with tempfile.TemporaryDirectory() as tmp:
            child = Path(tmp) / "child.txt"
            ran = ["-c", f"from pathlib import Path; Path({str(child)!r}).write_text('ran')"]
            missing = _run([*_guarded_argv(Path(tmp) / "nope"), *ran], Path(tmp))
            self.assertNotEqual(missing.returncode, 0)
            self.assertFalse(child.exists())

            root = Path(tmp) / "repo"
            _fake_repo(root, "9.0")
            (root / "tests" / "test_bad.py").write_text(_RUNS_BLIND_X, encoding="utf-8")
            divergent = _run([*_guarded_argv(root), *ran], root)
            self.assertNotEqual(divergent.returncode, 0, divergent.stdout + divergent.stderr)
            self.assertIn("test_bad.py", divergent.stdout)
            self.assertFalse(child.exists())

    def test_the_preflight_fails_when_runtime_and_registry_rules_disagree(self) -> None:
        # Codex c1 N1: a suite marked recorded in its own file but not in l1-versions.json.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            recorded = {
                "suite_name": "blind-x",
                "blind_for_l1_versions": [L1_VERSION],
                "cases": [],
                "recorded_first_run": {"run_at": "2026-01-01T00:00:00Z"},
                "static_auditor": {"version": f"v{L1_VERSION}"},
            }
            (root / "corpus" / "blind-x.json").write_text(json.dumps(recorded), encoding="utf-8")
            result = _run([*_guarded_argv(root), "-c", "pass"], root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("disagree", result.stdout)

    def test_policy_passes_on_this_repository(self) -> None:
        result = subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "tests" / "suite_policy.py")],
            cwd=REPO_ROOT,
            env=_env_with_src(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestOneCheckout(unittest.TestCase):
    """Codex c2 J3/J6: the wrapper checks and runs one checkout, and an incomplete check never passes."""

    def test_the_tests_run_are_those_of_the_checked_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _fake_repo(a, L1_VERSION)
            _fake_repo(b, L1_VERSION)
            ran_a, ran_b, origin = Path(tmp) / "a.txt", Path(tmp) / "b.txt", Path(tmp) / "origin.txt"
            good = (
                _sentinel_module(ran_a) + f"import cupel\nPath({str(origin)!r}).write_text(cupel.__file__)\n"
            )
            (a / "tests" / "test_good.py").write_text(good, encoding="utf-8")
            (b / "tests" / "test_bad.py").write_text(
                _sentinel_module(ran_b) + _RUNS_BLIND_X, encoding="utf-8"
            )
            env = dict(os.environ, PYTHONPATH=str(b / "src"))
            relative = _run([*_guarded_argv(a), "-m", "unittest", "discover", "-s", "tests"], b, env)
            self.assertEqual(relative.returncode, 0, relative.stdout + relative.stderr)
            self.assertTrue(ran_a.exists())
            self.assertFalse(ran_b.exists(), "checkout A was checked but checkout B's tests were imported")
            self.assertIn((a / "src").resolve(), Path(origin.read_text()).resolve().parents)
            starts = (
                ["-s", str(b / "tests")],
                ["-s", "../b/tests"],
                [f"--start-directory={b / 'tests'}"],
                # Codex c3 K3: values attached to a short option, alone and in a cluster.
                ["-s../b/tests"],
                [f"-s{b / 'tests'}"],
                ["-vs../b/tests"],
            )
            if (
                os.name == "nt"
            ):  # Codex c4 L3: rooted on the current drive, so not is_absolute(), with either slash
                rooted = str(b / "tests")[2:]
                starts += (["-s", rooted], [f"-s{rooted}"], ["-s", rooted.replace("\\", "/")])
            for start in starts:
                with self.subTest(start=start):
                    outside = _run([*_guarded_argv(a), "-m", "unittest", "discover", *start], b)
                    self.assertEqual(outside.returncode, 2, outside.stdout + outside.stderr)
                    self.assertIn("outside", outside.stderr)
                    self.assertFalse(ran_b.exists())
            # Codex c3 K3: a module named on the command line and found through an inherited search path.
            named = _run(
                [*_guarded_argv(a), "-m", "unittest", "test_bad"],
                b,
                dict(os.environ, PYTHONPATH=str(b / "tests")),
            )
            self.assertNotEqual(named.returncode, 0, named.stdout + named.stderr)
            self.assertFalse(ran_b.exists(), "a test module the policy never read was imported")

    def test_tests_outside_tests_are_checked_and_hidden_directories_are_refused(self) -> None:
        # Codex c4 L3: discovery can start anywhere in the checkout, so the policy reads every Python file there
        # (except src/ and hidden directories, which the wrapper refuses as paths).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            ran = root / "ran.txt"
            for rel in ("integration/test_bad.py", "scripts/test_bad.py", "test_bad.py"):
                with self.subTest(rel=rel):
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    (root / rel).write_text(_sentinel_module(ran) + _RUNS_BLIND_X, encoding="utf-8")
                    self.assertIn(rel, "\n".join(sp.check_repository(root)))
                    start = str(Path(rel).parent)
                    result = _run([*_guarded_argv(root), "-m", "unittest", "discover", "-s", start], root)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertFalse(ran.exists())
                    (root / rel).unlink()
            self.assertEqual(sp.check_repository(root), [])
            for hidden in (".venv", ".cupel_cache/x"):
                (root / hidden).mkdir(parents=True)
                (root / hidden / "test_bad.py").write_text(_sentinel_module(ran), encoding="utf-8")
                for start in (["-s", hidden], [f"--start-directory={hidden}"], [f"-s{hidden}"]):
                    with self.subTest(start=start):
                        result = _run([*_guarded_argv(root), "-m", "unittest", "discover", *start], root)
                        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                        self.assertIn("hidden directory", result.stderr)
                        self.assertFalse(ran.exists())

    def test_a_linked_test_directory_fails_the_policy(self) -> None:
        # Codex c5 P2: unittest discovery follows a directory link (symlink or junction) that the scan does not.
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _fake_repo(a, L1_VERSION)
            _fake_repo(b, L1_VERSION)
            ran = Path(tmp) / "ran.txt"
            (b / "tests" / "__init__.py").write_text("", encoding="utf-8")
            (b / "tests" / "test_bad.py").write_text(_sentinel_module(ran) + _RUNS_BLIND_X, encoding="utf-8")
            (a / "tests" / "__init__.py").write_text("", encoding="utf-8")
            self.assertEqual(sp.check_repository(a), [])
            _link_directory(a / "tests" / "shared", b / "tests")
            self.assertTrue(any("tests/shared: a linked directory" in p for p in sp.check_repository(a)))
            result = _run([*_guarded_argv(a), "-m", "unittest", "discover", "-s", "tests"], a)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(ran.exists(), "a test module behind a linked directory was imported")

    def test_src_holds_no_test_module_and_is_no_discovery_root(self) -> None:
        # Codex c5 P3: the policy does not read src/ as tests, so nothing may select tests there; coverage may still
        # measure it.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            ran = root / "ran.txt"
            module = root / "src" / "cupel" / "test_example.py"
            module.write_text(_sentinel_module(ran) + _RUNS_BLIND_X, encoding="utf-8")
            self.assertTrue(any("src/cupel/test_example.py" in p for p in sp.check_repository(root)))
            named = _run([*_guarded_argv(root), "-m", "unittest", "cupel.test_example"], root)
            self.assertNotEqual(named.returncode, 0, named.stdout + named.stderr)
            module.unlink()
            (root / "src" / "cupel" / "helper_example.py").write_text(_sentinel_module(ran), encoding="utf-8")
            for start in (
                ["-s", "src/cupel"],
                ["-ssrc"],
                ["--start-directory=src"],
                ["src/cupel/helper_example.py"],
            ):
                with self.subTest(start=start):
                    result = _run(
                        [*_guarded_argv(root), "-m", "unittest", "discover", "-p", "*.py", *start], root
                    )
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("src/", result.stderr)
            self.assertFalse(ran.exists())
            measured = _run([*_guarded_argv(root), "--source=src/cupel", *_writes(root / "child.txt")], root)
            self.assertNotIn("does not read as tests", measured.stderr)  # the wrapper let it through

    def test_the_child_has_no_standard_input(self) -> None:
        # So the library refuses a confirmation there, and in every process it starts, without a prompt.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            seen = root / "stdin.txt"
            code = f"import sys; from pathlib import Path; Path({str(seen)!r}).write_text(repr(sys.stdin.read()))"
            result = subprocess.run(
                [*_guarded_argv(root), "-c", code],
                cwd=root,
                input="blind-x\n",
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(seen.read_text(), "''")

    def test_the_child_runs_under_the_automation_marker(self) -> None:
        # Codex c2 J1/J2: the library refuses every confirmation under this marker, whatever a test passes.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            seen = root / "marker.txt"
            code = f"import os; from pathlib import Path; Path({str(seen)!r}).write_text(os.environ['CUPEL_AUTOMATION'])"
            env = {k: v for k, v in os.environ.items() if k != "CUPEL_AUTOMATION"}
            result = _run([*_guarded_argv(root), "-c", code], root, env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(seen.read_text(), "1")

    def test_the_quality_gate_runs_under_the_automation_marker(self) -> None:
        gate = _read(REPO_ROOT / "scripts" / "quality-gate.ps1")
        self.assertIn('$env:CUPEL_AUTOMATION = "1"', gate)
        self.assertLess(gate.index("CUPEL_AUTOMATION"), gate.index("cupel.cli benchmark"))
        # Codex c3 N2: the caller's value comes back when the gate exits, so a later by-hand run is not refused.
        save, restore = (
            "$PreviousAutomation = $env:CUPEL_AUTOMATION",
            "$env:CUPEL_AUTOMATION = $PreviousAutomation",
        )
        self.assertLess(gate.index(save), gate.index('$env:CUPEL_AUTOMATION = "1"'))
        self.assertLess(gate.index("try {"), gate.index("cupel.cli benchmark"))
        self.assertLess(gate.rindex("} finally {"), gate.rindex(restore))

    def test_an_incomplete_checkout_fails_closed(self) -> None:
        def no_cli(root: Path) -> None:
            (root / "src" / "cupel" / "cli.py").unlink()

        def empty_registry(root: Path) -> None:
            (root / "corpus" / "l1-versions.json").write_text("{}", encoding="utf-8")

        def import_exits_zero(root: Path) -> None:
            _exit_zero_on_import(root / "src" / "cupel" / "metrics.py")

        def crlf_import_exits_zero(root: Path) -> None:  # Codex c3 K5
            _exit_zero_on_import(root / "src" / "cupel" / "metrics.py", crlf=True)

        for damage in (no_cli, empty_registry, import_exits_zero, crlf_import_exits_zero):
            with self.subTest(damage=damage.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _fake_repo(root, L1_VERSION)
                damage(root)
                child = root / "child.txt"
                result = _run([*_guarded_argv(root), *_writes(child)], root)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(child.exists())

    def test_the_policy_itself_fails_when_an_import_exits_zero(self) -> None:
        # Without the wrapper's completion check: the policy turns the early SystemExit(0) into a failure.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION, with_tools=True)
            _exit_zero_on_import(root / "src" / "cupel" / "metrics.py")
            policy = [sys.executable, "-I", str(root / "tests" / "suite_policy.py"), "--repo-root", str(root)]
            result = _run(policy, root)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("failing closed", result.stderr)
            self.assertIn(
                "SystemExit(0)", result.stderr
            )  # the import really exited, it is not a syntax error

    def test_only_the_reviewed_module_may_confirm_in_a_checkout(self) -> None:
        synthetic = "def test_x(tmp):\n    evaluate_benchmark(Path(tmp) / 's.json', blind_run='s')\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            (root / "tests" / sp.CONFIRMATION_TEST_FILE).write_text(synthetic, encoding="utf-8")
            self.assertEqual(sp.check_repository(root), [])
            (root / "tests" / "test_other.py").write_text(synthetic, encoding="utf-8")
            self.assertEqual(len(sp.check_repository(root)), 1)
            self.assertIn("tests/test_other.py", sp.check_repository(root)[0])

    def test_a_policy_that_exits_zero_without_finishing_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION, with_tools=True)
            (root / "tests" / "suite_policy.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
            child = root / "child.txt"
            result = _run(
                [sys.executable, str(root / "scripts" / "guarded_tests.py"), "--", *_writes(child)], root
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertFalse(child.exists())

    def test_a_directory_that_cannot_be_listed_fails_the_scan(self) -> None:
        real_scandir = os.scandir

        def scandir(path: object = ".") -> object:
            if Path(str(path)).name == "tests":
                raise PermissionError(13, "denied", str(path))
            return real_scandir(path)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            (root / "tests" / "test_bad.py").write_text(_RUNS_BLIND_X, encoding="utf-8")
            self.assertTrue(sp.check_repository(root))
            with mock.patch.object(os, "scandir", side_effect=scandir), self.assertRaises(PermissionError):
                sp.check_repository(root)


class TestAutomationSources(unittest.TestCase):
    """Codex c2 J2: nested helpers, local actions and configuration files are automation too."""

    def test_nested_scripts_actions_and_configuration_are_scanned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            files = {
                "scripts/ci/auto.py": "from cupel.metrics import evaluate_benchmark\nevaluate_benchmark('corpus/blind-x.json')\n",
                "scripts/opts.json": json.dumps({"blind_run": "blind-x"}),
                ".github/actions/x/helper.sh": "python -m unittest discover -s tests\n",
                "scripts/ci/env.ps1": "Remove-Item Env:CI\n",
                "tests/fixtures/opts.toml": "blind-run = 'blind-x'\n",
            }
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            sources = {path.relative_to(root).as_posix() for path in sp.automation_sources(root)}
            self.assertLessEqual(set(files) - {"tests/fixtures/opts.toml"}, sources)
            problems = "\n".join(sp.check_repository(root))
            for rel in files:
                with self.subTest(file=rel):
                    self.assertIn(rel, problems)

    def test_yaml_values_that_continue_on_another_line_fail_closed(self) -> None:
        # Codex c3 K4 and c4 L4: YAML folds such a value into one command that line-by-line reading misses (PyYAML
        # reads each of these as `python -m unittest discover -s tests`), so automation may not write one, even a
        # guarded one: block scalars (`run: |`) and one-line values only.
        head = "name: t\non: push\njobs:\n  a:\n    runs-on: ubuntu-24.04\n    steps:\n"
        continued = (
            '      - run: "python -m\n          unittest discover -s tests"\n',
            "      - run: 'python -m\n          unittest discover -s tests -v'\n",
            '      - run:\n          "python -m\n          unittest discover -s tests"\n',
            "      - run:\n          'python -m unittest discover -s tests'\n",
            '      - run: "python -m \\\n          unittest discover -s tests"\n',
            "      - run: python -m\n          unittest discover -s tests\n",
            '      - run: "python scripts/guarded_tests.py --\n          -m unittest discover -s tests"\n',
            '      - run: "python -m\n          unittest: discover -s tests"\n',  # the open quote alone tells
        )
        for step in continued:
            with self.subTest(step=step):
                _, problems = sp.yaml_command_text(head + step)
                self.assertTrue(problems)
                self.assertIn("continues on another line", problems[0])
        # Codex c5 P4: a decoded line break (a comment, then a command) or an escape not read here fails closed too.
        for step in (
            '      - run: "# unit tests\\npython -m unittest discover -s tests"\n',
            '      - run: "python scripts/guarded_tests.py -- -m unittest\\npython -m unittest discover"\n',
            '      - run: "python -m\\u0020unittest discover -s tests"\n',
            '      - run: "python -m\\x20unittest discover -s tests"\n',
            '      - run: "python -m\\Lunittest discover -s tests"\n',
        ):
            with self.subTest(escaped=step):
                _, problems = sp.yaml_command_text(head + step)
                self.assertTrue(problems)
                self.assertIn("escape this policy does not read", problems[0])
        # One-line quoted values are read decoded, so a guarded one passes and an unguarded one is a command.
        guarded = '      - run: "python scripts/guarded_tests.py -- -m unittest discover -s tests"  # ok\n'
        unguarded = "      - run: 'python -m unittest discover -s ''tests'''\n"
        block = '      - run: |\n          echo "a\n          b"\n          python scripts/guarded_tests.py -- -m unittest\n'
        for step, expected in ((guarded, 0), (unguarded, 1), (block, 0)):
            with self.subTest(step=step):
                text, problems = sp.yaml_command_text(head + step)
                self.assertEqual(problems, [])
                self.assertEqual(len(sp.unguarded_unittest_commands(text, python=False)), expected, text)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_repo(root, L1_VERSION)
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "t.yml").write_text(head + continued[2], encoding="utf-8")
            self.assertTrue(any("continues on another line" in p for p in sp.check_repository(root)))
            (root / ".github" / "workflows" / "t.yml").write_text(head + guarded + block, encoding="utf-8")
            self.assertEqual(sp.check_repository(root), [])
            # Codex c5 P5: the repository-wide unittest check reads it the same way.
            text, unreadable = sp.command_text("t.yml", head + guarded + block)
            self.assertEqual((unreadable, sp.unguarded_unittest_commands(text)), ([], []))
        for workflow in sp.list_files(
            REPO_ROOT / ".github" / "workflows", (".yml", ".yaml"), recursive=False
        ):
            with self.subTest(workflow=workflow.name):
                self.assertEqual(sp.yaml_command_text(_read(workflow))[1], [])

    def test_a_manifest_case_pins_a_repo_and_a_ref(self) -> None:
        # Codex c3 N5: key presence is not pinning.
        pinned = {"cases": [{"repo": "o/r", "ref": "0" * 40}]}
        self.assertEqual(sp._kinds_of(pinned), {"manifest_cases"})
        for case in ({"repo": None, "ref": None}, {"repo": "o/r", "ref": " "}, {"repo": 1, "ref": "x"}, {}):
            with self.subTest(case=case):
                self.assertEqual(sp._kinds_of({"cases": [case]}), {"cases"})

    def test_automation_cannot_switch_the_marker_off(self) -> None:
        flagged = (
            "CI: ''",
            "$env:CI = ''",
            "Remove-Item Env:CI",
            "env -u CI python x.py",
            "unset CI",
            "os.environ.pop('CI')",
            "unset CUPEL_AUTOMATION",
            "CUPEL_AUTOMATION=0 python x.py",
            "env = {k: v for k, v in os.environ.items() if k != 'CUPEL_AUTOMATION'}",
            "env -i python x.py",
            "env --unset=CI python x.py",
            "env --ignore-environment python x.py",
            "$env:CUPEL_AUTOMATION = $x; python x.py",
            # Codex c4 N5: a restore without the save, from another variable, or outside finally.
            "$env:CUPEL_AUTOMATION = $x",
            "$p = $env:CUPEL_AUTOMATION\ntry {\n} finally {\n    $env:CUPEL_AUTOMATION = $q\n}",
            "$p = $env:CUPEL_AUTOMATION\n$env:CUPEL_AUTOMATION = $p",
            "environ['CI'] = os.environ.get('CI')",
        )
        for text in flagged:
            with self.subTest(text=text):
                self.assertTrue(sp.environment_overrides(text))
        for text in (
            '$env:CUPEL_AUTOMATION = "1"',
            'CUPEL_AUTOMATION: "1"',
            "echo CI is green",
            "target='ci::x'",
            "$PreviousAutomation = $env:CUPEL_AUTOMATION",
            "$p = $env:CUPEL_AUTOMATION\ntry {\n    x\n} finally {\n    $env:CUPEL_AUTOMATION = $p\n}",
            # Reading CI is not overriding it (Codex c4 N5).
            "if os.getenv('CI'):",
            'on_ci = os.environ.get("CI", "")',
            "if 'CI' in os.environ:",
        ):
            with self.subTest(text=text):
                self.assertEqual(sp.environment_overrides(text), [])


class TestStepOrder(unittest.TestCase):
    def test_step_order_counts_guarded_and_indirect_benchmarks(self) -> None:
        head = (
            "name: t\non:\n  workflow_dispatch:\njobs:\n  fuzz-p1-linux:\n    runs-on: ubuntu-24.04\n"
            "    timeout-minutes: 5\n    steps:\n      - name: early\n        run: |\n"
        )
        tail = "      - name: thresholds\n        run: |\n          python -c 'passes_go_criterion_4'\n"
        guarded = head + "          python -m cupel.cli benchmark-manifest corpus/x.json || exit 1\n" + tail
        indirect = head + "          bash scripts/run_holdouts.sh\n" + tail
        fake = {"scripts/run_holdouts.sh": "cupel-guard benchmark-manifest corpus/x.json\n"}
        self.assertFalse(_thresholds_before_benchmarks(guarded))
        self.assertFalse(_thresholds_before_benchmarks(indirect, read=fake.get))
        ordered = (
            head.replace("name: early", "name: thresholds")
            + "          python -c 'passes_go_criterion_4'\n"
            + "      - name: late\n        run: |\n          bash scripts/run_holdouts.sh\n"
        )
        self.assertTrue(_thresholds_before_benchmarks(ordered, read=fake.get))

    def test_disabled_or_non_propagating_verdict_steps_are_rejected(self) -> None:
        wf_text = _read(REPO_ROOT / ".github" / "workflows" / "l2-linux.yml")
        self.assertIn(_THRESHOLDS_STEP, wf_text)
        self.assertIn(_HOLDOUT_STEP, wf_text)
        mutations = (
            wf_text.replace(_THRESHOLDS_STEP, _THRESHOLDS_STEP + "        if: false\n"),
            wf_text.replace(_THRESHOLDS_STEP, _THRESHOLDS_STEP + "        continue-on-error: true\n"),
            wf_text.replace(_HOLDOUT_STEP, _HOLDOUT_STEP + "        continue-on-error: true\n"),
            wf_text.replace("        if: success() || failure()\n", "        if: success()\n"),
        )
        for mutated in mutations:
            with self.subTest(index=mutations.index(mutated)):
                self.assertNotEqual(mutated, wf_text)
                self.assertTrue(_gate_flag_problems(mutated))


class TestFloorFeasibility(unittest.TestCase):
    def test_unmeetable_floors_are_detected(self) -> None:
        data = _load("regression-v0.json")
        vuln = sum(1 for c in data["cases"] if c.get("expected") == "VULN")
        too_many = copy.deepcopy(data)
        too_many["regression_floor"]["min_tp"] = vuln + 1
        self.assertTrue(_floor_infeasibility(too_many))
        tax = copy.deepcopy(data)
        tax["regression_floor"]["min_taxonomy_hits"] = {"C99": 1}
        self.assertTrue(_floor_infeasibility(tax))
        self.assertEqual(_floor_infeasibility(data), [])


# --- tests: the repository --------------------------------------------------------------------------------------


class TestCiSuiteGates(unittest.TestCase):
    def test_v1_awaits_its_v04_blind_run_and_v3_is_recorded(self) -> None:
        awaiting = sp.awaiting_blind_run(CORPUS, L1_VERSION)
        self.assertIn(V1, awaiting, "Once v1's blind run is recorded in l1-versions.json, update this test")
        self.assertNotIn("blind-holdout-v3.json", awaiting)

    def test_runtime_rule_agrees_with_the_registry(self) -> None:
        # R2: metadata only; nothing here runs L1.
        awaiting = sp.awaiting_blind_run(CORPUS, L1_VERSION)
        for path in sorted(CORPUS.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "blind_for_l1_versions" not in data:
                continue
            with self.subTest(suite=path.name):
                self.assertEqual(awaits_blind_run(data), path.name in awaiting)

    def test_sources_include_workflows_scripts_and_local_agent_pipeline(self) -> None:
        names = {src.relative_to(REPO_ROOT).as_posix() for src in sp.automation_sources(REPO_ROOT)}
        expected = {"scripts/quality-gate.ps1", ".github/workflows/l2-linux.yml", "scripts/guarded_tests.py"}
        # The multi-agent pipeline under .agents/ is local-only (gitignored), so it exists only in a local clone.
        if (REPO_ROOT / ".agents" / "workflows" / "forja.py").is_file():
            expected.add(".agents/workflows/forja.py")
        self.assertTrue(names >= expected, sorted(expected - names))

    def test_each_source_gates_its_expected_suites(self) -> None:
        by_name = {src.relative_to(REPO_ROOT).as_posix(): src for src in sp.automation_sources(REPO_ROOT)}
        for name, expected in _EXPECTED_GATED.items():
            with self.subTest(source=name):
                gated = {
                    suite
                    for suite, on_benchmark in sp.suite_refs(_read(by_name[name]), CORPUS)
                    if on_benchmark
                }
                self.assertTrue(gated >= expected, f"{name} misses {sorted(expected - gated)}")

    def test_every_benchmark_command_names_a_literal_suite(self) -> None:
        for src in sp.automation_sources(REPO_ROOT):
            with self.subTest(source=src.name):
                text, _ = sp.command_text(src.name, _read(src))
                found = sp.unresolved_invocations(text, CORPUS, python=src.suffix == ".py")
                self.assertEqual(found, [], _FAIL_CLOSED)

    def test_every_suite_automation_names_can_pass_under_current_l1(self) -> None:
        # Every benchmark suite named anywhere counts, not only on a `benchmark` line: a suite passed through an
        # env var or a folded YAML scalar is named on a different line from the command that runs it.
        for suite in sorted(_automation_suites()):
            data = _load(suite)
            if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
                continue
            with self.subTest(suite=suite):
                opts = suite_scoring_options(data)
                go3_applies = (
                    opts["go3_applicable"]
                    and data.get("split") not in _NON_GO3_SPLITS
                    and not opts["go3_blocked_reason"]
                )
                self.assertTrue(
                    go3_applies or opts["regression_floor"] is not None,
                    f"{suite} cannot pass under L1 {L1_VERSION}: GO #3 does not apply and no floor "
                    + _FAIL_CLOSED,
                )
                self.assertEqual(_floor_infeasibility(data), [])

    def test_no_automation_names_a_suite_awaiting_its_blind_run(self) -> None:
        awaiting = sp.awaiting_blind_run(CORPUS, L1_VERSION)
        for src in sp.automation_sources(REPO_ROOT):
            with self.subTest(source=src.name):
                named = {suite for suite, _ in sp.suite_refs(_read(src), CORPUS)}
                self.assertFalse(
                    named & awaiting, f"{src.name} names {sorted(named & awaiting)} {_FAIL_CLOSED}"
                )

    def test_no_test_file_names_an_awaiting_suite_and_runs_l1(self) -> None:
        awaiting = sp.awaiting_blind_run(CORPUS, L1_VERSION)
        names = awaiting | {Path(name).stem for name in awaiting}
        self.assertEqual(sp._test_problems(REPO_ROOT, CORPUS, names), [], _FAIL_CLOSED)
        self.assertTrue((REPO_ROOT / "tests" / sp.CONFIRMATION_TEST_FILE).is_file())

    def test_exemptions_are_only_the_policy_and_this_module_and_neither_calls_a_runner(self) -> None:
        self.assertEqual(set(sp.EXEMPT_TEST_FILES), {"suite_policy.py", Path(__file__).name})
        self.assertTrue(all(reason.strip() for reason in sp.EXEMPT_TEST_FILES.values()))
        nested = REPO_ROOT / "tests" / "sub" / Path(__file__).name
        self.assertFalse(sp.is_exempt(nested, REPO_ROOT), "only the top-level files are exempt")
        for name in sp.EXEMPT_TEST_FILES:
            with self.subTest(exempt=name):
                # Strings may name runners (they are mutation data); code may not reference one.
                self.assertEqual(sp.runner_refs(_read(REPO_ROOT / "tests" / name), strings=False), [])

    def test_policy_reads_the_running_l1_version(self) -> None:
        self.assertEqual(sp.l1_version(REPO_ROOT / "src"), L1_VERSION)

    def test_l2_thresholds_run_before_any_benchmark_step(self) -> None:
        wf_text = _read(REPO_ROOT / ".github" / "workflows" / "l2-linux.yml")
        self.assertTrue(
            _thresholds_before_benchmarks(wf_text), "A holdout failure must not skip the thresholds"
        )
        self.assertEqual(_gate_flag_problems(wf_text), [])

    def test_external_v0_floor_records_documented_v04_result(self) -> None:
        data = _load("external-holdout-manifest-v0.json")
        self.assertEqual(data["blind_for_l1_versions"], ["0.2"])
        self.assertEqual(
            data["regression_floor"], {"min_tp": 10, "max_fp": 1, "min_taxonomy_hits": {"C01": 10}}
        )
        self.assertIn("XH-S04", data["evidence_note"])
        self.assertIn("does not pin", data["evidence_note"])

    def test_preregistered_external_cases_are_unchanged(self) -> None:
        for name, digest in _FROZEN_CASES_SHA256.items():
            with self.subTest(manifest=name):
                blob = json.dumps(
                    _load(name)["cases"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
                )
                self.assertEqual(hashlib.sha256(blob.encode("utf-8")).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
