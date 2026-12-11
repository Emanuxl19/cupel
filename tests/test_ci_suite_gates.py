"""SPEC-024: every suite a CI/cron gate runs must be passable, and no automation may spend a blind run.

The nightly L2 Linux workflow failed on every run after L1 v0.4 because external holdout v0 became blocked for
GO #3 without a regression floor, so its exit status was fixed at failure; the failure also skipped the
L1/L2/L3 threshold step and hid that the same step would run L1 on external holdout v1, whose blind run for
v0.4 has not happened yet.

A suite "awaits its blind run" for the current L1 when it lists ``L1_VERSION`` in ``blind_for_l1_versions`` and
is not in ``corpus/l1-versions.json[L1_VERSION].recorded_in``. A suite whose blind run is recorded (holdout v3
for 0.4) may be replayed; one that awaits it must never be touched by CI, cron, the local gate or unit tests.

These are fail-closed static checks: they over-block where they can (any function named ``main`` counts as running
L1; a script that only reads a suite which later becomes GO #3-blocked without a floor fails I1 after an L1 bump).
Known limits, which they cannot see: helpers imported across test modules; paths built from fragments at run time
(concatenation, ``with_suffix``/``with_name``) or found by directory listing (``CORPUS.glob(...)``); runners
aliased by assignment, ``functools.partial`` or ``getattr``; generators yielding a path; benchmark indirection
deeper than one hop (``make`` targets, ``python -m scripts.x``, a composite action calling a script); remote
actions; corpus files outside ``corpus/*.json``. A runtime refusal in the CLI is the follow-up that closes them.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path

from test_release_v040 import _parse_workflow_yaml

from cupel import cli
from cupel.metrics import _NON_GO3_SPLITS, suite_scoring_options
from cupel.static_audit import L1_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "corpus"
V1 = "external-holdout-manifest-v1.json"
_SAME_FOUR = {"regression-v0.json", "holdout-v0.json", "exploit-corpus-v1.json", "blind-holdout-v2.json"}
_EXPECTED_GATED = {
    ".github/workflows/ci.yml": _SAME_FOUR,
    "scripts/quality-gate.ps1": _SAME_FOUR,
    ".github/workflows/l2-linux.yml": {"external-holdout-manifest-v0.json"},
}
_TOKEN = re.compile(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*")
_LAUNCHER = re.compile(r"(?:cupel\.cli|cupel-guard|-m\s+cupel)\s+(?:benchmark-manifest|benchmark)\b")
_SCRIPT_PATH = re.compile(r"[\w./-]+\.(?:sh|ps1|py)\b")
_L1_ENTRY_POINTS = frozenset(
    {
        "evaluate_benchmark",
        "benchmark_manifest",
        "score_case_reports",
        "scan_corpus",
        "audit_file",
        "audit_file_safe",
        "audit_source",
        "audit_directory",
        "main",
    }
)
_L1_STRING_MARKERS = ("cupel.cli", "cupel-guard")
_FAIL_CLOSED = "(fail-closed check; it may over-block, see this module's docstring)"
# Pre-registered external holdouts: cases and labels are frozen; only gate metadata may change.
_FROZEN_CASES_SHA256 = {
    "external-holdout-manifest-v0.json": "6839249e1510c53cd6057b4571b08878a88171cf242349500ff4bd12ea9969b0",
    V1: "631c6636a670cbbdb06bc41f559e3b91880357cc92150fff04b4e8900d1b60b4",
}


# --- automation text (workflows, scripts, agent hooks) -------------------------------------------------------


def _comment_start(line: str, *, escapes: bool) -> int:
    """Index of a ``#`` that starts a word outside quotes, or ``len(line)``."""
    quote = ""
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
        elif escapes and ch in "\\`":
            escaped = True
        elif quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return i
    return len(line)


def _strip_comment(line: str) -> str:
    """Drop a ``#`` comment only where it is a comment both with and without ``\\``/backtick escapes.

    Shells disagree on escapes (bash single quotes and PowerShell treat ``\\`` literally), so keeping the longer
    reading over-counts instead of dropping a real command.
    """
    return line[: max(_comment_start(line, escapes=True), _comment_start(line, escapes=False))]


def _logical_lines(text: str) -> list[str]:
    """Comment-free lines, joining bash ``\\`` and PowerShell backtick continuations."""
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        if line.endswith(("\\", "`")):
            buf += line[:-1] + " "
            continue
        out.append(buf + line)
        buf = ""
    out.append(buf)
    return [line for line in out if line.strip()]


def _known_suites() -> dict[str, str]:
    """Casefolded file name and stem -> corpus file name (NTFS is case-insensitive; a matrix may list stems)."""
    known: dict[str, str] = {}
    for path in CORPUS.glob("*.json"):
        known[path.name.casefold()] = path.name
        known[path.stem.casefold()] = path.name
    return known


def _line_suites(line: str, known: dict[str, str]) -> list[str]:
    return [known[tok] for tok in _TOKEN.findall(line.casefold().replace("\\", "/")) if tok in known]


def _suite_refs(text: str) -> list[tuple[str, bool]]:
    """(corpus file, on a line mentioning ``benchmark``) for every suite named anywhere in executable text."""
    known = _known_suites()
    refs: list[tuple[str, bool]] = []
    for line in _logical_lines(text):
        on_benchmark = "benchmark" in line.casefold()
        refs.extend((name, on_benchmark) for name in _line_suites(line, known))
    return refs


def _unresolved_launchers(text: str) -> list[str]:
    """Benchmark launcher lines that name no literal corpus suite (globs, variables, matrix expressions)."""
    known = _known_suites()
    return [
        line.strip()
        for line in _logical_lines(text)
        if _LAUNCHER.search(line.casefold()) and not _line_suites(line, known)
    ]


def _automation_sources() -> list[Path]:
    sources = sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml"))
    sources.extend(sorted((REPO_ROOT / ".github" / "actions").rglob("*.y*ml")))
    for pattern in ("*.ps1", "*.sh", "*.py"):
        sources.extend(sorted((REPO_ROOT / "scripts").glob(pattern)))
    for pattern in ("*.py", "*.sh", "*.ps1", "*.json", "*.y*ml"):
        sources.extend(sorted((REPO_ROOT / ".agents").rglob(pattern)))
    return sources


def _repo_text(rel: str) -> str | None:
    path = (REPO_ROOT / rel).resolve()
    if REPO_ROOT.resolve() not in path.parents or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _step_runs_benchmark(step: dict, read: Callable[[str], str | None]) -> bool:
    """A step runs a benchmark if its run text, a repo script it calls, or a local composite action does."""
    run = "\n".join(_logical_lines(step.get("run") or ""))
    texts = [run]
    texts.extend(read(path) or "" for path in _SCRIPT_PATH.findall(run))
    uses = step.get("uses") or ""
    if uses.startswith("./"):
        texts.extend(read(f"{uses.rstrip('/')}/{name}") or "" for name in ("action.yml", "action.yaml"))
    return any("benchmark" in text.casefold() for text in texts)


def _thresholds_before_benchmarks(wf_text: str, read: Callable[[str], str | None] = _repo_text) -> bool:
    steps = _parse_workflow_yaml(wf_text)["jobs"]["fuzz-p1-linux"]["steps"]
    runs = ["\n".join(_logical_lines(step.get("run") or "")) for step in steps]
    thresholds = next((i for i, run in enumerate(runs) if "passes_go_criterion_4" in run), -1)
    benchmark = next((i for i, step in enumerate(steps) if _step_runs_benchmark(step, read)), -1)
    return 0 <= thresholds < benchmark


# --- corpus registry ----------------------------------------------------------------------------------------


def _load(name: str) -> dict:
    return json.loads((CORPUS / name).read_text(encoding="utf-8"))


def _awaiting_blind_run() -> set[str]:
    registry = _load("l1-versions.json")["versions"]
    recorded = {Path(p).name for p in registry.get(L1_VERSION, {}).get("recorded_in", [])}
    awaiting: set[str] = set()
    for path in sorted(CORPUS.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        blind_for = data.get("blind_for_l1_versions") if isinstance(data, dict) else None
        if L1_VERSION in (blind_for or []) and path.name not in recorded:
            awaiting.add(path.name)
    return awaiting


# --- unit-test scan (AST) -----------------------------------------------------------------------------------

_Fn = ast.FunctionDef | ast.AsyncFunctionDef


def _callee(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""


def _names_any(node: ast.AST, names: set[str], tainted: set[str]) -> bool:
    """``names`` are casefolded: NTFS opens a mixed-case path to the same file."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        value = node.value.casefold()
        return any(name in value for name in names)
    if isinstance(node, ast.Name):
        return node.id in tainted
    return isinstance(node, ast.Attribute) and node.attr in tainted


def _mentions(node: ast.AST, names: set[str], tainted: set[str]) -> bool:
    return any(_names_any(sub, names, tainted) for sub in ast.walk(node))


def _target_parts(node: ast.Assign | ast.AnnAssign) -> tuple[set[str], set[str]]:
    """(plain names, attribute names) bound by an assignment, through tuple/list/starred targets."""
    stack: list[ast.expr] = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
    plain: set[str] = set()
    attrs: set[str] = set()
    while stack:
        target = stack.pop()
        if isinstance(target, ast.Name):
            plain.add(target.id)
        elif isinstance(target, ast.Attribute):
            attrs.add(target.attr)
        elif isinstance(target, (ast.Tuple, ast.List)):
            stack.extend(target.elts)
        elif isinstance(target, ast.Starred):
            stack.append(target.value)
    return plain, attrs


def _target_names(node: ast.Assign | ast.AnnAssign) -> set[str]:
    plain, attrs = _target_parts(node)
    return plain | attrs


def _assigns(nodes: list[ast.AST]) -> list[ast.Assign | ast.AnnAssign]:
    return [n for n in nodes if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None]


def _taint_fixpoint(assigns: list[ast.Assign | ast.AnnAssign], names: set[str], outer: set[str]) -> set[str]:
    tainted: set[str] = set()
    while True:
        grown = set(tainted)
        for node in assigns:
            if node.value is not None and _mentions(node.value, names, outer | grown):
                grown |= _target_names(node)
        if grown == tainted:
            return tainted
        tainted = grown


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    parts = [node.test.left, *node.test.comparators]
    has_name = any(isinstance(p, ast.Name) and p.id == "__name__" for p in parts)
    return has_name and any(isinstance(p, ast.Constant) and p.value == "__main__" for p in parts)


def _import_time_nodes(tree: ast.Module) -> list[ast.AST]:
    """Code that runs at import (test discovery): module and class level, inside if/try/with/for/while/match,
    never inside function or lambda bodies nor the ``if __name__ == "__main__":`` block."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) or _is_main_guard(node):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _escaping_targets(body: list[ast.AST], names: set[str], scope: set[str]) -> set[str]:
    """Bindings made inside a function that outlive it: attributes (``self.x``, ``cls.x``) and ``global`` names."""
    declared = {name for node in body if isinstance(node, ast.Global) for name in node.names}
    out: set[str] = set()
    for node in _assigns(body):
        if node.value is not None and _mentions(node.value, names, scope):
            plain, attrs = _target_parts(node)
            out |= attrs | (plain & declared)
    return out


def _global_taint(tree: ast.Module, bodies: list[tuple[_Fn, list[ast.AST]]], names: set[str]) -> set[str]:
    """Import-time constants, bindings that escape functions, and functions whose return value names a suite,
    all to a fixpoint (each step only adds names from a finite set, so it terminates)."""
    import_assigns = _assigns(_import_time_nodes(tree))
    tainted: set[str] = set()
    while True:
        grown = tainted | _taint_fixpoint(import_assigns, names, tainted)
        for fn, body in bodies:
            scope = grown | _taint_fixpoint(_assigns(body), names, grown)
            grown |= _escaping_targets(body, names, scope)
            returns = [n.value for n in body if isinstance(n, ast.Return) and n.value is not None]
            if any(_mentions(value, names, scope) for value in returns):
                grown.add(fn.name)
        if grown == tainted:
            return tainted
        tainted = grown


def _runs_l1(node: ast.AST, runners: set[str]) -> bool:
    if isinstance(node, ast.Call):
        return _callee(node) in runners
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return any(marker in node.value for marker in _L1_STRING_MARKERS)
    return False


def _runner_names(tree: ast.Module, bodies: list[tuple[_Fn, list[ast.AST]]]) -> set[str]:
    """L1 entry points, their import aliases, and any same-module function (by any same name) that runs L1."""
    runners = set(_L1_ENTRY_POINTS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            runners.update(a.asname for a in node.names if a.asname and a.name in _L1_ENTRY_POINTS)
    while True:
        found = {fn.name for fn, body in bodies if any(_runs_l1(n, runners) for n in body)}
        if found <= runners:
            return runners
        runners |= found


def _l1_runs_in_source(source: str, names: set[str]) -> list[str]:
    """Scopes (functions, plus import-time code as ``<import>``) that name one of ``names`` and run L1, directly or
    through a same-module helper."""
    names = {name.casefold() for name in names}
    tree = ast.parse(source)
    bodies = [
        (n, list(ast.walk(n)))
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    tainted = _global_taint(tree, bodies, names)
    runners = _runner_names(tree, bodies)
    scopes: list[tuple[str, list[ast.AST], set[str]]] = [("<import>:0", _import_time_nodes(tree), tainted)]
    for fn, body in bodies:
        scopes.append(
            (f"{fn.name}:{fn.lineno}", body, tainted | _taint_fixpoint(_assigns(body), names, tainted))
        )
    return sorted(
        label
        for label, body, scope in scopes
        if any(_names_any(n, names, scope) for n in body) and any(_runs_l1(n, runners) for n in body)
    )


# --- tests --------------------------------------------------------------------------------------------------


class TestExtractorMutations(unittest.TestCase):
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
                self.assertEqual(_suite_refs(text), [(V1, True)])
        self.assertEqual(_suite_refs(f"cat corpus/{V1}"), [(V1, False)])
        matrix = "matrix:\n  manifest: [external-holdout-manifest-v0, external-holdout-manifest-v1]"
        self.assertIn(V1, {name for name, _ in _suite_refs(matrix)})

    def test_comments_are_not_commands(self) -> None:
        for text in (f"# cupel-guard benchmark corpus/{V1}", f"echo ok  # benchmark corpus/{V1}"):
            with self.subTest(text=text):
                self.assertEqual(_suite_refs(text), [])

    def test_launchers_without_a_literal_suite_fail_closed(self) -> None:
        unresolved = (
            'for m in corpus/external-holdout-manifest-v*.json; do cupel-guard benchmark-manifest "$m"; done',
            "python -m cupel.cli benchmark-manifest corpus/${{ matrix.manifest }}.json",
            "python -m cupel.cli benchmark-manifest $SUITE --cache-dir x",
        )
        for text in unresolved:
            with self.subTest(text=text):
                self.assertTrue(_unresolved_launchers(text))
        self.assertEqual(_unresolved_launchers("python -m cupel.cli benchmark corpus/regression-v0.json"), [])

    def test_test_scanner_follows_constants_helpers_and_aliases(self) -> None:
        set_up = "    @classmethod\n    def setUpClass(cls):\n"
        v1_class = f"class TestV1:\n{set_up}        cls.m = benchmark_manifest(EXT_V1, CACHE)\n"
        other_class = f"class TestOther:\n{set_up}        cls.x = 1\n"
        header = f"EXT_V1 = ROOT / 'corpus' / '{V1}'\n"
        flagged = (
            f"P = ROOT / 'corpus' / '{V1}'\ndef test_x():\n    evaluate_benchmark(P)\n",
            f"def _run(p):\n    return cli.main(['benchmark', p])\ndef test_x():\n    _run('corpus/{V1}')\n",
            f"def test_x():\n    subprocess.run([sys.executable, '-m', 'cupel.cli', 'benchmark', '{V1}'])\n",
            f"class T:\n    M = '{V1}'\n    def test_x(self):\n        benchmark_manifest(self.M)\n",
            header + v1_class + other_class,
            header + other_class + v1_class,
            f"V1_NAME = '{V1}'\nV1_PATH = CORPUS / V1_NAME\ndef test_x():\n    evaluate_benchmark(V1_PATH)\n",
            f"def _v1():\n    p = CORPUS / '{V1}'\n    return p\ndef test_x():\n    evaluate_benchmark(_v1())\n",
            f"from cupel.metrics import evaluate_benchmark as eb\nP = '{V1}'\ndef test_x():\n    eb(P)\n",
            f"def test_x():\n    subprocess.run('python -m cupel.cli benchmark-manifest corpus/{V1}', shell=True)\n",
        )
        for source in flagged:
            with self.subTest(source=source):
                self.assertTrue(_l1_runs_in_source(source, {V1}))
        clean = (
            f"P = ROOT / '{V1}'\ndef test_x():\n    json.loads(P.read_text())\ndef test_y():\n    main([])\n"
            f"def test_z():\n    data = json.loads(P.read_text())\ndef test_w():\n    data = {{}}\n"
            "    evaluate_benchmark(data)\n"
        )
        self.assertEqual(_l1_runs_in_source(clean, {V1}), [])

    def test_test_scanner_follows_fixtures_compound_scopes_and_import_time(self) -> None:
        stem = V1.removesuffix(".json")
        flagged = (
            "class T(unittest.TestCase):\n    @classmethod\n    def setUpClass(cls):\n"
            f"        cls.suite = CORPUS / '{V1}'\n    def test_x(self):\n        evaluate_benchmark(self.suite)\n",
            "class T(unittest.TestCase):\n    def setUp(self):\n"
            f"        self.suite = CORPUS / '{V1}'\n    def test_x(self):\n"
            "        benchmark_manifest(self.suite, CACHE)\n",
            f"try:\n    P = CORPUS / '{V1}'\nexcept Exception:\n    P = None\ndef test_x():\n    evaluate_benchmark(P)\n",
            f"if True:\n    P = CORPUS / '{V1}'\ndef test_x():\n    evaluate_benchmark(P)\n",
            f"P = '{V1}'\nRESULT = evaluate_benchmark(P)\n",
            f"class T:\n    R = evaluate_benchmark('{V1}')\n",
            f"def setUpModule():\n    global P\n    P = CORPUS / '{V1}'\ndef test_x():\n    evaluate_benchmark(P)\n",
            f"P = 'corpus/{V1.upper()}'\ndef test_x():\n    evaluate_benchmark(P)\n",
            f"P = (CORPUS / '{stem}').with_suffix('.json')\ndef test_x():\n    evaluate_benchmark(P)\n",
        )
        for source in flagged:
            with self.subTest(source=source):
                self.assertTrue(_l1_runs_in_source(source, {V1, stem}))
        main_guard = f"P = CORPUS / '{V1}'\nif __name__ == '__main__':\n    unittest.main()\n"
        self.assertEqual(_l1_runs_in_source(main_guard, {V1, stem}), [])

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


class TestCiSuiteGates(unittest.TestCase):
    def test_v1_awaits_its_v04_blind_run_and_v3_is_recorded(self) -> None:
        awaiting = _awaiting_blind_run()
        self.assertIn(V1, awaiting, "Once v1's blind run is recorded in l1-versions.json, update this test")
        self.assertNotIn("blind-holdout-v3.json", awaiting)

    def test_sources_include_workflows_scripts_and_local_agent_pipeline(self) -> None:
        names = {src.relative_to(REPO_ROOT).as_posix() for src in _automation_sources()}
        expected = {"scripts/quality-gate.ps1", ".github/workflows/l2-linux.yml"}
        # The multi-agent pipeline under .agents/ is local-only (gitignored), so it exists only in a local clone.
        if (REPO_ROOT / ".agents" / "workflows" / "forja.py").is_file():
            expected.add(".agents/workflows/forja.py")
        self.assertTrue(names >= expected, sorted(expected - names))

    def test_each_source_gates_its_expected_suites(self) -> None:
        by_name = {src.relative_to(REPO_ROOT).as_posix(): src for src in _automation_sources()}
        for name, expected in _EXPECTED_GATED.items():
            with self.subTest(source=name):
                text = by_name[name].read_text(encoding="utf-8")
                gated = {suite for suite, on_benchmark in _suite_refs(text) if on_benchmark}
                self.assertTrue(gated >= expected, f"{name} misses {sorted(expected - gated)}")

    def test_every_benchmark_launcher_names_a_literal_suite(self) -> None:
        for src in _automation_sources():
            with self.subTest(source=src.name):
                self.assertEqual(_unresolved_launchers(src.read_text(encoding="utf-8")), [], _FAIL_CLOSED)

    def test_every_suite_automation_names_can_pass_under_current_l1(self) -> None:
        # Every benchmark suite named anywhere counts, not only on a `benchmark` line: a suite passed through an
        # env var or a folded YAML scalar is named on a different line from the command that runs it.
        for src in _automation_sources():
            for suite, _on_benchmark in _suite_refs(src.read_text(encoding="utf-8")):
                data = _load(suite)
                if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
                    continue
                with self.subTest(source=src.name, suite=suite):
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

    def test_no_automation_names_a_suite_awaiting_its_blind_run(self) -> None:
        awaiting = _awaiting_blind_run()
        for src in _automation_sources():
            with self.subTest(source=src.name):
                named = {suite for suite, _ in _suite_refs(src.read_text(encoding="utf-8"))}
                self.assertFalse(
                    named & awaiting, f"{src.name} names {sorted(named & awaiting)} {_FAIL_CLOSED}"
                )

    def test_no_unit_test_runs_l1_on_a_suite_awaiting_its_blind_run(self) -> None:
        awaiting = _awaiting_blind_run()
        names = awaiting | {Path(name).stem for name in awaiting}  # stems catch run-time `.json` suffixes
        for path in sorted((REPO_ROOT / "tests").glob("*.py")):
            if path.name == Path(__file__).name:
                continue
            with self.subTest(test_file=path.name):
                hits = _l1_runs_in_source(path.read_text(encoding="utf-8"), names)
                self.assertEqual(hits, [], _FAIL_CLOSED)

    def test_test_scanner_finds_the_real_recorded_v3_replay(self) -> None:
        source = (REPO_ROOT / "tests" / "test_blind_holdout_v3.py").read_text(encoding="utf-8")
        hits = _l1_runs_in_source(source, {"blind-holdout-v3.json"})
        self.assertTrue(any(hit.startswith("test_replay_against_the_pinned_auditor:") for hit in hits), hits)

    def test_l2_thresholds_run_before_any_benchmark_step(self) -> None:
        wf_text = (REPO_ROOT / ".github" / "workflows" / "l2-linux.yml").read_text(encoding="utf-8")
        self.assertTrue(
            _thresholds_before_benchmarks(wf_text), "A holdout failure must not skip the thresholds"
        )
        steps = _parse_workflow_yaml(wf_text)["jobs"]["fuzz-p1-linux"]["steps"]
        holdout = next(step for step in steps if _step_runs_benchmark(step, _repo_text))
        self.assertEqual(
            holdout["if"], "success() || failure()", "A threshold failure must not skip v0 either"
        )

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


class TestExitGateLine(unittest.TestCase):
    _CASE = {
        "id": "V1",
        "name": "exec",
        "expected": "VULN",
        "expected_taxonomies": ["C01"],
        "source": "def evaluate(src):\n    exec(src, {})\n",
    }

    def _run(self, tmp: str, **fields: object) -> tuple[int, str]:
        path = Path(tmp) / "suite.json"
        path.write_text(
            json.dumps({"suite_name": "s", "split": "x", "cases": [self._CASE], **fields}), encoding="utf-8"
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
