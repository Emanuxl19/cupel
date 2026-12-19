"""Static policy that keeps suites awaiting their blind run away from automation and test modules.

A suite awaits its blind run for the current L1 when it lists ``L1_VERSION`` in ``blind_for_l1_versions`` and is not
in ``corpus/l1-versions.json[L1_VERSION].recorded_in``. This module reads automation and test files as text and
parses Python with ``ast``; it never imports a test module, so it can run before test discovery does:

    python -I tests/suite_policy.py [--repo-root DIR]

``scripts/guarded_tests.py`` runs it first (isolated, so nothing under ``tests/`` shadows a module it imports) and
only then starts unittest. Exit status 1 lists the violations.

What keeps a blind run from being spent is the runtime refusal in ``cupel.metrics.check_blind_run`` plus two rules
here that keep its confirmation out of reach of code that runs on its own:

* automation (workflows, local actions, scripts, the local agent pipeline) never mentions ``--blind-run``, any
  abbreviation argparse would accept for it, or ``blind_run``; and unittest only runs through
  ``scripts/guarded_tests.py``;
* a test module that mentions the confirmation never references the corpus (the ``corpus`` directory or any corpus
  file name), and a test module that names an awaiting suite references no L1 runner anywhere in the file.

The other checks are an early warning that automation will keep passing (SPEC-024 I1): automation never names an
awaiting suite, and every ``benchmark``/``benchmark-manifest``/``scan-corpus`` command names a literal
``corpus/<suite>.json`` of the right kind, read with the real CLI parser one command at a time. The grammar they read
is: shell and PowerShell lines with ``\\``/backtick continuations, commands split at every ``&&``, ``||``, ``;`` and
``|``, heredoc bodies fed to Python, Python list/tuple displays and string constants, and YAML with block scalars and
one-line values (a YAML value that continues on another line is reported: ``yaml_command_text``). A line that names
the CLI and a suite command but cannot be read that way is reported, not skipped. Missed forms (suite names built at run time
from fragments, helpers in another module, a launcher prefix list used later) can only reach the runtime refusal.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import re
import shlex
import stat
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCRIPT_PATH = re.compile(r"[\w./-]+\.(?:sh|ps1|py)\b")
L1_ENTRY_POINTS = frozenset(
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
EXEMPT_TEST_FILES = {
    "suite_policy.py": "defines this policy; it names suites and runners only as data",
    "test_ci_suite_gates.py": "tests this policy with mutations that put an awaiting suite next to runner names",
}
_SUITE_COMMANDS = {"benchmark": "cases", "benchmark-manifest": "manifest_cases", "scan-corpus": "evaluators"}
_TOKEN = re.compile(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*")
_SEPARATOR = re.compile(r"&&|\|\||[;|]")
_REDIRECT = re.compile(r"\A(?:\d*|&|\*)(?:>>?|<)(.*)\Z")
_DYNAMIC = re.compile(r"[$%*?`{}\[\]]|\A@")
_DASH_M_CUPEL = re.compile(r"-[a-z]*m\s*['\"]?cupel\b")
_LAUNCHER_TEXT = re.compile(r"cupel\.cli|cupel-guard|-[a-z]*m\s*['\"]?cupel\b")
_SUITE_WORD = re.compile(r"(?<![\w-])(?:benchmark(?:-manifest)?|scan-corpus)(?![\w-])")
_UNITTEST_TEXT = re.compile(r"(?:-[a-z]*m|--module)[\s=]*['\"]?unittest\b")
_DASH_M = re.compile(r"-[a-z]*m")
# The confirmation in any form argparse accepts (``--b`` ... ``--blind-run``, with ``=``) and the keyword argument.
_OPT_IN = re.compile(r"blind[-_]run|(?<![\w-])--b(?:l(?:i(?:n(?:d(?:-(?:r(?:u)?)?)?)?)?)?)?(?![\w-])")
_CI_OVERRIDE = re.compile(
    r"(?<![\w.$-])CI\s*[:=](?!:)|['\"]CI['\"]|\bunset\s+(?:-v\s+)?CI\b|(?<![\w-])-u\s*CI\b|--unset[= ]CI\b"
    r"|\benv\s+-i\b|\benv\s+--ignore-environment\b"
)
_PS_CI = re.compile(r"\benv:CI\b", re.IGNORECASE)  # $env:CI, Remove-Item Env:CI
# Names only the reviewed module may use: the automation marker and the terminal the confirmation needs (the seam
# ``_terminal_answer`` and its helpers, and the original standard input and console type they check).
_AUTOMATION_NAME = re.compile(
    r"CUPEL_AUTOMATION|AUTOMATION_ENV_VARS|_confirm_by_hand|_terminal_answer|_original_stdin_is_a_terminal"
    r"|__stdin__|_WindowsConsoleIO",
    re.IGNORECASE,
)
# Reading CI is not overriding it.
_CI_READ = re.compile(
    r"""(?:getenv|environ\s*\.\s*get)\(\s*['"]CI['"]|['"]CI['"]\s+(?:not\s+)?in\s+(?:os\s*\.\s*)?environ\b"""
)
_PS_FINALLY = re.compile(r"\A\}?\s*finally\s*\{?\Z", re.IGNORECASE)
_AUTOMATION_ON = re.compile(r"(?:\$env:)?CUPEL_AUTOMATION\s*[:=]\s*(['\"]?)1\1\s*\)?\Z", re.IGNORECASE)
# Saving the caller's value before a script switches the marker on, and restoring it in ``finally`` (the quality
# gate), in PowerShell only.
_AUTOMATION_SAVE = re.compile(r"\A\$(\w+)\s*=\s*\$env:CUPEL_AUTOMATION\Z", re.IGNORECASE)
_AUTOMATION_RESTORE = re.compile(r"\A\$env:CUPEL_AUTOMATION\s*=\s*\$(\w+)\Z", re.IGNORECASE)
_ENV_MUTATION = re.compile(
    r"environ\s*\.\s*(?:pop|clear|update|setdefault|popitem)\b|patch\.dict|del\s+[\w.]*environ"
    r"|environ\s*\[[^\]]*\]\s*=|unsetenv|putenv"
)
_ENV_CLEAR = re.compile(r"clear\s*=\s*True|environ\s*\.\s*(?:clear|pop|popitem)\b|del\s+[\w.]*environ")
CONFIRMATION_TEST_FILE = "test_blind_run_guard.py"
_CORPUS_PATH = re.compile(
    r"(?:\A|[/\\.])corpus(?:\Z|[/\\])"
)  # "corpus", "./corpus", "x/corpus/", "corpus\\y"
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
_PYTHON_EXE = re.compile(r"\A(?:python[\d.]*w?|py)(?:\.exe)?\Z")
_WRAPPER = "scripts/guarded_tests.py"

_Argv = list[str | None]


# --- text of shell-like sources ---------------------------------------------------------------------------------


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


def logical_lines(text: str) -> list[str]:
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


def _split_heredocs(text: str) -> tuple[str, list[str]]:
    """(shell text without the bodies of Python heredocs, those bodies dedented). Unterminated bodies stay shell."""
    lines = text.splitlines()
    shell: list[str] = []
    bodies: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        shell.append(line)
        match = _HEREDOC.search(line)
        end = None
        if match and "python" in line.casefold():
            tag = match.group(2)
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == tag), None)
        if end is None:
            i += 1
            continue
        bodies.append(textwrap.dedent("\n".join(lines[i + 1 : end])))
        i = end + 1
    return "\n".join(shell), bodies


def _tokens(segment: str) -> list[str] | None:
    """Shell words of one command, or None when quoting does not close. Backslash is literal (Windows paths)."""
    lexer = shlex.shlex(segment, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


def _segments(text: str, kind: str) -> Iterator[tuple[str, _Argv | None, str]]:
    """(command text, words, kind) for every command, split at every ``&&``, ``||``, ``;`` and ``|``.

    The split ignores quotes on purpose: a separator inside quotes yields a command whose quotes do not close,
    which is reported when it names the CLI instead of being read as one longer command.
    """
    for line in logical_lines(text):
        for segment in _SEPARATOR.split(line):
            if segment.strip():
                words = _tokens(segment)
                yield segment.strip(), (None if words is None else list(words)), kind


def _python_commands(text: str) -> Iterator[tuple[str, _Argv | None, str]]:
    """List and tuple displays as argv (non-literal items are None), plus the commands inside string constants."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        yield from _segments(text, "shell")
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            yield ast.unparse(node), [_literal(item) for item in node.elts], "pylist"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield from _segments(node.value, "pystr")


def _literal(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _commands(text: str, *, python: bool) -> Iterator[tuple[str, _Argv | None, str]]:
    if python:
        yield from _python_commands(text)
        return
    shell, bodies = _split_heredocs(text)
    yield from _segments(shell, "shell")
    for body in bodies:
        yield from _python_commands(body)


# --- corpus ----------------------------------------------------------------------------------------------------


def l1_version(src_root: Path) -> str:
    """``L1_VERSION`` read from ``<src_root>/cupel/static_audit.py`` without importing it."""
    tree = ast.parse((src_root / "cupel" / "static_audit.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "L1_VERSION" for t in targets):
                value = _literal(node.value)
                if value:
                    return value
    raise ValueError("L1_VERSION is not a string literal in static_audit.py")


def _raise(exc: OSError) -> None:
    raise exc


def list_files(directory: Path, suffixes: tuple[str, ...], *, recursive: bool) -> list[Path]:
    """Files under ``directory`` with one of ``suffixes``, sorted. Unlike ``Path.glob``, a directory that cannot be
    listed raises instead of being skipped, so an incomplete scan fails closed. A missing directory is empty."""
    if not directory.exists():
        return []
    found: list[Path] = []
    for current, dirs, files in os.walk(directory, onerror=_raise):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__") if recursive else []
        found.extend(Path(current) / name for name in files if name.casefold().endswith(suffixes))
    return sorted(found)


def _corpus_files(corpus: Path) -> list[Path]:
    return list_files(corpus, (".json",), recursive=False)


def _known_suites(corpus: Path) -> dict[str, str]:
    """Casefolded file name and stem -> corpus file name (NTFS is case-insensitive; a matrix may list stems)."""
    known: dict[str, str] = {}
    for path in _corpus_files(corpus):
        known[path.name.casefold()] = path.name
        known[path.stem.casefold()] = path.name
    return known


def _pins(case: object, key: str) -> bool:
    return isinstance(case, dict) and isinstance(case.get(key), str) and bool(case[key].strip())


def _kinds_of(data: object) -> set[str]:
    """``cases`` (inline benchmark), ``manifest_cases`` (every case pins repo and ref) or ``evaluators`` (scan)."""
    if not isinstance(data, dict):
        return set()
    kinds = {"evaluators"} if isinstance(data.get("evaluators"), list) else set()
    cases = data.get("cases")
    if isinstance(cases, list):
        pinned = bool(cases) and all(_pins(c, "repo") and _pins(c, "ref") for c in cases)
        kinds.add("manifest_cases" if pinned else "cases")
    return kinds


def _suite_kinds(corpus: Path) -> dict[str, set[str]]:
    """Casefolded corpus file name -> the kinds of input it is (see ``_kinds_of``)."""
    return {
        path.name.casefold(): _kinds_of(json.loads(path.read_text(encoding="utf-8")))
        for path in _corpus_files(corpus)
    }


def _registry_entry(corpus: Path, version: str) -> dict:
    registry = json.loads((corpus / "l1-versions.json").read_text(encoding="utf-8"))
    entry = registry.get("versions", {}).get(version) if isinstance(registry, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("recorded_in"), list):
        raise ValueError(f"corpus/l1-versions.json has no entry with a recorded_in list for L1 {version}")
    return entry


def awaiting_blind_run(corpus: Path, version: str) -> set[str]:
    """Corpus files that list ``version`` as blind and are not recorded for it in ``l1-versions.json``."""
    recorded = {Path(p).name for p in _registry_entry(corpus, version)["recorded_in"]}
    awaiting: set[str] = set()
    for path in _corpus_files(corpus):
        data = json.loads(path.read_text(encoding="utf-8"))
        blind_for = data.get("blind_for_l1_versions") if isinstance(data, dict) else None
        if isinstance(blind_for, list) and version in blind_for and path.name not in recorded:
            awaiting.add(path.name)
    return awaiting


# --- automation ------------------------------------------------------------------------------------------------


_AUTOMATION_SUFFIXES = (
    ".yml",
    ".yaml",
    ".py",
    ".sh",
    ".ps1",
    ".psm1",
    ".bat",
    ".cmd",
    ".json",
    ".toml",
    ".cfg",
    ".ini",
)


def automation_sources(root: Path) -> list[Path]:
    """Workflows, local actions, scripts and the local agent pipeline, recursively, code and configuration."""
    sources = list_files(root / ".github" / "workflows", (".yml", ".yaml"), recursive=False)
    for directory in (root / ".github" / "actions", root / "scripts", root / ".agents"):
        sources.extend(list_files(directory, _AUTOMATION_SUFFIXES, recursive=True))
    return sources


def suite_refs(text: str, corpus: Path) -> list[tuple[str, bool]]:
    """(corpus file, on a line mentioning ``benchmark``) for every suite named anywhere in executable text."""
    known = _known_suites(corpus)
    refs: list[tuple[str, bool]] = []
    for line in logical_lines(text):
        on_benchmark = "benchmark" in line.casefold()
        tokens = _TOKEN.findall(line.casefold().replace("\\", "/"))
        refs.extend((known[tok], on_benchmark) for tok in tokens if tok in known)
    return refs


def opt_in_mentions(text: str) -> list[str]:
    """Lines that mention the blind-run confirmation in any form, comments included."""
    return [line.strip() for line in text.splitlines() if _OPT_IN.search(line.casefold())]


def environment_overrides(text: str) -> list[str]:
    """Lines that set or clear ``CI``, or mention the automation marker other than to switch it on.

    Reading ``CI`` is allowed. In PowerShell the marker may also be saved to a variable and restored from that same
    variable after a ``finally`` line (a restore from anything else could switch it off).
    """
    found = []
    saved: set[str] = set()
    in_finally = False
    for line in text.splitlines():
        stripped = line.strip()
        in_finally = in_finally or bool(_PS_FINALLY.match(stripped))
        sets_ci = _CI_OVERRIDE.search(_CI_READ.sub("", line)) or _PS_CI.search(line)
        save = _AUTOMATION_SAVE.match(stripped)
        restore = _AUTOMATION_RESTORE.match(stripped)
        if save:
            saved.add(save.group(1).casefold())
        restores = restore is not None and in_finally and restore.group(1).casefold() in saved
        allowed = _AUTOMATION_ON.search(stripped) or save or restores
        if sets_ci or (_AUTOMATION_NAME.search(line) and not allowed):
            found.append(stripped)
    return found


def _word(item: str | None) -> str:
    return (item or "").strip().casefold()


def _is_guard_exe(word: str) -> bool:
    base = word.replace("\\", "/").rsplit("/", 1)[-1]
    return "://" not in word and "=" not in word and base in {"cupel-guard", "cupel-guard.exe"}


def _launcher_end(argv: _Argv) -> int | None:
    """Index just past ``cupel-guard`` / ``-m cupel.cli`` / ``-Bm cupel`` / ``-mcupel``, or None."""
    for i, item in enumerate(argv):
        word = _word(item)
        if _is_guard_exe(word) or re.fullmatch(r"-[a-z]*mcupel(?:\.cli)?", word):
            return i + 1
        if _DASH_M.fullmatch(word) and i + 1 < len(argv) and _word(argv[i + 1]) in {"cupel.cli", "cupel"}:
            return i + 2
    return None


def _drop_redirections(words: _Argv) -> _Argv:
    out: _Argv = []
    skip_target = False
    for word in words:
        if skip_target:
            skip_target = False
            continue
        match = _REDIRECT.match(word) if word is not None else None
        if match is None:
            out.append(word)
        elif not match.group(1):
            skip_target = True
    return out


def _bare_argv(argv: _Argv) -> _Argv | None:
    """A Python list whose first literal item is a suite command (``main([...])``, an unknown executable)."""
    for i, item in enumerate(argv):
        if item is not None and item != "--":
            return argv[i:] if item.casefold() in _SUITE_COMMANDS else None
    return None


def _suite_command(argv: _Argv, kind: str) -> _Argv | None:
    """The CLI words from the subcommand on if ``argv`` may run a suite command; ``[]`` for a bare shell launcher."""
    end = _launcher_end(argv)
    if end is None:
        return _bare_argv(argv) if kind == "pylist" else None
    rest = _drop_redirections(argv[end:])
    if not rest:
        return [] if kind == "shell" else None  # shell: the subcommand may be on a folded next line
    sub = rest[0]
    if sub is None or _DYNAMIC.search(sub) or sub.casefold() in _SUITE_COMMANDS:
        return rest
    if sub.startswith("-") and sub.casefold() not in {"--version", "-h", "--help"}:
        return rest  # ``--`` or an option before the subcommand: the real parser reads it as the CLI would
    return None


def _parse_cli(words: list[str]) -> argparse.Namespace | None:
    from cupel.cli import _build_parser

    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            return _build_parser().parse_args(words)
    except SystemExit:
        return None


def _input_problem(args: argparse.Namespace, kinds: dict[str, set[str]]) -> str | None:
    target = getattr(args, "suite", None) or getattr(args, "manifest", None)
    if target is None:
        return "it has no suite input"
    path = str(target).replace("\\", "/").removeprefix("./")
    parts = path.split("/")
    if len(parts) != 2 or parts[0] != "corpus" or parts[1].casefold() not in kinds:
        return f"its input {str(target)!r} is not corpus/<suite>.json"
    if _SUITE_COMMANDS[args.command] not in kinds[parts[1].casefold()]:
        return f"{parts[1]} has no '{_SUITE_COMMANDS[args.command]}' list for {args.command}"
    return None


def _invocation_problem(words: _Argv, kinds: dict[str, set[str]]) -> str | None:
    if not words:
        return "a launcher with no subcommand on this line (folded or split command)"
    if any(word is None or _DYNAMIC.search(word) for word in words):
        return "the command is not literal"
    args = _parse_cli([word for word in words if word is not None])
    if args is None or args.command not in _SUITE_COMMANDS:
        return "the CLI parser rejects it"
    if getattr(args, "blind_run", None) is not None:
        return "automation must never pass --blind-run"
    return _input_problem(args, kinds)


def unresolved_invocations(text: str, corpus: Path, *, python: bool = False) -> list[str]:
    """Suite commands whose input is not a literal corpus suite of the right kind, or that cannot be read."""
    kinds = _suite_kinds(corpus)
    found: list[str] = []
    for command, argv, kind in _commands(text, python=python):
        folded = command.casefold()
        names_suite_command = bool(_LAUNCHER_TEXT.search(folded) and _SUITE_WORD.search(folded))
        words = None if argv is None else _suite_command(argv, kind)
        if words is None:
            if names_suite_command and kind != "pylist":
                found.append(
                    f"{command}: names the CLI and a suite command but cannot be read as one command"
                )
            continue
        problem = _invocation_problem(words, kinds)
        if problem:
            found.append(f"{command}: {problem}")
    return found


def _unittest_index(argv: _Argv) -> int | None:
    for i, item in enumerate(argv):
        word = _word(item)
        nxt = _word(argv[i + 1]) if i + 1 < len(argv) else ""
        if re.fullmatch(r"-[a-z]*munittest|--module=unittest", word):
            return i
        if (_DASH_M.fullmatch(word) or word == "--module") and nxt == "unittest":
            return i
    return None


def _wrapped(argv: _Argv, index: int) -> bool:
    """The wrapper script is run by Python (or a list's executable) and ``--`` separates it from unittest."""
    for j in range(index):
        path = _word(argv[j]).replace("\\", "/")
        if path != _WRAPPER and not path.endswith("/" + _WRAPPER):
            continue
        prev = argv[j - 1] if j > 0 else ""
        runs_it = prev is None or bool(
            _PYTHON_EXE.fullmatch(_word(prev).replace("\\", "/").rsplit("/", 1)[-1])
        )
        if runs_it and "--" in argv[j + 1 : index]:
            return True
    return False


def _unittest_problem(command: str, argv: _Argv | None, kind: str) -> str | None:
    index = None if argv is None else _unittest_index(argv)
    if index is not None:
        return None if argv is not None and _wrapped(argv, index) else command
    if kind != "pylist" and _UNITTEST_TEXT.search(command.casefold()):
        return f"{command} (cannot be read as one command)"
    return None


def _ends_in_module_flag(argv: _Argv | None) -> bool:
    return bool(argv) and (_DASH_M.fullmatch(_word(argv[-1])) is not None or _word(argv[-1]) == "--module")


def unguarded_unittest_commands(text: str, *, python: bool = False) -> list[str]:
    """Commands that start unittest without going through ``scripts/guarded_tests.py`` first.

    A shell line ending in ``-m`` (or ``--module``) followed by a line starting with ``unittest`` is one command split
    in two, as a folded YAML scalar (``>-``) joins it: it is reported, since the wrapper cannot be seen across it.
    """
    found: list[str] = []
    dangling: str | None = None
    for command, argv, kind in _commands(text, python=python):
        problem = _unittest_problem(command, argv, kind)
        if problem:
            found.append(problem)
        elif dangling is not None and kind == "shell" and argv and _word(argv[0]) == "unittest":
            found.append(f"{dangling} / {command} (one command split across lines)")
        dangling = command if kind == "shell" and _ends_in_module_flag(argv) else None
    return found


# --- test modules ----------------------------------------------------------------------------------------------


def _is_linked(path: Path) -> bool:
    """A symlink or any other reparse point (a Windows junction is not a symlink to ``os.path.islink`` on 3.11)."""
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _importable_tree(root: Path) -> tuple[list[Path], list[Path]]:
    """(Python files, linked directories) of the part of the checkout tests can be imported from: all of it except the
    library (``src/``) and its top-level hidden directories (``.venv``, ``.cupel_cache``, ``.agents``), which
    ``scripts/guarded_tests.py`` refuses as paths. Linked directories are not entered: unittest discovery follows them,
    so they are reported instead."""
    if not root.is_dir():
        return [], []
    files: list[Path] = []
    linked: list[Path] = []
    for current, dirs, names in os.walk(root, onerror=_raise):
        here = Path(current)
        keep: list[str] = []
        for name in sorted(dirs):
            if name == "__pycache__" or (here == root and (name.startswith(".") or name == "src")):
                continue
            if _is_linked(here / name):
                linked.append(here / name)
            else:
                keep.append(name)
        dirs[:] = keep
        files.extend(here / name for name in names if name.casefold().endswith(".py"))
    return sorted(files), sorted(linked)


def test_sources(root: Path) -> list[Path]:
    """Every Python file test discovery or a named test module could import from the checkout (``_importable_tree``)."""
    return _importable_tree(root)[0]


def _src_test_modules(root: Path) -> list[Path]:
    """Files under ``src/`` named as unittest discovers test modules (``test*.py``): ``-m unittest cupel.test_x``
    would import them, and the test-module rules do not read the library."""
    return [
        p for p in list_files(root / "src", (".py",), recursive=True) if p.name.casefold().startswith("test")
    ]


def is_exempt(path: Path, root: Path) -> bool:
    return path.relative_to(root).as_posix() in {f"tests/{name}" for name in EXEMPT_TEST_FILES}


def _string_runs_l1(value: str) -> bool:
    folded = value.casefold()
    return (
        "cupel.cli" in folded
        or "cupel-guard" in folded
        or bool(_DASH_M_CUPEL.search(folded))
        or folded.strip() == "cupel"
        or (folded in L1_ENTRY_POINTS and folded != "main")
    )


def _node_runner(node: ast.AST, *, strings: bool) -> str | None:
    if isinstance(node, ast.Name) and node.id in L1_ENTRY_POINTS:
        return node.id
    if isinstance(node, ast.Attribute) and node.attr in L1_ENTRY_POINTS:
        is_unittest_main = (
            node.attr == "main" and isinstance(node.value, ast.Name) and node.value.id == "unittest"
        )
        return None if is_unittest_main else node.attr
    if isinstance(node, ast.ImportFrom):
        hits = [a.name for a in node.names if a.name in L1_ENTRY_POINTS]
        return hits[0] if hits else None
    if (
        strings
        and isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _string_runs_l1(node.value)
    ):
        return repr(node.value[:60])
    return None


def runner_refs(source: str, *, strings: bool = True) -> list[str]:
    """Every reference to an L1 runner in a module: names, attributes, imports and (optionally) CLI strings."""
    refs: list[str] = []
    for node in ast.walk(ast.parse(source)):
        ref = _node_runner(node, strings=strings)
        if ref is not None:
            refs.append(f"{ref} (line {getattr(node, 'lineno', '?')})")
    return refs


def _strings(tree: ast.AST) -> list[str]:
    return [
        node.value.casefold()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _corpus_refs(strings: list[str], corpus_names: set[str]) -> list[str]:
    hits = {s[:60] for s in strings if _CORPUS_PATH.search(s.strip())}
    hits |= {name for name in corpus_names for s in strings if name in s}
    return sorted(hits)


_DYNAMIC_IMPORTS = frozenset(
    {"import_module", "__import__", "run_path", "run_module", "exec_module", "load_module"}
)


def _imported_modules(tree: ast.AST) -> set[str]:
    """Top-level names of every import; a relative import counts as ``"."`` and a dynamic one as ``"<dynamic>"``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." if node.level else (node.module or "").split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if name in _DYNAMIC_IMPORTS:
                names.add("<dynamic>")
    return names


# Standard modules the reviewed module may not import: loaders (an alias hides the call), file-tree listing, and
# primitives that drive a terminal or inject console input.
_REVIEWED_MODULE_BANNED_IMPORTS = frozenset(
    {
        "importlib",
        "runpy",
        "pkgutil",
        "zipimport",
        "imp",
        "builtins",
        "glob",
        "pty",
        "tty",
        "termios",
        "fcntl",
    }
    | {"msvcrt", "ctypes", "_winapi", "code", "codeop"}
)
# Names it may not use, called or not: dynamic loading and execution, and listing files (a corpus file can be found
# without spelling its path).
_REVIEWED_MODULE_BANNED_NAMES = frozenset(
    {
        "__import__",
        "import_module",
        "run_path",
        "run_module",
        "exec_module",
        "load_module",
        "modules",
        "__loader__",
    }
    | {
        "__spec__",
        "__builtins__",
        "exec",
        "eval",
        "compile",
        "glob",
        "iglob",
        "rglob",
        "iterdir",
        "walk",
        "fwalk",
    }
    | {"listdir", "scandir"}
)


def _disallowed_imports(tree: ast.AST, local: set[str]) -> list[str]:
    """Imports of the reviewed module outside the standard library and ``cupel``, shadowed by a test module, or of a
    banned standard module."""
    allowed = (set(sys.stdlib_module_names) - _REVIEWED_MODULE_BANNED_IMPORTS) | {"__future__", "cupel"}
    return sorted(name for name in _imported_modules(tree) if name not in allowed or name in local)


def _banned_names(tree: ast.AST) -> list[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _REVIEWED_MODULE_BANNED_NAMES:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in _REVIEWED_MODULE_BANNED_NAMES:
            found.add(node.attr)
        elif isinstance(node, ast.alias) and node.name.rsplit(".", 1)[-1] in _REVIEWED_MODULE_BANNED_NAMES:
            found.add(node.name)
    return sorted(found)


def _confirmation_problems(
    source: str, tree: ast.AST, allowed: bool, corpus_names: set[str], local: set[str]
) -> list[str]:
    """Only the reviewed module may hold the confirmation or touch the automation marker, and it stays synthetic."""
    if not (_OPT_IN.search(source.casefold()) or _AUTOMATION_NAME.search(source)):
        return []
    if not allowed:
        return [
            f"mentions the blind-run confirmation or the automation marker; only tests/{CONFIRMATION_TEST_FILE} may"
        ]
    problems = []
    corpus = _corpus_refs(_strings(tree), corpus_names)
    if corpus:
        problems.append(f"holds the blind-run confirmation and references the corpus: {corpus[:5]}")
    imported = _disallowed_imports(tree, local)
    if imported:
        problems.append(
            f"holds the blind-run confirmation and imports {imported}: only the standard library (no loaders, file "
            f"listing or terminal primitives) and cupel are allowed"
        )
    banned = _banned_names(tree)
    if banned:
        problems.append(
            f"holds the blind-run confirmation and uses {banned}: no dynamic loading, execution or file listing"
        )
    return problems


def test_file_violation(
    source: str,
    names: set[str],
    corpus_names: set[str] | frozenset[str] = frozenset(),
    *,
    confirmation_allowed: bool = False,
    local_modules: set[str] | frozenset[str] = frozenset(),
    automation: bool = False,
) -> list[str]:
    """Why a test module could spend a blind run; empty when it cannot.

    ``names``: awaiting suites (file names and stems). ``corpus_names``: every corpus file name and stem.
    ``confirmation_allowed``: the module is ``CONFIRMATION_TEST_FILE``. ``local_modules``: stems of test modules.
    ``automation``: a script, whose confirmation and marker lines the automation rules check instead.
    """
    folded = {name.casefold() for name in names}
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        text = source.casefold()
        hit = any(n in text for n in folded) or bool(_OPT_IN.search(text) or _AUTOMATION_NAME.search(source))
        return [f"does not parse ({exc.msg}) and names an awaiting suite or the confirmation"] if hit else []
    corpus_folded = {name.casefold() for name in corpus_names}
    problems = (
        []
        if automation
        else _confirmation_problems(source, tree, confirmation_allowed, corpus_folded, set(local_modules))
    )
    if ('"CI"' in source or "'CI'" in source) and _ENV_MUTATION.search(source):
        problems.append("names the CI variable and changes the environment")
    clears = not confirmation_allowed and _ENV_CLEAR.search(source)
    if clears and _corpus_refs(_strings(tree), corpus_folded) and runner_refs(source, strings=False):
        problems.append(
            "clears the environment (and with it the automation marker), references the corpus and L1"
        )
    strings = _strings(tree)
    named = sorted({name for s in strings for name in folded if name in s})
    refs = runner_refs(source) if named else []
    if refs:
        problems.append(f"names {named} and references L1 runners: {', '.join(refs[:5])}")
    return problems


# --- entry point -----------------------------------------------------------------------------------------------


def _check_layout(root: Path) -> None:
    src = root / "src" / "cupel"
    required = [root / "corpus" / "l1-versions.json"] + [
        src / name for name in ("static_audit.py", "metrics.py", "cli.py")
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing or not (root / "tests").is_dir():
        raise ValueError(f"{root} is not a CUPEL checkout (missing {missing or ['tests/']})")


def _import_checkout(root: Path) -> None:
    """Import the checkout's own ``cupel`` now (not lazily) and prove it is that checkout's."""
    sys.path.insert(0, str(root / "src"))
    import cupel.cli
    import cupel.metrics

    for module in (cupel.cli, cupel.metrics):
        origin = Path(module.__file__ or "").resolve()
        if (root / "src").resolve() not in origin.parents:
            raise ImportError(f"{module.__name__} was imported from {origin}, not from {root / 'src'}")


def _runtime_disagreements(corpus: Path, awaiting: set[str]) -> list[str]:
    """Suites where the runtime rule (cupel.metrics) and the registry rule (l1-versions.json) disagree."""
    from cupel.metrics import awaits_blind_run

    problems: list[str] = []
    for path in _corpus_files(corpus):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            isinstance(data, dict)
            and "blind_for_l1_versions" in data
            and awaits_blind_run(data) != (path.name in awaiting)
        ):
            problems.append(
                f"corpus/{path.name}: the runtime and registry rules disagree on whether it awaits its blind run"
            )
    return problems


# One YAML line outside block scalars: indentation, list dashes, an optional key, and the value.
_YAML_LINE = re.compile(r"""\A( *)((?:-(?: +|\Z))*)((?:[\w.$-]+|"[^"]*"|'[^']*') *:(?: +|\Z))?(.*)\Z""")
_YAML_BLOCK = re.compile(r"[|>][+-]?\d*[+-]?\s*(?:#.*)?\Z")
# The double-quoted escapes read here; any other (a line break such as \n, \x.., \u..) is reported, not guessed.
_YAML_ESCAPES = {"\\": "\\", '"': '"', "/": "/", "t": "\t", " ": " "}


def _closing_quote(body: str, quote: str) -> int | None:
    """Index of the quote that ends a YAML scalar in ``body``: ``\\"`` escapes in double quotes, ``''`` in single."""
    i = 0
    while i < len(body):
        if quote == '"' and body[i] == "\\":
            i += 2
            continue
        if body[i] == quote:
            if quote == "'" and body[i + 1 : i + 2] == "'":
                i += 2
                continue
            return i
        i += 1
    return None


def _decode_quoted(body: str, quote: str) -> str | None:
    """The quoted scalar ``body`` decoded, or None when it holds an escape not in ``_YAML_ESCAPES``."""
    if quote == "'":
        return body.replace("''", "'")
    out, i = [], 0
    while i < len(body):
        if body[i] == "\\":
            decoded = _YAML_ESCAPES.get(body[i + 1 : i + 2])
            if decoded is None:
                return None
            out.append(decoded)
            i += 2
            continue
        out.append(body[i])
        i += 1
    return "".join(out)


def _yaml_value(value: str) -> tuple[str | None, str]:
    """A one-line value as YAML reads it (quotes decoded), or None and why the line cannot be read that way."""
    if not value[:1] or value[0] not in "\"'":
        return value, ""
    end = _closing_quote(value[1:], value[0])
    if end is None or not re.fullmatch(r"\s*(?:#.*)?", value[end + 2 :]):
        return None, "a value continues on another line"
    decoded = _decode_quoted(value[1 : end + 1], value[0])
    if decoded is None:
        return None, "a quoted value holds a line break or an escape this policy does not read"
    return decoded, ""


def yaml_command_text(text: str) -> tuple[str, list[str]]:
    """``text`` as the per-line command scan should read it, and the lines it cannot read.

    Block scalars (``run: |``) are kept as they are: their lines are the commands. Elsewhere a quoted value on one line
    is decoded, and any value that continues on another line (a quoted value left open, an escaped line break, a plain
    value folded onto the next line, a value on the line after its key) is reported: YAML folds such a value into one
    command that line-by-line reading would miss, so automation writes it on one line or as a block scalar.
    """
    lines = text.splitlines()
    out: list[str] = []
    problems: list[str] = []
    block: int | None = None
    for number, line in enumerate(lines, 1):
        indent = len(line) - len(line.lstrip(" "))
        if block is not None and (not line.strip() or indent > block):
            out.append(line)
            continue
        block = None
        match = _YAML_LINE.match(line)
        if (
            not line.strip()
            or line.lstrip().startswith("#")
            or line.strip() in ("---", "...")
            or match is None
        ):
            out.append(line)
            continue
        spaces, dashes, key, value = match.groups()
        if _YAML_BLOCK.fullmatch(value):
            block = len(spaces) + len(dashes)
            out.append(line)
            continue
        decoded, why = _yaml_value(value)
        if decoded is None or (not dashes and not key and value.strip() and number > 1):
            problems.append(f"line {number}: {why or 'a value continues on another line'}: {line.strip()}")
            out.append("")
            continue
        out.append(spaces + dashes + (key or "") + decoded)
    return "\n".join(out), problems


def command_text(rel: str, text: str) -> tuple[str, list[str]]:
    """An automation source as the command scans read it, and the lines they cannot read (YAML only)."""
    return yaml_command_text(text) if rel.endswith((".yml", ".yaml")) else (text, [])


def _command_problems(rel: str, text: str, corpus: Path, *, python: bool, note: str = "") -> list[str]:
    problems = [f"{rel}: {p}{note}" for p in unresolved_invocations(text, corpus, python=python)]
    problems.extend(
        f"{rel}: unittest outside {_WRAPPER}: {p}{note}"
        for p in unguarded_unittest_commands(text, python=python)
    )
    return problems


def _source_problems(
    rel: str, text: str, corpus: Path, awaiting: set[str], version: str, *, python: bool
) -> list[str]:
    problems: list[str] = []
    named = sorted({suite for suite, _ in suite_refs(text, corpus)} & awaiting)
    if named:
        problems.append(f"{rel}: names {named}, which await their blind run under L1 {version}")
    problems.extend(f"{rel}: mentions the blind-run confirmation: {line}" for line in opt_in_mentions(text))
    problems.extend(
        f"{rel}: overrides the automation environment: {line}" for line in environment_overrides(text)
    )
    readable, unreadable = command_text(rel, text)
    problems.extend(f"{rel}: {p}" for p in unreadable)
    return problems + _command_problems(rel, readable, corpus, python=python)


def _automation_problems(root: Path, corpus: Path, awaiting: set[str], version: str) -> list[str]:
    problems: list[str] = []
    for src in automation_sources(root):
        rel = src.relative_to(root).as_posix()
        text = src.read_text(encoding="utf-8")
        problems.extend(_source_problems(rel, text, corpus, awaiting, version, python=src.suffix == ".py"))
    return problems


def _test_problems(root: Path, corpus: Path, names: set[str]) -> list[str]:
    sources = test_sources(root)
    # Every name a test module or package under tests/ could be imported as (stems and directory names).
    local = {path.stem for path in sources} | {
        part for path in sources for part in path.relative_to(root).parts[:-1]
    }
    corpus_names = set(_known_suites(corpus))
    problems: list[str] = []
    for path in sources:
        rel = path.relative_to(root).as_posix()
        if is_exempt(path, root):
            continue
        violations = test_file_violation(
            path.read_text(encoding="utf-8"),
            names,
            corpus_names,
            confirmation_allowed=rel == f"tests/{CONFIRMATION_TEST_FILE}",
            local_modules=local - {path.stem},
            # Scripts are automation: the marker lines they may hold are checked by environment_overrides.
            automation=rel.startswith("scripts/"),
        )
        problems.extend(f"{rel}: {p}" for p in violations)
    problems.extend(
        f"{path.relative_to(root).as_posix()}: a linked directory: test discovery follows it and this policy does not"
        for path in _importable_tree(root)[1]
    )
    problems.extend(
        f"{path.relative_to(root).as_posix()}: a test module in src/, which this policy does not read as one"
        for path in _src_test_modules(root)
    )
    data_files = list_files(
        root / "tests", tuple(s for s in _AUTOMATION_SUFFIXES if s != ".py"), recursive=True
    )
    for path in data_files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        problems.extend(
            f"{rel}: test data mentions the blind-run confirmation: {line}" for line in opt_in_mentions(text)
        )
    return problems


def check_repository(root: Path) -> list[str]:
    _check_layout(root)
    corpus = root / "corpus"
    version = l1_version(root / "src")
    awaiting = awaiting_blind_run(corpus, version)
    names = awaiting | {Path(name).stem for name in awaiting}
    problems = _runtime_disagreements(corpus, awaiting)
    problems += _automation_problems(root, corpus, awaiting, version)
    problems += _test_problems(root, corpus, names)
    return problems


def run_policy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="suite_policy.py", description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        _check_layout(root)
        _import_checkout(root)  # the checkout's own cupel (CLI parser, runtime rule), never tests/
        problems = check_repository(root)
    except (OSError, ValueError, SyntaxError, ImportError, RecursionError, SystemExit) as exc:
        # SystemExit too: an import that exits early must not read as success. The wrapper also requires the
        # completion line below, so any other early exit fails closed.
        print(f"suite policy: cannot check the repository ({exc!r}); failing closed", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"suite policy: {problem}")
    if problems:
        print(f"suite policy: {len(problems)} violation(s)", file=sys.stderr)
        return 1
    print("suite policy: OK")
    return 0


if __name__ == "__main__":
    sys.exit(run_policy())
