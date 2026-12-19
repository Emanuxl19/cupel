"""SPEC-026 R1: the library and the CLI refuse to run L1 on a suite that awaits its blind run.

A suite awaits its blind run when ``L1_VERSION`` is in its ``blind_for_l1_versions`` and it records no run by the
current L1 (``recorded_first_run`` is an object with a non-blank ``run_at`` and ``static_auditor.version`` is
``f"v{L1_VERSION}"``). Only an explicit ``blind_run=<suite_name>`` (CLI ``--blind-run``) lets that one call run, and
only by hand: a person at a terminal types the suite name, and under automation (``CI`` or ``CUPEL_AUTOMATION`` set)
every confirmation is refused before any prompt. Passing it for a suite that does not await a blind run is refused
too.

This is the one test module allowed to hold the confirmation, replace the terminal seam ``metrics._terminal_answer``
and switch the automation marker off (tests/suite_policy.py enforces it), so it stays synthetic: no corpus path or
name, no file listing or dynamic loading, it imports only the standard library and ``cupel``, and its fake terminal
answers only for its own synthetic suites.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from cupel import cli, corpus_runner, metrics
from cupel.corpus_runner import benchmark_manifest, scan_corpus
from cupel.metrics import (
    AUTOMATION_ENV_VARS,
    BlindRunRefused,
    awaits_blind_run,
    check_blind_run,
    evaluate_benchmark,
)
from cupel.static_audit import L1_VERSION

_SOURCE = "def evaluate(src):\n    exec(src, {})\n"
_CASE = {"id": "V1", "name": "exec", "expected": "VULN", "expected_taxonomies": ["C01"], "source": _SOURCE}
_MANIFEST_CASE = {
    "id": "M1",
    "name": "exec",
    "repo": "octo/demo",
    "path": "evaluate.py",
    "ref": "0123456789abcdef0123456789abcdef01234567",
    "expected": "VULN",
    "expected_taxonomies": ["C01"],
    "ecosystem": "test",
}
_EVALUATOR = {k: _MANIFEST_CASE[k] for k in ("repo", "path", "ref", "ecosystem")} | {"id": "E1"}
_RECORDED: dict[str, Any] = {
    "recorded_first_run": {"run_at": "2026-01-01T00:00:00Z"},
    "static_auditor": {"version": f"v{L1_VERSION}"},
}
_AWAITING: dict[str, Any] = {"blind_for_l1_versions": [L1_VERSION]}
_NAME = "synthetic-awaiting"
# The only suites the fake terminal answers for: a prompt for any other suite finds no terminal. Prompts are compared
# whole: a name that merely contains a synthetic one ("replica of 'synthetic-awaiting'") is another suite.
_SYNTHETIC_NAMES = frozenset({_NAME, "stem-only"})
_SYNTHETIC_PROMPTS = frozenset(
    f"Type the suite name to spend the single blind run of {name!r} under L1 {L1_VERSION}: "
    for name in _SYNTHETIC_NAMES
)


def _suite(**fields: Any) -> dict[str, Any]:
    return {"suite_name": _NAME, "split": "synthetic", "cases": [_CASE], **fields}


def _manifest(**fields: Any) -> dict[str, Any]:
    return {"suite_name": _NAME, "split": "synthetic_manifest", "cases": [_MANIFEST_CASE], **fields}


def _corpus(**fields: Any) -> dict[str, Any]:
    return {"suite_name": _NAME, "evaluators": [_EVALUATOR], **fields}


def _write(tmp: str, data: dict[str, Any], name: str = "suite.json") -> Path:
    path = Path(tmp) / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _assert_notice(case: unittest.TestCase, err: str) -> None:
    for part in (
        "Blind run",
        _NAME,
        L1_VERSION,
        "explicitly confirmed",
        "counts as measured even if this run fails or is interrupted",
        "verifies neither",
        "recorded_first_run",
    ):
        case.assertIn(part, err)


def _no_terminal() -> dict[str, Any]:
    """Popen options for a child with no terminal at all: a new session (no /dev/tty) or no console (Windows)."""
    if os.name == "nt":
        return {"creationflags": subprocess.DETACHED_PROCESS}
    return {"start_new_session": True}


class _ByHand(unittest.TestCase):
    """Run as a person would, outside automation: the automation markers are cleared for each test (CI sets ``CI``
    and the guarded test runner sets ``CUPEL_AUTOMATION``), and the terminal seam ``metrics._terminal_answer`` is
    replaced by a person who types ``self.typed`` (None: no terminal). Prompts go to ``self.prompts``; the library's
    announcements on stderr are captured."""

    def setUp(self) -> None:
        self.enterContext(mock.patch.dict(os.environ))
        for name in AUTOMATION_ENV_VARS:
            os.environ.pop(name, None)
        self.typed: str | None = _NAME
        self.prompts: list[str] = []
        self.stderr_at_prompt: list[str] = []
        self.enterContext(mock.patch.object(metrics, "_terminal_answer", self._answer))
        self.enterContext(redirect_stderr(io.StringIO()))

    def _answer(self, prompt: str) -> str | None:
        self.prompts.append(prompt)
        self.stderr_at_prompt.append(getattr(sys.stderr, "getvalue", str)())
        if self.typed is None or prompt not in _SYNTHETIC_PROMPTS:
            return (
                None  # the fake terminal answers only for this module's synthetic suites (Codex c4 L2, c5 P1)
            )
        return self.typed + "\n"


class TestAwaitsBlindRun(_ByHand):
    def test_listed_and_unrecorded_suite_awaits(self) -> None:
        self.assertTrue(awaits_blind_run(_suite(**_AWAITING)))

    def test_unlisted_or_absent_version_does_not_await(self) -> None:
        self.assertFalse(awaits_blind_run(_suite()))
        self.assertFalse(awaits_blind_run(_suite(blind_for_l1_versions=["0.0-other"])))

    def test_run_recorded_by_the_current_auditor_does_not_await(self) -> None:
        self.assertFalse(awaits_blind_run(_suite(**_AWAITING, **_RECORDED)))

    def test_any_other_record_still_awaits(self) -> None:
        other_auditor = dict(_RECORDED, static_auditor={"version": "v0.0-other"})
        variants = (
            other_auditor,
            dict(_RECORDED, recorded_first_run="yes"),
            dict(_RECORDED, recorded_first_run=None),
            dict(_RECORDED, static_auditor=None),
            dict(_RECORDED, static_auditor={"version": L1_VERSION}),  # the label is "v" + version
            {"static_auditor": {"version": f"v{L1_VERSION}"}},  # frozen, not run yet
            dict(_RECORDED, recorded_first_run={}),  # a record needs a run time (Codex c1 N1)
            dict(_RECORDED, recorded_first_run={"run_at": " "}),
            dict(_RECORDED, recorded_first_run={"run_at": 1}),
        )
        for record in variants:
            with self.subTest(record=record):
                self.assertTrue(awaits_blind_run(_suite(**_AWAITING, **record)))

    def test_malformed_blind_for_is_rejected(self) -> None:
        for raw in ("0.4", [], [""], [4]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                awaits_blind_run(_suite(blind_for_l1_versions=raw))


class TestCheckBlindRun(_ByHand):
    def test_refusal_is_a_value_error_naming_suite_version_and_opt_in(self) -> None:
        self.assertTrue(issubclass(BlindRunRefused, ValueError))
        with self.assertRaises(BlindRunRefused) as ctx:
            check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=None)
        message = str(ctx.exception)
        for part in (_NAME, L1_VERSION, "--blind-run"):
            self.assertIn(part, message)

    def test_matching_opt_in_passes(self) -> None:
        check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=_NAME)

    def test_wrong_name_is_refused(self) -> None:
        for wrong in ("other-suite", _NAME.upper(), f" {_NAME}", ""):
            with self.subTest(wrong=wrong), self.assertRaises(BlindRunRefused):
                check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=wrong)

    def test_opt_in_for_a_suite_that_does_not_await_is_refused(self) -> None:
        for data in (_suite(), _suite(**_AWAITING, **_RECORDED)):
            with self.subTest(data=sorted(data)), self.assertRaises(BlindRunRefused) as ctx:
                check_blind_run(data, suite_name=_NAME, blind_run=_NAME)
            self.assertIn("does not await", str(ctx.exception))

    def test_non_string_opt_in_is_a_type_error(self) -> None:
        for bad in (True, 1, [_NAME]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=bad)  # type: ignore[arg-type]

    def test_suites_that_do_not_await_run_without_opt_in(self) -> None:
        check_blind_run(_suite(), suite_name=_NAME, blind_run=None)
        check_blind_run(_suite(**_AWAITING, **_RECORDED), suite_name=_NAME, blind_run=None)

    def test_every_confirmation_is_refused_under_automation(self) -> None:
        # Codex c2 J1/J2: test fixtures and automation helpers derived the confirmation from the suite itself.
        awaiting = _suite(**_AWAITING)
        for name in AUTOMATION_ENV_VARS:
            for value in ("1", "true", "anything", "0", "false"):
                with self.subTest(var=name, value=value), mock.patch.dict(os.environ, {name: value}):
                    err = io.StringIO()
                    with redirect_stderr(err), self.assertRaises(BlindRunRefused) as ctx:
                        check_blind_run(awaiting, suite_name=_NAME, blind_run=_NAME)
                    self.assertIn(name, str(ctx.exception))
                    self.assertIn("automation", str(ctx.exception))
                    self.assertEqual(err.getvalue(), "")  # refused, so nothing was announced
                    with self.assertRaises(BlindRunRefused):  # the suite stays protected
                        check_blind_run(awaiting, suite_name=_NAME, blind_run=None)
                    check_blind_run(_suite(), suite_name=_NAME, blind_run=None)  # replays still run

    def test_a_confirmation_needs_the_name_typed_at_a_terminal(self) -> None:
        # Codex c3 K2: a child started with a clean environment has no automation marker, so the absence of one
        # never authorizes a run. The name typed at the terminal does.
        awaiting = _suite(**_AWAITING)
        self.typed = None
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(BlindRunRefused) as ctx:
            check_blind_run(awaiting, suite_name=_NAME, blind_run=_NAME)
        self.assertIn("needs a person at a terminal", str(ctx.exception))
        self.assertEqual(err.getvalue(), "")  # no announcement
        for typed in ("", "other-suite", _NAME.upper(), f" {_NAME}"):
            with self.subTest(typed=typed):
                self.typed = typed
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(BlindRunRefused) as ctx:
                    check_blind_run(awaiting, suite_name=_NAME, blind_run=_NAME)
                self.assertIn("does not match", str(ctx.exception))
                self.assertNotIn("Blind run of suite", err.getvalue())

    def test_the_prompt_names_the_suite_and_comes_before_the_announcement(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=_NAME)
        self.assertEqual(len(self.prompts), 1)
        self.assertNotIn("Blind run of suite", self.stderr_at_prompt[0])  # asked before the announcement
        self.assertIn("Type the suite name", self.prompts[0])
        self.assertIn(_NAME, self.prompts[0])
        self.assertIn(L1_VERSION, self.prompts[0])
        _assert_notice(self, err.getvalue())

    def test_no_prompt_unless_the_name_matches(self) -> None:
        for data, opt_in in ((_suite(**_AWAITING), None), (_suite(**_AWAITING), "other"), (_suite(), None)):
            with self.subTest(opt_in=opt_in), contextlib.suppress(BlindRunRefused):
                check_blind_run(data, suite_name=_NAME, blind_run=opt_in)
        self.assertEqual(self.prompts, [])

    def _child(
        self, code: str, env: dict[str, str], stdin_text: str | None = None, *, detached: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run ``code`` with stdin from a pipe carrying ``stdin_text`` or from ``DEVNULL``. Detached: no terminal at
        all. Otherwise the child keeps the terminal this test run has, if any (a person's console or tty), and only
        its standard input is not one; a reader that ignored that would wait there until the timeout."""
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            input=stdin_text,
            stdin=None if stdin_text is not None else subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            **(_no_terminal() if detached else {}),
        )

    def _clean_env(self, tmp: str) -> dict[str, str]:
        from cupel.sandbox import build_clean_env

        src = str(Path(metrics.__file__).resolve().parents[1])
        env = build_clean_env(Path(tmp), extra_env={"PYTHONPATH": src})
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        self.assertFalse(set(AUTOMATION_ENV_VARS) & set(env))
        return env

    def test_the_real_terminal_reader_finds_none_without_a_terminal(self) -> None:
        # The real seam (the tests above replace it), in children whose standard input is a pipe or DEVNULL, with no
        # terminal at all or with the one this test run has: it returns None at once, without a prompt.
        with tempfile.TemporaryDirectory() as tmp:
            code = "from cupel import metrics; print(metrics._terminal_answer('x? ') is None)"
            for detached in (True, False):
                for stdin_text in (_NAME + "\n", None):
                    with self.subTest(detached=detached, piped=stdin_text is not None):
                        child = self._child(code, self._clean_env(tmp), stdin_text, detached=detached)
                        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                        self.assertEqual(child.stdout.strip(), "True")

    def test_the_original_standard_input_must_be_a_terminal(self) -> None:
        # Codex c4 L1: a stand-in for stdin (a mock's isatty() is truthy, a StringIO has no console) is not one.
        for stand_in in (None, io.StringIO(), mock.MagicMock(), mock.MagicMock(spec=io.TextIOBase)):
            with (
                self.subTest(stand_in=type(stand_in).__name__),
                mock.patch.object(sys, "__stdin__", stand_in),
            ):
                self.assertFalse(metrics._original_stdin_is_a_terminal())

    def test_the_fake_terminal_answers_only_for_synthetic_suites(self) -> None:
        for other in ("another-suite", f"replica of {_NAME!r}", f"{_NAME} v2", f"x{_NAME}"):
            with self.subTest(other=other), tempfile.TemporaryDirectory() as tmp:
                self.typed = other
                path = _write(tmp, _suite(**_AWAITING, suite_name=other))
                with (
                    mock.patch.object(metrics, "audit_source") as audit,
                    self.assertRaises(BlindRunRefused) as ctx,
                ):
                    evaluate_benchmark(path, blind_run=other)
                self.assertIn("needs a person at a terminal", str(ctx.exception))
                audit.assert_not_called()
        self.typed = _NAME
        check_blind_run(
            _suite(**_AWAITING), suite_name=_NAME, blind_run=_NAME
        )  # the synthetic suite still runs

    def test_a_clean_child_without_a_terminal_cannot_confirm(self) -> None:
        # Codex c3 K2 and c4 L1, end to end: the project's own clean-environment helper drops both markers, and
        # neither a pipe carrying the name nor an ordinary stdin mock (truthy isatty, readline giving the name) is a
        # terminal, so the CLI refuses before any audit (exit 2).
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _suite(**_AWAITING))
            env = self._clean_env(tmp)
            argv = repr(["benchmark", str(path), "--blind-run", _NAME])
            plain = f"import sys; from cupel import cli; sys.exit(cli.main({argv}))"
            mocked = (
                "import io, sys; from unittest import mock; from cupel import cli\n"
                f"stdin = mock.MagicMock(spec=io.TextIOBase); stdin.readline.return_value = {_NAME!r} + '\\n'\n"
                f"with mock.patch('sys.stdin', stdin):\n    sys.exit(cli.main({argv}))\n"
            )
            for label, code, stdin_text, detached in (
                ("devnull", plain, None, True),
                ("pipe with the name", plain, _NAME + "\n", True),
                ("stdin mock", mocked, None, True),
                ("stdin mock, terminal kept", mocked, None, False),
                ("pipe with the name, terminal kept", plain, _NAME + "\n", False),
            ):
                with self.subTest(label):
                    child = self._child(code, env, stdin_text, detached=detached)
                    self.assertEqual(child.returncode, 2, child.stdout + child.stderr)
                    self.assertIn("needs a person at a terminal", child.stdout)
                    self.assertNotIn("Blind run of suite", child.stderr)

    def test_blank_automation_variables_do_not_count(self) -> None:
        with mock.patch.dict(os.environ, dict.fromkeys(AUTOMATION_ENV_VARS, " ")):
            check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=_NAME)

    def test_accepted_confirmation_is_announced_and_others_are_not(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            check_blind_run(_suite(**_AWAITING), suite_name=_NAME, blind_run=_NAME)
        _assert_notice(self, err.getvalue())
        for data, opt_in in (
            (_suite(), None),
            (_suite(**_AWAITING, **_RECORDED), None),
            (_suite(**_AWAITING), None),
        ):
            quiet = io.StringIO()
            with redirect_stderr(quiet), contextlib.suppress(BlindRunRefused):
                check_blind_run(data, suite_name=_NAME, blind_run=opt_in)
            self.assertEqual(quiet.getvalue(), "")

    def test_awaiting_suite_without_a_usable_name_is_refused_even_with_a_matching_opt_in(self) -> None:
        # Codex c1 H1: a null name compared equal to the absent opt-in (None != None is False).
        # The person at the terminal types exactly that name, so only the name check can refuse it.
        for name in (None, "", " ", f" {_NAME}", f"{_NAME}\n", 7, [_NAME]):
            self.typed = name.rstrip("\n") if isinstance(name, str) else ""
            for opt_in in (None, "", name if isinstance(name, str) else None):
                with self.subTest(name=name, opt_in=opt_in), self.assertRaises(BlindRunRefused) as ctx:
                    check_blind_run(_suite(**_AWAITING), suite_name=name, blind_run=opt_in)
                self.assertIn("cannot be confirmed", str(ctx.exception))


class TestLibraryEntryPoints(_ByHand):
    def test_evaluate_benchmark_refuses_before_any_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _suite(**_AWAITING))
            with (
                mock.patch.object(metrics, "audit_source") as audit_source,
                mock.patch.object(metrics, "audit_file") as audit_file,
                self.assertRaises(BlindRunRefused),
            ):
                evaluate_benchmark(path)
        audit_source.assert_not_called()
        audit_file.assert_not_called()

    def test_evaluate_benchmark_uses_the_file_stem_without_suite_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = _suite(**_AWAITING)
            del data["suite_name"]
            path = _write(tmp, data, name="stem-only.json")
            with self.assertRaises(BlindRunRefused):
                evaluate_benchmark(path, blind_run=_NAME)
            self.typed = "stem-only"
            self.assertEqual(evaluate_benchmark(path, blind_run="stem-only").tp, 1)

    def test_null_or_blank_suite_names_never_run_an_awaiting_suite(self) -> None:
        for name in (None, "", "   "):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                suite = _write(tmp, _suite(**_AWAITING, suite_name=name), name="s.json")
                corpus = _write(tmp, _corpus(**_AWAITING, suite_name=name), name="c.json")
                with (
                    mock.patch.object(metrics, "audit_source") as audit_source,
                    mock.patch.object(corpus_runner, "_prepare_cache_root") as prepare,
                    mock.patch.object(corpus_runner, "_fetch_via_gh") as fetch,
                ):
                    for opt_in in (None, "", "s", "c"):
                        with self.assertRaises(BlindRunRefused):
                            evaluate_benchmark(suite, blind_run=opt_in)
                        with self.assertRaises(BlindRunRefused):
                            scan_corpus(corpus, Path(tmp) / "cache", blind_run=opt_in)
                audit_source.assert_not_called()
                prepare.assert_not_called()
                fetch.assert_not_called()

    def test_evaluate_benchmark_runs_the_opted_in_blind_run_and_replays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            awaiting = _write(tmp, _suite(**_AWAITING), name="a.json")
            recorded = _write(tmp, _suite(**_AWAITING, **_RECORDED), name="r.json")
            self.assertEqual(evaluate_benchmark(awaiting, blind_run=_NAME).tp, 1)
            self.assertEqual(evaluate_benchmark(recorded).tp, 1)

    def test_benchmark_manifest_refuses_before_cache_fetch_or_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _manifest(**_AWAITING))
            cache = Path(tmp) / "cache"
            with (
                mock.patch.object(corpus_runner, "_prepare_cache_root") as prepare,
                mock.patch.object(corpus_runner, "_fetch_via_gh") as fetch,
                mock.patch.object(corpus_runner, "audit_file") as audit_file,
                self.assertRaises(BlindRunRefused),
            ):
                benchmark_manifest(path, cache)
            self.assertFalse(cache.exists())
        prepare.assert_not_called()
        fetch.assert_not_called()
        audit_file.assert_not_called()

    def test_benchmark_manifest_runs_the_opted_in_blind_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _manifest(**_AWAITING))
            with mock.patch.object(corpus_runner, "_fetch_via_gh", return_value=_SOURCE) as fetch:
                result = benchmark_manifest(path, Path(tmp) / "cache", blind_run=_NAME)
        fetch.assert_called_once()
        self.assertEqual(result.tp, 1)

    def test_the_notice_precedes_the_first_side_effect(self) -> None:
        # Codex c2 J7: a run that failed at the second fetch printed nothing, so it looked untouched.
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            seen: list[str] = []

            def fetch(*_args: object, **_kwargs: object) -> str:
                seen.append(err.getvalue())
                return _SOURCE

            path = _write(tmp, _manifest(**_AWAITING))
            with redirect_stderr(err), mock.patch.object(corpus_runner, "_fetch_via_gh", side_effect=fetch):
                benchmark_manifest(path, Path(tmp) / "cache", blind_run=_NAME)
        self.assertEqual(len(seen), 1)
        _assert_notice(self, seen[0])

    def test_scan_corpus_refuses_before_cache_fetch_or_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _corpus(**_AWAITING))
            with (
                mock.patch.object(corpus_runner, "_prepare_cache_root") as prepare,
                mock.patch.object(corpus_runner, "_fetch_via_gh") as fetch,
                mock.patch.object(corpus_runner, "audit_file") as audit_file,
                self.assertRaises(BlindRunRefused),
            ):
                scan_corpus(path, Path(tmp) / "cache")
        prepare.assert_not_called()
        fetch.assert_not_called()
        audit_file.assert_not_called()

    def test_scan_corpus_runs_the_opted_in_blind_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _corpus(**_AWAITING))
            with mock.patch.object(corpus_runner, "_fetch_via_gh", return_value=_SOURCE):
                reports, _summary = scan_corpus(path, Path(tmp) / "cache", blind_run=_NAME)
        self.assertEqual(len(reports), 1)


class TestCli(_ByHand):
    def _main(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_every_suite_subcommand_refuses_with_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = str(Path(tmp) / "cache")
            commands = (
                (["benchmark", str(_write(tmp, _suite(**_AWAITING), "s.json"))], "CUPEL Benchmark: REFUSED"),
                (
                    [
                        "benchmark-manifest",
                        str(_write(tmp, _manifest(**_AWAITING), "m.json")),
                        "--cache-dir",
                        cache,
                    ],
                    "CUPEL Manifest Benchmark: REFUSED",
                ),
                (
                    ["scan-corpus", str(_write(tmp, _corpus(**_AWAITING), "c.json")), "--cache-dir", cache],
                    "CUPEL Corpus Scan: REFUSED",
                ),
            )
            for argv, banner in commands:
                with self.subTest(command=argv[0]):
                    rc, out, err = self._main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn(banner, out)
                    self.assertIn(_NAME, out)
                    self.assertNotIn("Traceback", out + err)
            self.assertFalse(Path(cache).exists())

    def test_json_format_reports_the_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for sub, data in (
                ("benchmark", _suite(**_AWAITING)),
                ("benchmark-manifest", _manifest(**_AWAITING)),
            ):
                with self.subTest(command=sub):
                    rc, out, _ = self._main([sub, str(_write(tmp, data)), "--format", "json"])
                    self.assertEqual(rc, 2)
                    payload = json.loads(out)
                    self.assertEqual((payload["ok"], payload["refused"]), (False, True))
                    self.assertIn(_NAME, payload["error"])

    def _assert_notice(self, err: str) -> None:
        _assert_notice(self, err)

    def test_opted_in_blind_run_runs_and_says_so_on_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _suite(**_AWAITING))
            rc, out, err = self._main(["benchmark", str(path), "--blind-run", _NAME, "--format", "json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["confusion_matrix"]["TP"], 1)
        self._assert_notice(err)

    def test_every_accepted_blind_run_prints_the_notice(self) -> None:
        # Codex c1 H7: benchmark-manifest, the subcommand of the pending external measurement, printed none.
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(corpus_runner, "_fetch_via_gh", return_value=_SOURCE),
        ):
            cache = str(Path(tmp) / "cache")
            manifest = str(_write(tmp, _manifest(**_AWAITING), "m.json"))
            corpus = str(_write(tmp, _corpus(**_AWAITING), "c.json"))
            commands = [
                ["benchmark-manifest", manifest, "--cache-dir", cache, "--blind-run", _NAME, "--format", fmt]
                for fmt in ("text", "json")
            ]
            commands.append(["scan-corpus", corpus, "--cache-dir", cache, "--blind-run", _NAME])
            for argv in commands:
                with self.subTest(argv=argv[0::4]):
                    rc, _, err = self._main(argv)
                    self.assertEqual(rc, 0)
                    self._assert_notice(err)

    def test_a_run_that_fails_midway_still_says_it_was_spent(self) -> None:
        # Codex c2 J7: the 2nd of 2 fetches fails after the 1st case was audited; the exit is 1, not "untouched".
        second = {**_MANIFEST_CASE, "id": "M2", "path": "other.py"}
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, {**_manifest(**_AWAITING), "cases": [_MANIFEST_CASE, second]}, "m.json")
            fetches = [_SOURCE, RuntimeError("network down")]
            with (
                mock.patch.object(corpus_runner, "_fetch_via_gh", side_effect=fetches) as fetch,
                mock.patch.object(corpus_runner, "audit_file", wraps=corpus_runner.audit_file) as audit_file,
            ):
                argv = [
                    "benchmark-manifest",
                    str(path),
                    "--cache-dir",
                    str(Path(tmp) / "c"),
                    "--blind-run",
                    _NAME,
                ]
                rc, _, err = self._main(argv)
        self.assertEqual(rc, 1)
        self.assertEqual(fetch.call_count, 2)
        audit_file.assert_called_once()
        _assert_notice(self, err)

    def test_cli_refuses_the_confirmation_under_automation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {AUTOMATION_ENV_VARS[0]: "1"}):
            path = _write(tmp, _suite(**_AWAITING))
            with mock.patch.object(metrics, "audit_source") as audit_source:
                rc, out, err = self._main(["benchmark", str(path), "--blind-run", _NAME])
        self.assertEqual(rc, 2)
        self.assertIn("automation", out)
        self.assertNotIn("Blind run", err)
        audit_source.assert_not_called()

    def test_null_suite_name_is_refused_by_the_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(metrics, "audit_source") as audit_source:
            path = _write(tmp, _suite(**_AWAITING, suite_name=None))
            rc, out, err = self._main(["benchmark", str(path)])
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED", out)
        self.assertNotIn("Traceback", out + err)
        audit_source.assert_not_called()

    def test_opt_in_on_a_suite_that_does_not_await_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, _suite())
            rc, out, _ = self._main(["benchmark", str(path), "--blind-run", _NAME])
        self.assertEqual(rc, 2)
        self.assertIn("does not await", out)

    def test_suites_that_do_not_await_keep_their_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc, _, err = self._main(["benchmark", str(_write(tmp, _suite()))])
        self.assertEqual(rc, 0)
        self.assertNotIn("Blind run", err)


if __name__ == "__main__":
    unittest.main()
