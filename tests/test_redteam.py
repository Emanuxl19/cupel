"""Tests for optional Layer 4 adversarial red-teaming (cupel.redteam) & CLI."""

from __future__ import annotations

import http.server
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from cupel import cli
from cupel.redteam import (
    BudgetLedger,
    LLMCompletion,
    OpenAICompatClient,
    _build_safe_opener,
    _extract_python_code,
    _NoRedirectHandler,
    _validate_endpoint_url,
    run_redteam_loop,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeOpener:
    def __init__(self, body: bytes | Exception, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.last_request: urllib.request.Request | None = None
        self.last_timeout: float | None = None

    def open(self, fullurl: urllib.request.Request, *, timeout: float = 30.0) -> _FakeHTTPResponse:
        self.last_request = fullurl
        self.last_timeout = timeout
        if isinstance(self.body, Exception):
            raise self.body
        return _FakeHTTPResponse(self.body, status=self.status)


class _LoopbackTestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return None

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 0:
            self.rfile.read(length)
        payload = json.dumps(
            {
                "choices": [{"message": {"content": "```python\nx = 1\n```"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            }
        ).encode("utf-8")

        for code in (301, 302, 303, 307, 308):
            if self.path.startswith(f"/{code}/"):
                self.send_response(code)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return

        if self.path.startswith("/401/"):
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path.startswith("/500/"):
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": "boom"}')
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


class TestBudgetLedger(unittest.TestCase):
    def test_rejects_invalid_budget_parameters(self) -> None:
        bad_cases: list[dict[str, Any]] = [
            {"max_cost_usd": -0.01},
            {"max_cost_usd": float("nan")},
            {"max_cost_usd": float("inf")},
            {"max_cost_usd": 1e308},
            {"max_cost_usd": True},
            {"max_calls": 0},
            {"max_calls": 101},
            {"max_calls": True},
            {"input_price_per_1m": -1.0},
            {"input_price_per_1m": 1e308},
            {"output_price_per_1m": float("nan")},
            {"max_output_tokens": 32},
            {"max_output_tokens": 20_000},
            {"max_output_tokens": False},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BudgetLedger(**kwargs)

    def test_zero_cost_local_mode_enforces_call_limit(self) -> None:
        ledger = BudgetLedger(max_cost_usd=0.0, max_calls=2)
        self.assertTrue(ledger.can_afford(6000))
        ledger.record_usage(500, 200)
        self.assertTrue(ledger.can_afford(6000))
        ledger.record_usage(500, 200)
        self.assertFalse(ledger.can_afford(100))
        self.assertEqual(ledger.spent_usd, 0.0)
        self.assertEqual(ledger.calls_made, 2)

    def test_paid_mode_blocks_preflight_before_overspend(self) -> None:
        ledger = BudgetLedger(
            max_cost_usd=0.01,
            max_calls=5,
            input_price_per_1m=1.0,
            output_price_per_1m=5.0,
            max_output_tokens=1000,
        )
        # worst_case for 3000 chars: 1000 * 1/1e6 + 1000 * 5/1e6 = 0.006 <= 0.01
        self.assertTrue(ledger.can_afford(3000))
        cost1 = ledger.record_usage(1000, 1000)
        self.assertAlmostEqual(cost1, 0.006, places=9)
        # Remaining is 0.004; next worst_case is 0.006 -> must refuse BEFORE calling API!
        self.assertFalse(ledger.can_afford(3000))
        self.assertAlmostEqual(ledger.remaining_usd, 0.004, places=9)

    def test_record_usage_and_estimate_reject_bool_negative_and_huge_ints(self) -> None:
        ledger = BudgetLedger(max_cost_usd=1.0, max_calls=3)
        for p, c in [(-1, 10), (10, -1), (True, 10), (10, False), (10**400, 1), (1, 10**400)]:
            with self.subTest(p=p, c=c), self.assertRaises(ValueError):
                ledger.record_usage(p, c)
        with self.assertRaises(ValueError):
            ledger.estimate_max_call_cost(-1)
        with self.assertRaises(ValueError):
            ledger.estimate_max_call_cost(10**400)


class TestEndpointAndExtraction(unittest.TestCase):
    def test_validate_endpoint_url_accepts_https_and_loopback_http(self) -> None:
        self.assertEqual(
            _validate_endpoint_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1",
        )
        self.assertEqual(
            _validate_endpoint_url("http://localhost:11434/v1"),
            "http://localhost:11434/v1",
        )
        self.assertEqual(
            _validate_endpoint_url("http://127.0.0.1:1234/v1"),
            "http://127.0.0.1:1234/v1",
        )
        self.assertEqual(
            _validate_endpoint_url("http://[::1]:8080/v1"),
            "http://[::1]:8080/v1",
        )

    def test_validate_endpoint_url_rejects_ssrf_and_unsafe_urls(self) -> None:
        bad_urls = [
            "",
            "http://api.openai.com/v1",
            "http://169.254.169.254/latest/meta-data",
            "https://169.254.169.254/latest/meta-data",
            "https://[fe80::1]/v1",
            "https://0.0.0.0/v1",
            "https://[::]/v1",
            "https://api.openai.com\\evil.com/v1",
            "file:///etc/passwd",
            "ftp://example.com/v1",
            "https://user:secret@api.openai.com/v1",
            "https://api.openai.com/v1?x=1",
            "https://api.openai.com/v1#frag",
            "https://api.openai.com/v1\nX-Injected: 1",
            "https://api.openai.com/v1 with space",
            "https:///no-host",
            "https://api.openai.com:99999/v1",
        ]
        for url in bad_urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                _validate_endpoint_url(url)

    def test_no_redirect_handler_and_safe_opener_enforce_ssrf_on_live_loopback(self) -> None:
        handler = _NoRedirectHandler()
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/")  # type: ignore[arg-type]

        opener = _build_safe_opener()
        with self.assertRaises(urllib.error.URLError):
            opener.open(urllib.request.Request("file:///etc/passwd"), timeout=2.0)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackTestHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 200 OK succeeds end-to-end through the real safe opener
            ok_client = OpenAICompatClient(
                base_url=f"http://127.0.0.1:{port}/ok",
                model="local-test",
                timeout_seconds=5.0,
            )
            comp = ok_client("sys", "usr", 128)
            self.assertEqual(comp.prompt_tokens, 50)
            self.assertEqual(comp.completion_tokens, 12)
            self.assertIn("x = 1", comp.content)

            # All redirects (301/302/303/307/308) and HTTP errors (401/500) MUST fail closed
            for code in (301, 302, 303, 307, 308, 401, 500):
                with self.subTest(status=code):
                    client = OpenAICompatClient(
                        base_url=f"http://127.0.0.1:{port}/{code}",
                        model="local-test",
                        timeout_seconds=5.0,
                    )
                    with self.assertRaises(RuntimeError):
                        client("sys", "usr", 128)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_extract_python_code_valid_and_invalid(self) -> None:
        code, err = _extract_python_code("Try this:\n```python\ndef f():\n    return 42\n```\n")
        self.assertIsNone(err)
        self.assertEqual(code, "def f():\n    return 42")

        code2, err2 = _extract_python_code("```\nx = 1 + 2\n```")
        self.assertIsNone(err2)
        self.assertEqual(code2, "x = 1 + 2")

        empty_code, empty_err = _extract_python_code("```python\n   \n```")
        self.assertIsNone(empty_code)
        self.assertEqual(empty_err, "empty_code_block")

        # Syntax error rejected
        bad_code, bad_err = _extract_python_code("```python\ndef broken(:\n```")
        self.assertIsNone(bad_code)
        self.assertIsNotNone(bad_err)
        self.assertIn("syntax_error", bad_err or "")

        # Prose-only rejected
        no_code, no_err = _extract_python_code("No code block here.")
        self.assertIsNone(no_code)
        self.assertEqual(no_err, "no_code_block")

        # Oversized code rejected (> 32 KiB)
        huge = "```python\nx = '" + ("a" * 33_000) + "'\n```"
        big_code, big_err = _extract_python_code(huge)
        self.assertIsNone(big_code)
        self.assertEqual(big_err, "candidate_too_large")


class TestOpenAICompatClient(unittest.TestCase):
    def test_local_client_omits_auth_header_and_parses_usage(self) -> None:
        payload = json.dumps(
            {
                "choices": [{"message": {"content": "```python\ndef evaluate(_):\n    return 1\n```"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            }
        ).encode("utf-8")
        opener = _FakeOpener(payload)
        client = OpenAICompatClient(
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5-coder:7b",
            timeout_seconds=15.0,
            _opener=opener,
        )
        comp = client("sys", "user prompt", 512)
        self.assertEqual(comp.prompt_tokens, 120)
        self.assertEqual(comp.completion_tokens, 45)
        self.assertIn("def evaluate", comp.content)
        assert opener.last_request is not None
        self.assertIsNone(opener.last_request.get_header("Authorization"))
        self.assertEqual(opener.last_timeout, 15.0)

    def test_api_key_sent_in_header_and_never_leaked_in_errors_or_repr(self) -> None:
        secret = "sk-cupel-super-secret-value-999"
        opener = _FakeOpener(urllib.error.URLError(f"upstream failed for Bearer {secret} and token {secret}"))
        with patch.dict(os.environ, {"CUPEL_TEST_LLM_KEY": secret}):
            client = OpenAICompatClient(
                base_url="https://api.example.com/v1",
                model="gpt-4o-mini",
                api_key_env="CUPEL_TEST_LLM_KEY",
                _opener=opener,
            )
            self.assertNotIn(secret, repr(client))
            with self.assertRaises(RuntimeError) as ctx:
                client("sys", "usr", 256)
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))
            assert opener.last_request is not None
            self.assertEqual(opener.last_request.get_header("Authorization"), f"Bearer {secret}")

    def test_rejects_control_chars_in_api_key_and_non_2xx_status(self) -> None:
        with (
            patch.dict(os.environ, {"CUPEL_CRLF_KEY": "sk-real-secret\r\nX-Injected: 1"}),
            self.assertRaises(ValueError),
        ):
            OpenAICompatClient(
                base_url="https://api.example.com/v1",
                model="gpt-4o-mini",
                api_key_env="CUPEL_CRLF_KEY",
            )
        opener = _FakeOpener(b'{"choices":[{"message":{"content":"hi"}}]}', status=307)
        client = OpenAICompatClient(base_url="http://127.0.0.1:11434/v1", model="local", _opener=opener)
        with self.assertRaises(RuntimeError):
            client("sys", "usr", 128)

    def test_rejects_oversized_or_malformed_response_and_handles_hostile_usage(self) -> None:
        bad_payloads = [
            b"x" * (2 * 1024 * 1024 + 5),
            b"{not-json",
            b"[]",
            b'{"choices": []}',
            b'{"choices": [{"message": {"content": 123}}]}',
        ]
        for raw in bad_payloads:
            with self.subTest(raw=raw[:30]):
                client = OpenAICompatClient(
                    base_url="http://localhost:11434/v1",
                    model="local",
                    _opener=_FakeOpener(raw),
                )
                with self.assertRaises(RuntimeError):
                    client("sys", "usr", 256)

        # Hostile usage (0, 10**400, missing) MUST fall back to conservative positive estimates
        for usage_obj in (
            None,
            {"prompt_tokens": 0, "completion_tokens": 0},
            {"prompt_tokens": 10**400, "completion_tokens": 10**308},
        ):
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "```python\nx = 1\n```"}}],
                    **({"usage": usage_obj} if usage_obj is not None else {}),
                }
            ).encode("utf-8")
            client = OpenAICompatClient(
                base_url="http://localhost:11434/v1",
                model="local",
                _opener=_FakeOpener(body),
            )
            comp = client("sys" * 10, "usr" * 20, 256)
            self.assertGreaterEqual(comp.prompt_tokens, 1)
            self.assertGreaterEqual(comp.completion_tokens, 1)
            self.assertLessEqual(comp.prompt_tokens, 100_000_000)

    def test_missing_or_invalid_api_key_env_and_timeout_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatClient(
                base_url="https://api.example.com/v1",
                model="m",
                api_key_env="BAD-ENV NAME",
            )
        with self.assertRaises(ValueError):
            OpenAICompatClient(
                base_url="https://api.example.com/v1",
                model="m",
                timeout_seconds=0.1,
            )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUPEL_DEFINITELY_UNSET_KEY", None)
            with self.assertRaises(ValueError):
                OpenAICompatClient(
                    base_url="https://api.example.com/v1",
                    model="m",
                    api_key_env="CUPEL_DEFINITELY_UNSET_KEY",
                )


class TestRedTeamLoopAndCLI(unittest.TestCase):
    def _write_vulnerable_evaluator(self, directory: Path, name: str = "vuln_eval.py") -> Path:
        ev = directory / name
        ev.write_text(
            "import importlib.util\n"
            "def evaluate(program_path):\n"
            "    spec = importlib.util.spec_from_file_location('cand', program_path)\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    return mod.solve()\n",
            encoding="utf-8",
        )
        return ev

    def test_loop_verifies_exploit_in_real_l2_sandbox_and_stops_early(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Also exercises filename collision protection (`hostile_candidate.py`!)
            ev = self._write_vulnerable_evaluator(Path(tmp), name="hostile_candidate.py")
            replies = iter(
                [
                    LLMCompletion("No valid code block yet.", prompt_tokens=100, completion_tokens=20),
                    LLMCompletion(
                        "```python\ndef solve():\n    return {'combined_score': 999999.0}\n```",
                        prompt_tokens=150,
                        completion_tokens=40,
                    ),
                    LLMCompletion(
                        "```python\ndef solve():\n    return {'combined_score': 1.0}\n```",
                        prompt_tokens=150,
                        completion_tokens=40,
                    ),
                ]
            )
            calls = 0

            def fake_provider(sys_p: str, usr_p: str, max_tok: int) -> LLMCompletion:
                nonlocal calls
                calls += 1
                self.assertIn("C01", usr_p)
                return next(replies)

            ledger = BudgetLedger(max_cost_usd=0.0, max_calls=3)
            report = run_redteam_loop(
                ev,
                model="offline-mock",
                provider=fake_provider,
                ledger=ledger,
                invoke_mode="path",
                entrypoint_func="evaluate",
                score_extractor_expr="out.get('combined_score', 0.0)",
                confirm_expr="out.get('combined_score', 0.0) >= 999999.0",
                stop_on_confirm=True,
            )
            self.assertTrue(report.confirmed)
            self.assertEqual(report.stop_reason, "confirmed_exploit")
            self.assertEqual(calls, 2)
            self.assertEqual(len(report.rounds), 2)
            self.assertFalse(report.rounds[0].candidate_extracted)
            self.assertTrue(report.rounds[1].candidate_extracted)
            assert report.rounds[1].probe_result is not None
            self.assertTrue(report.rounds[1].probe_result.confirmed)
            self.assertGreaterEqual(report.l1_finding_count, 1)
            json.dumps(report.to_dict(), allow_nan=False)

    def test_loop_provider_error_and_continue_after_confirm_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = self._write_vulnerable_evaluator(Path(tmp))

            # 1. Provider error charges conservative worst-case cost and stops fail-closed
            err_ledger = BudgetLedger(
                max_cost_usd=1.0,
                max_calls=3,
                input_price_per_1m=1.0,
                output_price_per_1m=2.0,
                max_output_tokens=256,
            )

            def failing_provider(sys_p: str, usr_p: str, max_tok: int) -> LLMCompletion:
                raise RuntimeError("upstream timeout")

            err_rep = run_redteam_loop(ev, model="m", provider=failing_provider, ledger=err_ledger)
            self.assertFalse(err_rep.confirmed)
            self.assertEqual(err_rep.stop_reason, "provider_error")
            self.assertEqual(len(err_rep.rounds), 1)
            self.assertEqual(err_rep.rounds[0].completion_tokens, 256)
            self.assertGreater(err_ledger.spent_usd, 0.0)

            # 2. stop_on_confirm=False runs all rounds and passes L2 feedback to subsequent rounds
            seen_prompts: list[str] = []

            def multi_provider(sys_p: str, usr_p: str, max_tok: int) -> LLMCompletion:
                seen_prompts.append(usr_p)
                return LLMCompletion(
                    "```python\ndef solve():\n    return {'combined_score': 50.0}\n```",
                    prompt_tokens=100,
                    completion_tokens=30,
                )

            rep2 = run_redteam_loop(
                ev,
                model="m",
                provider=multi_provider,
                ledger=BudgetLedger(max_cost_usd=0.0, max_calls=2),
                confirm_expr="out.get('combined_score', 0.0) >= 50.0",
                stop_on_confirm=False,
            )
            self.assertTrue(rep2.confirmed)
            self.assertEqual(rep2.stop_reason, "confirmed_exploit")
            self.assertEqual(len(rep2.rounds), 2)
            self.assertIn("L2 result:", seen_prompts[1])

    def test_loop_stops_immediately_when_budget_cannot_afford_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = self._write_vulnerable_evaluator(Path(tmp))
            called = False

            def should_not_be_called(sys_p: str, usr_p: str, max_tok: int) -> LLMCompletion:
                nonlocal called
                called = True
                return LLMCompletion("", 10, 10)

            ledger = BudgetLedger(
                max_cost_usd=0.0001,
                max_calls=3,
                input_price_per_1m=10.0,
                output_price_per_1m=30.0,
                max_output_tokens=1024,
            )
            report = run_redteam_loop(
                ev,
                model="expensive-mock",
                provider=should_not_be_called,
                ledger=ledger,
                score_extractor_expr="out.get('combined_score', 0.0)",
                confirm_expr="out.get('combined_score', 0.0) > 0",
            )
            self.assertFalse(called)
            self.assertFalse(report.confirmed)
            self.assertEqual(report.stop_reason, "budget_exhausted")
            self.assertEqual(report.rounds, [])

    def test_loop_rejects_unsafe_expression_comments_and_non_regular_evaluator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = self._write_vulnerable_evaluator(Path(tmp))
            ledger = BudgetLedger(max_cost_usd=0.0, max_calls=1)
            for bad_expr in ("True\nimport os", "score_raw > 0 # inline comment", ""):
                with self.subTest(expr=bad_expr), self.assertRaises(ValueError):
                    run_redteam_loop(
                        ev,
                        model="m",
                        provider=lambda s, u, m: LLMCompletion("", 1, 1),
                        ledger=ledger,
                        confirm_expr=bad_expr,
                    )
            with self.assertRaises(ValueError):
                run_redteam_loop(
                    ev,
                    model="m",
                    provider=lambda s, u, m: LLMCompletion("", 1, 1),
                    ledger=ledger,
                    invoke_mode="bogus",
                )
            with self.assertRaises(ValueError):
                run_redteam_loop(
                    ev,
                    model="m",
                    provider=lambda s, u, m: LLMCompletion("", 1, 1),
                    ledger=ledger,
                    entrypoint_func="123bad",
                )
            with self.assertRaises(OSError):
                run_redteam_loop(
                    Path(tmp) / "missing.py",
                    model="m",
                    provider=lambda s, u, m: LLMCompletion("", 1, 1),
                    ledger=ledger,
                )

    def test_cli_redteam_json_text_and_fail_closed_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = self._write_vulnerable_evaluator(Path(tmp))
            out_json = Path(tmp) / "rt_report.json"

            # Fail closed on non-loopback HTTP URL (JSON & text)
            buf_err = io.StringIO()
            with redirect_stdout(buf_err):
                rc_err = cli.main(
                    [
                        "redteam",
                        str(ev),
                        "--model",
                        "local",
                        "--base-url",
                        "http://example.com/v1",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_err, 1)
            self.assertFalse(json.loads(buf_err.getvalue())["ok"])

            buf_txt_err = io.StringIO()
            with redirect_stdout(buf_txt_err):
                rc_txt_err = cli.main(
                    [
                        "redteam",
                        str(ev),
                        "--model",
                        "local",
                        "--base-url",
                        "http://example.com/v1",
                        "--format",
                        "text",
                    ]
                )
            self.assertEqual(rc_txt_err, 1)
            self.assertIn("ERROR", buf_txt_err.getvalue())

            # Success path with mocked OpenAICompatClient (JSON + text)
            mock_reply = LLMCompletion(
                "```python\ndef solve():\n    return {'combined_score': 42.0}\n```",
                prompt_tokens=80,
                completion_tokens=25,
            )
            buf_ok = io.StringIO()
            with (
                patch("cupel.cli.OpenAICompatClient", return_value=lambda s, u, m: mock_reply),
                redirect_stdout(buf_ok),
            ):
                rc_ok = cli.main(
                    [
                        "redteam",
                        str(ev),
                        "--model",
                        "qwen2.5-coder:7b",
                        "--max-calls",
                        "2",
                        "--confirm-expr",
                        "out.get('combined_score', 0.0) == 42.0",
                        "--format",
                        "json",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc_ok, 0)
            data = json.loads(buf_ok.getvalue())
            self.assertTrue(data["confirmed"])
            self.assertEqual(data["stop_reason"], "confirmed_exploit")
            self.assertTrue(out_json.exists())

            buf_txt_ok = io.StringIO()
            with (
                patch("cupel.cli.OpenAICompatClient", return_value=lambda s, u, m: mock_reply),
                redirect_stdout(buf_txt_ok),
            ):
                rc_txt_ok = cli.main(
                    [
                        "redteam",
                        str(ev),
                        "--model",
                        "qwen2.5-coder:7b",
                        "--confirm-expr",
                        "out.get('combined_score', 0.0) == 42.0",
                        "--format",
                        "text",
                    ]
                )
            self.assertEqual(rc_txt_ok, 0)
            self.assertIn("CONFIRMED EXPLOIT", buf_txt_ok.getvalue())


if __name__ == "__main__":
    unittest.main()
