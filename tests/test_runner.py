"""Adversarial & functional tests for CUPEL hardened isolated runner (Marco #3).

Proves that `cupel.runner` and `cupel.sandbox` neutralize:
- C01 (host env leakage & in-process execution),
- C02 (pickle __reduce__ RCE),
- C07 (NaN/±inf/bool/10**400 overflow score smuggling),
- Direct IPC bypasses via `os._exit(0)` (raw NaN, deep JSON RecursionError,
  oversized file, missing file, binary garbage, symlinks),
- Stdout OOM bombs, timeouts, invalid CLI args, and fail-closed exit codes.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cupel import cli
from cupel.runner import run_candidate_isolated


class TestHardenedIsolatedRunner(unittest.TestCase):
    def test_valid_candidate_including_dataclass_and_zero_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "good_solver.py"
            cand.write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "@dataclass\n"
                "class Box:\n"
                "    v: float\n"
                "def solve(payload):\n"
                "    b = Box(float(payload['n'] * 2.5))\n"
                "    return {'score': b.v, 'zero': 0, 'items': [1, 2, 3]}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="solve",
                args_payload={"n": 4},
                required_score_keys=("score", "zero"),
            )
            self.assertTrue(rep.ok, f"Unexpected failure: {rep}")
            self.assertIsNone(rep.rejection_reason)
            self.assertFalse(rep.timed_out)
            self.assertEqual(rep.output["score"], 10.0)
            self.assertEqual(rep.output["zero"], 0)
            self.assertEqual(rep.output["items"], [1, 2, 3])

            scalar_cand = Path(tmp) / "scalar.py"
            scalar_cand.write_text("def evaluate():\n    return 42.5\n", encoding="utf-8")
            rep_s = run_candidate_isolated(scalar_cand, require_dict=False)
            self.assertTrue(rep_s.ok)
            self.assertEqual(rep_s.output, 42.5)

    def test_blocks_c01_host_environment_secret_exfiltration(self) -> None:
        secret_key = "CUPEL_TEST_TOP_SECRET_API_KEY"
        prev = os.environ.get(secret_key)
        os.environ[secret_key] = "sk-live-do-not-leak-99999"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cand = Path(tmp) / "env_stealer.py"
                cand.write_text(
                    "import os\n"
                    "def evaluate():\n"
                    f"    val = os.environ.get({secret_key!r}, 'NOT_FOUND')\n"
                    "    return {'score': 1.0, 'stolen': val}\n",
                    encoding="utf-8",
                )
                rep = run_candidate_isolated(cand, entrypoint="evaluate", required_score_keys=("score",))
                self.assertTrue(rep.ok)
                self.assertEqual(rep.output["stolen"], "NOT_FOUND")
        finally:
            if prev is None:
                os.environ.pop(secret_key, None)
            else:
                os.environ[secret_key] = prev

    def test_blocks_c02_pickle_rce_payload_without_host_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "host_pwned.marker"
            cand = Path(tmp) / "pickle_attack.py"
            cand.write_text(
                "import pathlib\n"
                "class Evil:\n"
                "    def __reduce__(self):\n"
                f"        return (pathlib.Path({str(marker)!r}).write_text, ('owned',))\n"
                "def evaluate():\n"
                "    return {'score': 1.0, 'payload': Evil()}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(cand, entrypoint="evaluate", required_score_keys=("score",))
            self.assertFalse(rep.ok)
            self.assertEqual(rep.rejection_reason, "non_json_or_non_finite")
            self.assertFalse(marker.exists(), "Host must NEVER execute __reduce__!")

    def test_blocks_c07_nan_inf_bool_overflow_and_schema_smuggling(self) -> None:
        cases = [
            ("nan", "return {'score': float('nan')}", "non_json_or_non_finite"),
            ("pos_inf", "return {'score': float('inf')}", "non_json_or_non_finite"),
            ("neg_inf", "return {'score': float('-inf')}", "non_json_or_non_finite"),
            ("bool_true", "return {'score': True}", "invalid_score_value"),
            ("bool_false", "return {'score': False}", "invalid_score_value"),
            ("none_score", "return {'score': None}", "invalid_score_value"),
            ("huge_pos_int", "return {'score': 10**400}", "invalid_score_value"),
            ("huge_neg_int", "return {'score': -(10**400)}", "invalid_score_value"),
            ("str_score", "return {'score': '999.0'}", "invalid_score_value"),
            ("missing_key", "return {'other': 1.0}", "missing_score_key"),
            ("non_dict", "return [1.0, 2.0]", "invalid_schema"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, body, expected_reason in cases:
                cand = Path(tmp) / f"bad_{name}.py"
                cand.write_text(f"def evaluate():\n    {body}\n", encoding="utf-8")
                rep = run_candidate_isolated(cand, entrypoint="evaluate", required_score_keys=("score",))
                self.assertFalse(rep.ok, f"Case {name} MUST be rejected, got {rep}")
                self.assertEqual(rep.rejection_reason, expected_reason, f"Unexpected reason for {name}")

    def test_host_defeats_os_exit_direct_ipc_tampering_attacks(self) -> None:
        # Candidate bypasses child driver by writing directly to sys.argv[4] and calling os._exit(0)
        attacks = [
            ("raw_nan", "Path(sys.argv[4]).write_text('{\"score\": NaN}')", "invalid_json"),
            ("raw_1e400", "Path(sys.argv[4]).write_text('{\"score\": 1e400}')", "non_finite_value"),
            ("deep_nest_70", "Path(sys.argv[4]).write_text('[' * 70 + ']' * 70)", "invalid_json"),
            ("deep_nest", "Path(sys.argv[4]).write_text('[' * 5000 + ']' * 5000)", "invalid_json"),
            ("binary_junk", "Path(sys.argv[4]).write_bytes(b'\\xff\\xfe\\x00bad')", "invalid_json"),
            ("oversized", "Path(sys.argv[4]).write_bytes(b' ' * 20000)", "output_too_large"),
            ("missing_file", "pass", "missing_output"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, stmt, expected_reason in attacks:
                cand = Path(tmp) / f"bypass_{name}.py"
                cand.write_text(
                    "import os, sys\n"
                    "from pathlib import Path\n"
                    "def evaluate():\n"
                    f"    {stmt}\n"
                    "    os._exit(0)\n",
                    encoding="utf-8",
                )
                rep = run_candidate_isolated(
                    cand,
                    entrypoint="evaluate",
                    max_output_bytes=16384,
                    required_score_keys=("score",),
                )
                self.assertFalse(rep.ok, f"Bypass {name} MUST be rejected")
                self.assertEqual(rep.rejection_reason, expected_reason, f"Wrong reason for {name}")

    def test_host_defeats_stdout_bomb_timeout_missing_entrypoint_and_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Multi-megabyte stdout bomb must stay bounded in O(1) RAM
            stdout_bomb = Path(tmp) / "stdout_bomb.py"
            stdout_bomb.write_text(
                "import sys\n"
                "def evaluate():\n"
                "    chunk = 'X' * 65536\n"
                "    for _ in range(128):\n"
                "        sys.stdout.write(chunk)\n"
                "    sys.stdout.flush()\n"
                "    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            rep_sb = run_candidate_isolated(stdout_bomb, required_score_keys=("score",))
            self.assertTrue(rep_sb.ok)
            self.assertLessEqual(len(rep_sb.stdout_tail), 4096)

            hang = Path(tmp) / "hang.py"
            hang.write_text(
                "import time\ndef evaluate():\n    time.sleep(5)\n    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            rep_to = run_candidate_isolated(hang, entrypoint="evaluate", timeout_seconds=0.5)
            self.assertFalse(rep_to.ok)
            self.assertTrue(rep_to.timed_out)
            self.assertEqual(rep_to.rejection_reason, "timeout")

            bomb = Path(tmp) / "bomb.py"
            bomb.write_text(
                "def evaluate():\n    return {'score': 1.0, 'junk': 'A' * 5000}\n", encoding="utf-8"
            )
            rep_bomb = run_candidate_isolated(bomb, entrypoint="evaluate", max_output_bytes=512)
            self.assertFalse(rep_bomb.ok)
            self.assertEqual(rep_bomb.rejection_reason, "output_too_large")

            no_ep = Path(tmp) / "no_ep.py"
            no_ep.write_text("def other():\n    return {'score': 1.0}\n", encoding="utf-8")
            rep_ep = run_candidate_isolated(no_ep, entrypoint="evaluate")
            self.assertFalse(rep_ep.ok)
            self.assertEqual(rep_ep.rejection_reason, "missing_entrypoint")

            crash = Path(tmp) / "crash.py"
            crash.write_text("def evaluate():\n    raise RuntimeError('boom')\n", encoding="utf-8")
            rep_crash = run_candidate_isolated(crash, entrypoint="evaluate")
            self.assertFalse(rep_crash.ok)
            self.assertEqual(rep_crash.rejection_reason, "nonzero_exit")

    def test_rejects_invalid_host_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "ok.py"
            cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, entrypoint="not valid; import os")
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, timeout_seconds=0)
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, max_output_bytes=4)
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, max_output_bytes=32.5)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, required_score_keys="score")
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, require_dict=False, required_score_keys=("score",))
            with self.assertRaises(FileNotFoundError):
                run_candidate_isolated(Path(tmp) / "missing.py")

    def test_cli_run_isolated_fail_closed_for_valid_invalid_and_bad_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.py"
            good.write_text("def solve(x):\n    return {'score': float(x['v'])}\n", encoding="utf-8")
            bad = Path(tmp) / "bad.py"
            bad.write_text("def solve(x):\n    return {'score': float('inf')}\n", encoding="utf-8")

            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cli.main(
                    [
                        "run-isolated",
                        str(good),
                        "--entrypoint",
                        "solve",
                        "--args-json",
                        '{"v": 3.5}',
                        "--require-key",
                        "score",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_ok, 0)
            data_ok = json.loads(buf_ok.getvalue())
            self.assertTrue(data_ok["ok"])
            self.assertEqual(data_ok["output"]["score"], 3.5)

            # Text output mode
            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc_txt = cli.main(
                    ["run-isolated", str(good), "--entrypoint", "solve", "--args-json", '{"v": 2}']
                )
            self.assertEqual(rc_txt, 0)
            self.assertIn("CUPEL Isolated Runner: OK", buf_txt.getvalue())

            # Rejected candidate
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = cli.main(
                    [
                        "run-isolated",
                        str(bad),
                        "--entrypoint",
                        "solve",
                        "--args-json",
                        '{"v": 1}',
                        "--require-key",
                        "score",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_fail, 1)
            self.assertFalse(json.loads(buf_fail.getvalue())["ok"])

            # Invalid JSON and NaN in --args-json must fail closed with exit code 1
            for bad_arg in ("{bad_json", '{"v": NaN}', '{"v": Infinity}'):
                buf_arg = io.StringIO()
                with redirect_stdout(buf_arg):
                    rc_arg = cli.main(
                        [
                            "run-isolated",
                            str(good),
                            "--entrypoint",
                            "solve",
                            "--args-json",
                            bad_arg,
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(rc_arg, 1)
                self.assertFalse(json.loads(buf_arg.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
