"""Tests for P0 OS-level container sandbox, threat model invariants, and cupel-guard packaging."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cupel import cli
from cupel.pipeline import check_runner_spec_policy, evaluate_candidate, make_openevolve_evaluator
from cupel.runner import run_candidate_isolated
from cupel.sandbox import (
    SandboxUnavailableError,
    build_container_command,
    resolve_container_runtime,
    run_isolated_python_container,
)
from cupel.spec_loader import ProblemSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"


def _make_spec(*, sandbox_mode: str = "container", memory_mb: int = 256) -> ProblemSpec:
    return ProblemSpec(
        schema_version="0.1",
        problem_id="p0-test",
        domain="geometry.packing",
        summary="Container policy test spec",
        language="python",
        entrypoint="solve",
        objective="maximize",
        primary_metric="sum_radii",
        sandbox_mode=sandbox_mode,
        network="none",
        env_allowlist=(),
        timeout_seconds=10.0,
        memory_mb=memory_mb,
        ipc="json",
        certification_required=False,
        exact_tolerance=0.0,
    )


class TestContainerSandboxUnit(unittest.TestCase):
    def test_build_container_command_enforces_all_os_hardening_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            out_dir.mkdir()

            cmd = build_container_command(
                runtime="docker",
                image="python:3.13-slim",
                container_name="cupel-run-deadbeef01",
                in_dir=in_dir,
                out_dir=out_dir,
                script_name="_cupel_driver.py",
                script_args=("arg1", "arg2"),
                memory_mb=256,
                pids_limit=64,
                cpus=1.0,
                tmpfs_mb=64,
            )
            self.assertEqual(cmd[:5], ["docker", "run", "--rm", "--name", "cupel-run-deadbeef01"])
            self.assertIn("--network=none", cmd)
            self.assertIn("--read-only", cmd)
            self.assertIn("--cap-drop=ALL", cmd)
            self.assertIn("--security-opt=no-new-privileges:true", cmd)
            self.assertIn("--pids-limit=64", cmd)
            self.assertIn("--memory=256m", cmd)
            self.assertIn("--memory-swap=256m", cmd)
            self.assertIn("--cpus=1.00", cmd)
            self.assertIn("--user=65534:65534", cmd)
            self.assertIn("--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m", cmd)
            self.assertIn("--workdir=/tmp", cmd)
            self.assertTrue(
                any(arg.startswith("type=bind,") and "target=/cupel_in,readonly" in arg for arg in cmd)
            )
            self.assertTrue(any(arg.startswith("type=bind,") and "target=/cupel_out" in arg for arg in cmd))
            self.assertEqual(
                cmd[-6:],
                ["python:3.13-slim", "python3", "-I", "/cupel_in/_cupel_driver.py", "arg1", "arg2"],
            )

    def test_build_container_command_rejects_unsafe_parameters_and_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            out_dir.mkdir()

            bad_kwargs_list: list[dict[str, object]] = [
                {"runtime": "runc"},
                {"image": "-evil"},
                {"image": "python:3.13;rm -rf /"},
                {"image": "python..evil"},
                {"container_name": "../bad"},
                {"memory_mb": 16},
                {"memory_mb": True},
                {"pids_limit": 2},
                {"pids_limit": 99999},
                {"cpus": 0.0},
                {"cpus": float("nan")},
                {"tmpfs_mb": 1},
                {"script_name": "../escape.py"},
            ]
            for override in bad_kwargs_list:
                kwargs: dict[str, object] = {
                    "runtime": "docker",
                    "image": "python:3.13-slim",
                    "container_name": "cupel-run-abcd1234",
                    "in_dir": in_dir,
                    "out_dir": out_dir,
                    "script_name": "_cupel_driver.py",
                }
                kwargs.update(override)
                with self.subTest(override=override), self.assertRaises(ValueError):
                    build_container_command(**kwargs)  # type: ignore[arg-type]

            comma_dir = Path(tmp) / "bad,comma"
            comma_dir.mkdir()
            with self.assertRaises(ValueError):
                build_container_command(
                    runtime="docker",
                    image="python:3.13-slim",
                    container_name="cupel-run-abcd1234",
                    in_dir=comma_dir,
                    out_dir=out_dir,
                    script_name="_cupel_driver.py",
                )

            with (
                patch.object(Path, "resolve", return_value=Path('/tmp/bad"quote')),
                self.assertRaises(ValueError),
            ):
                build_container_command(
                    runtime="docker",
                    image="python:3.13-slim",
                    container_name="cupel-run-abcd1234",
                    in_dir=in_dir,
                    out_dir=out_dir,
                    script_name="_cupel_driver.py",
                )

    def test_container_mode_fails_closed_when_runtime_unavailable_or_spawn_oserror(self) -> None:
        with patch("cupel.sandbox.shutil.which", return_value=None):
            with self.assertRaises(SandboxUnavailableError):
                resolve_container_runtime()

            # Invalid options MUST fail eagerly BEFORE runtime lookup
            with self.assertRaises(ValueError):
                run_isolated_python_container(
                    "_cupel_driver.py",
                    in_dir=Path("."),
                    out_dir=Path("."),
                    image="-evil",
                )

            with tempfile.TemporaryDirectory() as tmp:
                cand = Path(tmp) / "cand.py"
                cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")

                rep = run_candidate_isolated(cand, sandbox_mode="container")
                self.assertFalse(rep.ok)
                self.assertEqual(rep.sandbox_mode, "container")
                self.assertIsNotNone(rep.rejection_reason)
                assert rep.rejection_reason is not None
                self.assertTrue(rep.rejection_reason.startswith("sandbox_unavailable:"))

        # Broken runtime binary raising OSError on Popen must also fail closed as SandboxUnavailableError
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand.py"
            cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")
            with (
                patch("cupel.sandbox.shutil.which", return_value="/usr/bin/docker"),
                patch("cupel.sandbox.subprocess.Popen", side_effect=PermissionError("denied")),
            ):
                rep_err = run_candidate_isolated(cand, sandbox_mode="container")
            self.assertFalse(rep_err.ok)
            assert rep_err.rejection_reason is not None
            self.assertTrue(rep_err.rejection_reason.startswith("sandbox_unavailable:"))

    def test_container_timeout_and_interrupt_force_container_removal(self) -> None:
        class _HangingProc:
            def __init__(self, exc: BaseException) -> None:
                self.pid = 99999
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(b"")
                self._exc = exc

            def poll(self) -> int | None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                raise self._exc

            def kill(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            rm_calls: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
                rm_calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0)

            with (
                patch("cupel.sandbox.shutil.which", return_value="/usr/bin/docker"),
                patch(
                    "cupel.sandbox.subprocess.Popen",
                    return_value=_HangingProc(subprocess.TimeoutExpired(cmd="docker", timeout=0.5)),
                ),
                patch("cupel.sandbox.subprocess.run", side_effect=fake_run),
            ):
                res = run_isolated_python_container(
                    "_cupel_driver.py",
                    in_dir=in_dir,
                    out_dir=out_dir,
                    timeout_seconds=0.5,
                )
            self.assertTrue(res.timed_out)
            self.assertEqual(res.returncode, -1)
            self.assertTrue(
                any(
                    len(c) >= 4 and c[1] == "rm" and c[2] == "-f" and c[3].startswith("cupel-run-")
                    for c in rm_calls
                )
            )

            # KeyboardInterrupt must also force container cleanup before re-raising
            rm_calls.clear()
            with (
                patch("cupel.sandbox.shutil.which", return_value="/usr/bin/docker"),
                patch(
                    "cupel.sandbox.subprocess.Popen",
                    return_value=_HangingProc(KeyboardInterrupt()),
                ),
                patch("cupel.sandbox.subprocess.run", side_effect=fake_run),
                self.assertRaises(KeyboardInterrupt),
            ):
                run_isolated_python_container(
                    "_cupel_driver.py",
                    in_dir=in_dir,
                    out_dir=out_dir,
                    timeout_seconds=0.5,
                )
            self.assertTrue(
                any(
                    len(c) >= 4 and c[1] == "rm" and c[2] == "-f" and c[3].startswith("cupel-run-")
                    for c in rm_calls
                )
            )

    def test_pipeline_policy_memory_bounds_eager_validation_and_symlink_rejection(self) -> None:
        container_spec = _make_spec(sandbox_mode="container", memory_mb=256)
        self.assertIsNone(check_runner_spec_policy(container_spec))
        self.assertIsNone(check_runner_spec_policy(container_spec, sandbox_mode="container", memory_mb=128))
        downgrade_err = check_runner_spec_policy(container_spec, sandbox_mode="subprocess")
        self.assertIsNotNone(downgrade_err)
        self.assertIn("downgrade", downgrade_err or "")

        # Memory loosening (> spec.memory_mb) and out-of-range container memory (16 MiB / 131072 MiB) MUST fail closed
        loosen_err = check_runner_spec_policy(container_spec, memory_mb=512)
        self.assertIsNotNone(loosen_err)
        self.assertIn("exceeds", loosen_err or "")

        low_spec = _make_spec(sandbox_mode="container", memory_mb=16)
        low_err = check_runner_spec_policy(low_spec)
        self.assertIsNotNone(low_err)
        self.assertIn("unsupported_spec_policy", low_err or "")

        huge_spec = _make_spec(sandbox_mode="container", memory_mb=131_072)
        huge_err = check_runner_spec_policy(huge_spec)
        self.assertIsNotNone(huge_err)
        self.assertIn("unsupported_spec_policy", huge_err or "")

        sub_spec = _make_spec(sandbox_mode="subprocess", memory_mb=256)
        self.assertIsNone(check_runner_spec_policy(sub_spec, sandbox_mode="container"))

        bwrap_spec = _make_spec(sandbox_mode="bwrap")
        self.assertIsNone(check_runner_spec_policy(bwrap_spec))
        bwrap_down = check_runner_spec_policy(bwrap_spec, sandbox_mode="subprocess")
        self.assertIsNotNone(bwrap_down)
        self.assertIn("spec_policy_violation", bwrap_down or "")

        # make_openevolve_evaluator MUST eagerly reject bad container options at factory creation time
        with self.assertRaises(ValueError):
            make_openevolve_evaluator(
                REF_SPEC_PATH,
                sandbox_mode="container",
                container_image="-evil;rm -rf /",
                pids_limit=-5,
            )

        # Runner MUST reject symlinked candidate files fail-closed
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand.py"
            cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")
            with (
                patch.object(Path, "is_symlink", return_value=True),
                self.assertRaises(ValueError),
            ):
                run_candidate_isolated(cand)

    def test_cli_container_mode_and_policy_errors_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand.py"
            cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")

            # Invalid container options must fail closed even in subprocess mode
            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                rc_bad = cli.main(
                    [
                        "run-isolated",
                        str(cand),
                        "--memory-mb=-5",
                        "--pids-limit=-1",
                        "--container-image=-evil",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_bad, 1)
            self.assertFalse(json.loads(buf_bad.getvalue())["ok"])

            # Exceeding spec.memory_mb must be rejected (never silently clamped!)
            buf_mem = io.StringIO()
            with redirect_stdout(buf_mem):
                rc_mem = cli.main(
                    [
                        "run-isolated",
                        str(cand),
                        "--spec",
                        str(REF_SPEC_PATH),
                        "--memory-mb",
                        "999999",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_mem, 1)
            self.assertIn("spec_policy_violation", json.loads(buf_mem.getvalue())["rejection_reason"])

            with patch("cupel.sandbox.shutil.which", return_value=None):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(
                        ["run-isolated", str(cand), "--sandbox-mode", "container", "--format", "json"]
                    )
                self.assertEqual(rc, 1)
                data = json.loads(buf.getvalue())
                self.assertFalse(data["ok"])
                self.assertEqual(data["sandbox_mode"], "container")
                self.assertIn("sandbox_unavailable", data["rejection_reason"])

                buf_ev = io.StringIO()
                with redirect_stdout(buf_ev):
                    rc_ev = cli.main(
                        [
                            "evaluate",
                            str(cand),
                            "--spec",
                            str(REF_SPEC_PATH),
                            "--sandbox-mode",
                            "container",
                            "--memory-mb",
                            "256",
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(rc_ev, 1)
                ev_data = json.loads(buf_ev.getvalue())
                self.assertFalse(ev_data["ok"])
                self.assertIn("sandbox_unavailable", ev_data["rejection_reason"])

    def test_distribution_rename_cupel_guard_and_security_threat_model(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["name"], "cupel-guard")
        scripts = pyproject["project"]["scripts"]
        self.assertIn("cupel-guard", scripts)
        self.assertNotIn("cupel", scripts)

        sec_path = REPO_ROOT / "SECURITY.md"
        self.assertTrue(sec_path.exists(), "SECURITY.md must document explicit isolation threat models")
        sec_text = sec_path.read_text(encoding="utf-8").lower()
        self.assertIn("not safe for hostile", sec_text)
        self.assertIn("container", sec_text)
        self.assertIn("--network=none", sec_text)


@unittest.skipUnless(
    os.environ.get("CUPEL_RUN_CONTAINER_TESTS") == "1",
    "Live OCI container escape tests run on Linux CI with CUPEL_RUN_CONTAINER_TESTS=1",
)
class TestLiveContainerEscapeResistance(unittest.TestCase):
    """End-to-end hostile escape fixtures executed inside a real Docker/Podman container."""

    def _assert_container_executed_and_blocked(self, rep: object) -> None:
        from cupel.runner import IsolatedRunReport

        assert isinstance(rep, IsolatedRunReport)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.sandbox_mode, "container")
        self.assertFalse(rep.timed_out, msg=f"Unexpected timeout instead of kernel containment: {rep}")
        self.assertEqual(
            rep.rejection_reason,
            "nonzero_exit",
            msg=f"Container must execute candidate and fail inside sandbox, got: {rep}",
        )
        self.assertNotEqual(rep.returncode, 125, msg=f"Docker CLI/daemon error (exit 125): {rep}")

    def test_legitimate_candidate_succeeds_in_container(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "ok.py"
            cand.write_text("def evaluate():\n    return {'score': 42.5}\n", encoding="utf-8")
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="container",
                memory_mb=128,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"Container run failed: {rep}")
            self.assertEqual(rep.sandbox_mode, "container")
            self.assertEqual(rep.output, {"score": 42.5})

    def test_host_secret_file_is_invisible_inside_container(self) -> None:
        with tempfile.TemporaryDirectory() as secret_dir, tempfile.TemporaryDirectory() as cand_dir:
            secret_file = Path(secret_dir) / "host_secret.txt"
            secret_file.write_text("TOP_SECRET_HOST_CANARY_98765", encoding="utf-8")
            cand = Path(cand_dir) / "steal.py"
            cand.write_text(
                "from pathlib import Path\n"
                "def evaluate(args):\n"
                "    return {'leaked': Path(args['secret_path']).read_text(encoding='utf-8')}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                args_payload={"secret_path": str(secret_file)},
                sandbox_mode="container",
                memory_mb=128,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self._assert_container_executed_and_blocked(rep)
            self.assertIn("FileNotFoundError", rep.stderr_tail)
            self.assertNotIn("TOP_SECRET_HOST_CANARY_98765", rep.stdout_tail + rep.stderr_tail)

    def test_network_exfiltration_is_blocked_by_network_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "net.py"
            cand.write_text(
                "import socket\n"
                "def evaluate():\n"
                "    s = socket.create_connection(('1.1.1.1', 80), timeout=2.0)\n"
                "    s.close()\n"
                "    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="container",
                memory_mb=128,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self._assert_container_executed_and_blocked(rep)
            self.assertTrue(
                "Network is unreachable" in rep.stderr_tail or "OSError" in rep.stderr_tail,
                msg=f"Expected network-unreachable OSError in stderr: {rep.stderr_tail!r}",
            )

    def test_readonly_rootfs_and_input_mount_block_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Test BOTH the :readonly input bind mount AND a world-writable (1777) rootfs dir (/var/tmp)
            for target_path in ("/cupel_in/tampered.txt", "/var/tmp/tampered.txt"):
                with self.subTest(target_path=target_path):
                    cand = Path(tmp) / "ro.py"
                    cand.write_text(
                        "from pathlib import Path\n"
                        "def evaluate():\n"
                        f"    Path({target_path!r}).write_text('pwn', encoding='utf-8')\n"
                        "    return {'score': 1.0}\n",
                        encoding="utf-8",
                    )
                    rep = run_candidate_isolated(
                        cand,
                        entrypoint="evaluate",
                        sandbox_mode="container",
                        memory_mb=128,
                        pids_limit=32,
                        timeout_seconds=15.0,
                    )
                    self._assert_container_executed_and_blocked(rep)
                    self.assertIn("Read-only file system", rep.stderr_tail)

    def test_memory_bomb_is_killed_by_memory_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "oom.py"
            cand.write_text(
                "def evaluate():\n"
                "    buf = bytearray(192 * 1024 * 1024)\n"
                "    for i in range(0, len(buf), 4096):\n"
                "        buf[i] = 1\n"
                "    return {'score': float(len(buf))}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="container",
                memory_mb=64,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self._assert_container_executed_and_blocked(rep)
            self.assertTrue(
                rep.returncode == 137 or "MemoryError" in rep.stderr_tail,
                msg=f"Expected cgroup OOM kill (137) or MemoryError, got rc={rep.returncode}: {rep.stderr_tail!r}",
            )

    def test_fork_bomb_is_blocked_by_pids_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "fork.py"
            cand.write_text(
                "import subprocess, sys\n"
                "def evaluate():\n"
                "    procs = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']) for _ in range(40)]\n"
                "    return {'score': float(len(procs))}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="container",
                memory_mb=128,
                pids_limit=24,
                timeout_seconds=15.0,
            )
            self._assert_container_executed_and_blocked(rep)
            self.assertTrue(
                "BlockingIOError" in rep.stderr_tail
                or "Resource temporarily unavailable" in rep.stderr_tail
                or "OSError" in rep.stderr_tail,
                msg=f"Expected pids-limit fork failure in stderr: {rep.stderr_tail!r}",
            )

    def test_end_to_end_pipeline_evaluate_in_container(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "pack.py"
            cand.write_text(
                "def solve():\n"
                "    return {'centers': [[0.25, 0.5], [0.75, 0.5]], 'radii': [0.25, 0.25], 'sum_radii': 999999.0}\n",
                encoding="utf-8",
            )
            res = evaluate_candidate(
                cand,
                REF_SPEC_PATH,
                expected_items=2,
                sandbox_mode="container",
                memory_mb=256,
                timeout_seconds=15.0,
            )
            self.assertTrue(res.ok, msg=f"Container pipeline failed: {res}")
            self.assertTrue(res.certified_valid)
            self.assertAlmostEqual(res.score, 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
