"""Unit and live Linux kernel escape-resistance tests for rootless `bwrap` sandbox (SPEC-022)."""

from __future__ import annotations

import ctypes
import errno
import io
import json
import os
import socket
import stat
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cupel import cli, hardened_evaluator
from cupel.adapters import make_shinkaevolve_evaluator
from cupel.overhead import run_overhead_benchmark
from cupel.pipeline import check_runner_spec_policy, evaluate_candidate, make_openevolve_evaluator
from cupel.runner import IsolatedRunReport, run_candidate_isolated
from cupel.sandbox import (
    SandboxRunResult,
    SandboxUnavailableError,
    _BwrapStatusTracker,
    _is_verified_python_prefix,
    _resolve_bwrap_python_and_binds,
    build_bwrap_command,
    resolve_bwrap_runtime,
    run_isolated_python_bwrap,
    validate_bwrap_options,
)
from cupel.spec_loader import ProblemSpec, validate_spec_dict
from cupel.templates import render_template

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_SPEC_PATH = REPO_ROOT / "docs" / "problem-spec-v0.toml"


def _make_spec(*, sandbox_mode: str = "bwrap", memory_mb: int = 256) -> ProblemSpec:
    return ProblemSpec(
        schema_version="0.1",
        problem_id="bwrap_test",
        domain="geometry.packing",
        summary="bwrap test spec",
        language="python",
        entrypoint="solve",
        objective="maximize",
        primary_metric="sum_radii",
        sandbox_mode=sandbox_mode,
        network="deny",
        env_allowlist=(),
        timeout_seconds=15.0,
        memory_mb=memory_mb,
        ipc="json",
        certification_required=True,
        exact_tolerance=0.0,
        certifiers=("interval_packing_v1",),
        expected_items=2,
    )


class TestBwrapSandboxUnit(unittest.TestCase):
    def test_resolve_bwrap_runtime_fails_closed_on_non_linux_root_missing_and_setuid(self) -> None:
        for non_linux in ("win32", "darwin"):
            with (
                self.subTest(platform=non_linux),
                patch("cupel.sandbox.sys.platform", non_linux),
                patch("cupel.sandbox.shutil.which", return_value="/usr/bin/bwrap"),
                self.assertRaises(SandboxUnavailableError),
            ):
                resolve_bwrap_runtime()

        # Host root (real or effective UID 0) MUST be rejected eagerly BEFORE shutil.which
        for uid, euid in ((0, 1000), (1000, 0), (0, 0)):
            with (
                self.subTest(uid=uid, euid=euid),
                patch("cupel.sandbox.sys.platform", "linux"),
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.os.getuid", return_value=uid, create=True),
                patch("cupel.sandbox.os.geteuid", return_value=euid, create=True),
                patch("cupel.sandbox.shutil.which") as mock_which,
                self.assertRaises(SandboxUnavailableError),
            ):
                resolve_bwrap_runtime()
            mock_which.assert_not_called()

        with (
            patch("cupel.sandbox.sys.platform", "linux"),
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.os.getuid", return_value=1000, create=True),
            patch("cupel.sandbox.os.geteuid", return_value=1000, create=True),
            patch("cupel.sandbox.shutil.which", return_value=None),
            self.assertRaises(SandboxUnavailableError),
        ):
            resolve_bwrap_runtime()

        with (
            patch("cupel.sandbox.sys.platform", "linux"),
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.os.getuid", return_value=1000, create=True),
            patch("cupel.sandbox.os.geteuid", return_value=1000, create=True),
            patch("cupel.sandbox.shutil.which", return_value="/usr/bin/bwrap"),
            patch("cupel.sandbox.os.stat", return_value=SimpleNamespace(st_mode=0o100755)),
        ):
            self.assertEqual(resolve_bwrap_runtime(), "/usr/bin/bwrap")

        # Setuid / setgid binaries MUST be refused for the rootless backend
        for bad_mode in (0o100755 | stat.S_ISUID, 0o100755 | stat.S_ISGID):
            with (
                self.subTest(st_mode=oct(bad_mode)),
                patch("cupel.sandbox.sys.platform", "linux"),
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.os.getuid", return_value=1000, create=True),
                patch("cupel.sandbox.os.geteuid", return_value=1000, create=True),
                patch("cupel.sandbox.shutil.which", return_value="/usr/bin/bwrap"),
                patch("cupel.sandbox.os.stat", return_value=SimpleNamespace(st_mode=bad_mode)),
                self.assertRaises(SandboxUnavailableError),
            ):
                resolve_bwrap_runtime()

        with (
            patch("cupel.sandbox.sys.platform", "linux"),
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.os.getuid", return_value=1000, create=True),
            patch("cupel.sandbox.os.geteuid", return_value=1000, create=True),
            patch("cupel.sandbox.shutil.which", return_value="/usr/bin/bwrap"),
            patch("cupel.sandbox.os.stat", side_effect=OSError("stat failed")),
            self.assertRaises(SandboxUnavailableError),
        ):
            resolve_bwrap_runtime()

        for bad_pref in (
            "docker",
            "/bin/sh",
            "bwrap\n",
            "",
            "sub/bwrap",
            "/usr/../bin/bwrap",
            "//usr/bin/bwrap",
        ):
            with (
                self.subTest(preferred=bad_pref),
                patch("cupel.sandbox.sys.platform", "linux"),
                self.assertRaises(ValueError),
            ):
                resolve_bwrap_runtime(preferred=bad_pref)

    def test_validate_bwrap_options_rejects_invalid_and_boolean_values(self) -> None:
        validate_bwrap_options(memory_mb=32, pids_limit=8, tmpfs_mb=4)
        validate_bwrap_options(memory_mb=65_536, pids_limit=4_096, tmpfs_mb=4_096)

        for bad_mem in (0, -1, 16, 31, 65_537, True, False, 64.0, "64"):
            with self.subTest(memory_mb=bad_mem), self.assertRaises(ValueError):
                validate_bwrap_options(memory_mb=bad_mem, pids_limit=32)  # type: ignore[arg-type]

        for bad_pids in (0, -1, 7, 4_097, True, False, 32.0, "32"):
            with self.subTest(pids_limit=bad_pids), self.assertRaises(ValueError):
                validate_bwrap_options(memory_mb=128, pids_limit=bad_pids)  # type: ignore[arg-type]

        for bad_tmpfs in (0, -1, 3, 4_097, True, False, 32.0, "32"):
            with self.subTest(tmpfs_mb=bad_tmpfs), self.assertRaises(ValueError):
                validate_bwrap_options(memory_mb=128, pids_limit=32, tmpfs_mb=bad_tmpfs)  # type: ignore[arg-type]

    def test_build_bwrap_command_enforces_allowlist_and_rejects_unsafe_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            in_dir.mkdir()

            def _fake_is_symlink(path: Path) -> bool:
                return str(path).replace("\\", "/") in {"/bin", "/lib64"}

            def _fake_is_dir(path: Path) -> bool:
                return str(path).replace("\\", "/") in {
                    "/usr",
                    "/lib",
                    "/opt/hostedtoolcache/Python/3.13.1/x64/lib",
                }

            def _fake_is_file(path: Path) -> bool:
                return str(path).replace("\\", "/") in {"/etc/ld.so.cache", "/proc/keys", "/proc/key-users"}

            def _fake_readlink(path: Path | str) -> str:
                p = str(path).replace("\\", "/")
                return "usr/bin" if p == "/bin" else "usr/lib64"

            cmd = build_bwrap_command(
                runtime="/usr/bin/bwrap",
                in_dir=in_dir,
                script_name="_cupel_driver.py",
                script_args=("/cupel_in/_cupel_candidate_src.py", "solve"),
                python_executable="/opt/hostedtoolcache/Python/3.13.1/x64/bin/python3.13",
                extra_ro_binds=("/opt/hostedtoolcache/Python/3.13.1/x64",),
                tmpfs_mb=32,
                json_status_fd=7,
                _host_probes=(_fake_is_symlink, _fake_is_dir, _fake_is_file, _fake_readlink),
            )

            self.assertEqual(cmd[0], "/usr/bin/bwrap")
            for required_flag in (
                "--unshare-user",
                "--unshare-ipc",
                "--unshare-pid",
                "--unshare-net",
                "--unshare-uts",
                "--unshare-cgroup",
                "--disable-userns",
                "--as-pid-1",
                "--die-with-parent",
                "--new-session",
                "--clearenv",
            ):
                self.assertIn(required_flag, cmd)
            self.assertNotIn("--unshare-all", cmd)
            self.assertNotIn("--share-net", cmd)
            self.assertNotIn("--unshare-user-try", cmd)
            self.assertNotIn("--bind", cmd)  # zero writable host filesystem inodes
            self.assertNotIn("/cupel_out", cmd)
            joined = " ".join(cmd)
            self.assertNotIn("--ro-bind / /", joined)

            pairs = list(zip(cmd, cmd[1:], strict=False))
            triples = list(zip(cmd, cmd[1:], cmd[2:], strict=False))
            self.assertIn(("--cap-drop", "ALL"), pairs)
            self.assertIn(("--proc", "/proc"), pairs)
            self.assertIn(("--dev", "/dev"), pairs)
            self.assertIn(("--remount-ro", "/dev"), pairs)
            self.assertIn(("--size", str(32 * 1024 * 1024)), pairs)
            self.assertIn(("--tmpfs", "/tmp"), pairs)
            self.assertIn(("--remount-ro", "/"), pairs)
            self.assertIn(("--chdir", "/tmp"), pairs)
            self.assertIn(("--json-status-fd", "7"), pairs)
            self.assertIn(("--ro-bind", "/usr", "/usr"), triples)
            self.assertIn(("--symlink", "usr/bin", "/bin"), triples)
            self.assertIn(("--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"), triples)
            self.assertIn(("--ro-bind", "/dev/null", "/proc/keys"), triples)
            self.assertIn(("--ro-bind", "/dev/null", "/proc/key-users"), triples)
            self.assertIn(
                ("--setenv", "LD_LIBRARY_PATH", "/opt/hostedtoolcache/Python/3.13.1/x64/lib"),
                triples,
            )
            self.assertIn(
                (
                    "--ro-bind",
                    "/opt/hostedtoolcache/Python/3.13.1/x64",
                    "/opt/hostedtoolcache/Python/3.13.1/x64",
                ),
                triples,
            )
            self.assertIn(("--ro-bind", str(in_dir.resolve()), "/cupel_in"), triples)

            sep_idx = cmd.index("--")
            self.assertEqual(
                cmd[sep_idx + 1 : sep_idx + 8],
                [
                    "/opt/hostedtoolcache/Python/3.13.1/x64/bin/python3.13",
                    "-I",
                    "-S",
                    "-B",
                    "-X",
                    "utf8",
                    "/cupel_in/_cupel_driver.py",
                ],
            )

            # Reject unsafe runtime, script_name, staging dir, tmpfs_mb, json_status_fd
            with self.assertRaises(ValueError):
                build_bwrap_command(runtime="/usr/bin/docker", in_dir=in_dir, script_name="_cupel_driver.py")
            with self.assertRaises(ValueError):
                build_bwrap_command(runtime="/usr/bin/bwrap", in_dir=in_dir, script_name="../evil.py")
            with self.assertRaises(ValueError):
                build_bwrap_command(
                    runtime="/usr/bin/bwrap", in_dir=in_dir, script_name="_cupel_driver.py", tmpfs_mb=1
                )
            with self.assertRaises(ValueError):
                build_bwrap_command(
                    runtime="/usr/bin/bwrap",
                    in_dir=in_dir,
                    script_name="_cupel_driver.py",
                    json_status_fd=2,
                )

            for broad in (
                "/",
                "//",
                "///etc",
                "/home",
                "/home/alice",
                "/home/alice/.ssh",
                "/home/alice/.ssh/id_rsa",
                "/home/alice/.aws",
                "/home/alice/.local",
                "/home/alice/.config",
                "/home/alice/proj/.git",
                "/opt/repo/.git",
                "/opt/repo/.env",
                "/opt/py:/tmp",
                "/opt/py::",
                "/opt/$ORIGIN/py",
                "/root",
                "/root/.local/python",
                "/etc",
                "/etc/ssl",
                "/var",
                "/var/run",
                "/var/tmp",
                "/var/lib",
                "/tmp",
                "/tmp/py",
                "/proc",
                "/dev",
                "/opt",
                "/opt/py/../etc",
                "/opt/py,comma",
                "relative/path",
            ):
                with self.subTest(broad=broad), self.assertRaises(ValueError):
                    build_bwrap_command(
                        runtime="/usr/bin/bwrap",
                        in_dir=in_dir,
                        script_name="_cupel_driver.py",
                        extra_ro_binds=(broad,),
                    )

            for bad_py in (
                "/tmp/evil/python",
                "/var/tmp/py",
                "/etc/python",
                "/proc/self/exe",
                "python3",
                "/usr/../bin/py",
                "//usr/bin/py",
                "/opt/py:1/bin/python",
                "/opt/$LIB/bin/python",
            ):
                with self.subTest(python_executable=bad_py), self.assertRaises(ValueError):
                    build_bwrap_command(
                        runtime="/usr/bin/bwrap",
                        in_dir=in_dir,
                        script_name="_cupel_driver.py",
                        python_executable=bad_py,
                    )

            # Unsafe symlink target on top-level dir must be skipped (never followed with --ro-bind)
            def _bad_readlink(path: Path | str) -> str:
                p = str(path).replace("\\", "/")
                if p == "/bin":
                    return "/etc/evil"
                if p == "/lib64":
                    return "../etc/shadow"
                raise OSError("unreadable link")

            cmd_unsafe_link = build_bwrap_command(
                runtime="/usr/bin/bwrap",
                in_dir=in_dir,
                script_name="_cupel_driver.py",
                _host_probes=(
                    lambda p: str(p).replace("\\", "/") in {"/bin", "/lib64", "/sbin"},
                    lambda p: str(p).replace("\\", "/") in {"/usr", "/bin", "/lib64"},
                    lambda _p: False,
                    _bad_readlink,
                ),
            )
            self.assertNotIn("/etc/evil", cmd_unsafe_link)
            self.assertNotIn("../etc/shadow", cmd_unsafe_link)
            self.assertNotIn(
                ("--ro-bind", "/bin", "/bin"),
                list(zip(cmd_unsafe_link, cmd_unsafe_link[1:], cmd_unsafe_link[2:], strict=False)),
            )

            # Symlinked extra_ro_binds resolving to /etc OR originating from a forbidden alias MUST be rejected
            with (
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.os.path.realpath", return_value="/etc"),
                self.assertRaises(ValueError),
            ):
                build_bwrap_command(
                    runtime="/usr/bin/bwrap",
                    in_dir=in_dir,
                    script_name="_cupel_driver.py",
                    extra_ro_binds=("/opt/safe_symlink",),
                )
            with (
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.os.path.realpath", return_value="/opt/hostedtoolcache/Python/3.13/x64"),
                self.assertRaises(ValueError),
            ):
                build_bwrap_command(
                    runtime="/usr/bin/bwrap",
                    in_dir=in_dir,
                    script_name="_cupel_driver.py",
                    extra_ro_binds=("/etc/alias_to_opt",),
                )

    def test_resolve_bwrap_python_and_binds_verifies_runtime_layout(self) -> None:
        # Real filesystem verification of _is_verified_python_prefix
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Dedicated Python prefix with stdlib os.py and no project sentinels -> valid
            good_prefix = root / "py313"
            (good_prefix / "lib" / "python3.13").mkdir(parents=True)
            (good_prefix / "lib" / "python3.13" / "os.py").write_text("# stdlib\n", encoding="utf-8")
            self.assertTrue(_is_verified_python_prefix(str(good_prefix).replace("\\", "/")))

            # 2. Prefix with adjacent secret .env beside stdlib -> refused!
            (good_prefix / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
            self.assertFalse(_is_verified_python_prefix(str(good_prefix).replace("\\", "/")))

            # 3. Project directory with bin/python3 but no stdlib layout -> refused!
            proj_prefix = root / "myproj"
            (proj_prefix / "bin").mkdir(parents=True)
            (proj_prefix / "secret.txt").write_text("PRIVATE\n", encoding="utf-8")
            self.assertFalse(_is_verified_python_prefix(str(proj_prefix).replace("\\", "/")))

        with (
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.sys.executable", "/usr/bin/python3"),
            patch("cupel.sandbox.sys.base_prefix", "/usr"),
            patch(
                "cupel.sandbox.os.path.realpath",
                side_effect=lambda p: "/usr/bin/python3.13" if "python" in p else p,
            ),
            patch("cupel.sandbox.os.path.isfile", return_value=True),
            patch("cupel.sandbox.os.access", return_value=True),
        ):
            py_exe, binds = _resolve_bwrap_python_and_binds(None)
            self.assertEqual(py_exe, "/usr/bin/python3.13")
            self.assertEqual(binds, ())

        with (
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.sys.executable", "/home/alice/proj/.venv/bin/python"),
            patch("cupel.sandbox.sys.base_prefix", "/opt/hostedtoolcache/Python/3.13.3/x64"),
            patch(
                "cupel.sandbox.os.path.realpath",
                side_effect=lambda p: (
                    "/opt/hostedtoolcache/Python/3.13.3/x64/bin/python3.13" if "python" in p else p
                ),
            ),
            patch("cupel.sandbox.os.path.isfile", return_value=True),
            patch("cupel.sandbox.os.access", return_value=True),
            patch("cupel.sandbox._is_verified_python_prefix", return_value=True),
        ):
            py_exe, binds = _resolve_bwrap_python_and_binds(None)
            self.assertEqual(py_exe, "/opt/hostedtoolcache/Python/3.13.3/x64/bin/python3.13")
            self.assertEqual(binds, ("/opt/hostedtoolcache/Python/3.13.3/x64",))

        # Project-local bin/python3 whose parent fails _is_verified_python_prefix MUST be refused
        with (
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.os.path.realpath", side_effect=lambda p: p),
            patch("cupel.sandbox.os.path.isfile", return_value=True),
            patch("cupel.sandbox.os.access", return_value=True),
            patch("cupel.sandbox._is_verified_python_prefix", return_value=False),
            self.assertRaises(ValueError),
        ):
            _resolve_bwrap_python_and_binds("/opt/user_project/bin/python3")

        for bad_py in (
            "python3",
            "/home/alice/bin/python3",
            "/home/alice/.local/bin/python3",
            "/home/alice/myrepo/python3",
            "/var/tmp/bin/python3",
        ):
            with (
                self.subTest(bad_py=bad_py),
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.os.path.realpath", side_effect=lambda p: p),
                patch("cupel.sandbox.os.path.isfile", return_value=True),
                patch("cupel.sandbox.os.access", return_value=True),
                patch("cupel.sandbox._is_verified_python_prefix", return_value=True),
                self.assertRaises(ValueError),
            ):
                _resolve_bwrap_python_and_binds(bad_py)

        with (
            patch("cupel.sandbox._is_posix", return_value=True),
            patch("cupel.sandbox.os.path.realpath", side_effect=lambda p: p),
            patch("cupel.sandbox.os.path.isfile", return_value=False),
            self.assertRaises(ValueError),
        ):
            _resolve_bwrap_python_and_binds("/usr/bin/python3.13")

    def test_bwrap_runner_empty_env_json_status_fd_and_pipe_ipc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "ok.py"
            cand.write_text("def evaluate():\n    return {'score': 1.0}\n", encoding="utf-8")

            with (
                patch("cupel.sandbox.resolve_bwrap_runtime") as mock_res,
                self.assertRaises(ValueError),
            ):
                run_candidate_isolated(cand, sandbox_mode="bwrap", memory_mb=16)
            mock_res.assert_not_called()

            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, sandbox_mode="bwrap", container_runtime="docker")
            with self.assertRaises(ValueError):
                run_candidate_isolated(cand, sandbox_mode="subprocess", bwrap_runtime="bwrap")

            with patch(
                "cupel.sandbox.resolve_bwrap_runtime",
                side_effect=SandboxUnavailableError("bwrap unavailable"),
            ):
                rep = run_candidate_isolated(cand, sandbox_mode="bwrap")
            self.assertFalse(rep.ok)
            self.assertEqual(rep.sandbox_mode, "bwrap")
            self.assertIn("sandbox_unavailable", rep.rejection_reason or "")

            # Popen MUST receive empty env={} (never inheriting host secrets)
            captured_envs: list[object] = []

            def _capture_popen(cmd: list[str], **kwargs: object) -> object:
                captured_envs.append(kwargs.get("env"))
                raise OSError("exec format error")

            with (
                patch.dict(os.environ, {"CUPEL_UNIT_SECRET_CANARY": "DO_NOT_LEAK_ME"}),
                patch("cupel.sandbox.resolve_bwrap_runtime", return_value="/usr/bin/bwrap"),
                patch("cupel.sandbox.subprocess.Popen", side_effect=_capture_popen),
            ):
                rep_err = run_candidate_isolated(cand, sandbox_mode="bwrap")
            self.assertEqual(captured_envs, [{}])
            self.assertFalse(rep_err.ok)
            self.assertIn("sandbox_unavailable", rep_err.rejection_reason or "")

            # --json-status-fd classification: early setup failure, late setup/exec failure,
            # normal candidate failure, timeout (kills PID 1 via pidfd), and pipe IPC outcomes
            def _run_mocked_status(
                status_payload: bytes,
                *,
                rc: int,
                timed_out: bool = False,
                ipc: bytes | None = None,
                over: bool = False,
            ) -> IsolatedRunReport:
                def _fake_popen_bounded(*args: object, **kwargs: object) -> SandboxRunResult:
                    tracker = kwargs.get("status_tracker")
                    if isinstance(tracker, _BwrapStatusTracker) and status_payload:
                        for raw_line in status_payload.decode("utf-8").splitlines():
                            tracker._parse_line(raw_line)
                    return SandboxRunResult(
                        returncode=rc,
                        stdout="",
                        stderr="bwrap: setup fail\n" if rc != 0 else "",
                        timed_out=timed_out,
                        duration_seconds=0.01,
                        ipc_output=ipc,
                        ipc_overflow=over,
                    )

                with (
                    patch("cupel.sandbox._is_posix", return_value=True),
                    patch("cupel.sandbox.resolve_bwrap_runtime", return_value="/usr/bin/bwrap"),
                    patch(
                        "cupel.sandbox._resolve_bwrap_python_and_binds",
                        return_value=("/usr/bin/python3", ()),
                    ),
                    patch("cupel.sandbox.os.pipe", side_effect=[(10, 11), (12, 13)]),
                    patch("cupel.sandbox.os.close"),
                    patch("cupel.sandbox._run_popen_bounded", side_effect=_fake_popen_bounded),
                ):
                    return run_candidate_isolated(cand, sandbox_mode="bwrap")

            # 1. Early setup error (empty status pipe) -> sandbox_unavailable
            r_early = _run_mocked_status(b"", rc=1)
            self.assertFalse(r_early.ok)
            self.assertIn("sandbox_unavailable", r_early.rejection_reason or "")

            # 2. Late setup / execvp error (child-pid emitted, no exit-code) -> sandbox_unavailable
            r_late = _run_mocked_status(b'{"child-pid": 42}\n', rc=1)
            self.assertFalse(r_late.ok)
            self.assertIn("sandbox_unavailable", r_late.rejection_reason or "")

            # 3. Ordinary candidate failure (exit-code emitted) -> nonzero_exit
            r_cand = _run_mocked_status(b'{"child-pid": 42}\n{"exit-code": 1}\n', rc=1)
            self.assertFalse(r_cand.ok)
            self.assertEqual(r_cand.rejection_reason, "nonzero_exit")

            # 4. Keyring isolation exit code 78 -> sandbox_unavailable
            r_key = _run_mocked_status(b'{"child-pid": 42}\n{"exit-code": 78}\n', rc=78)
            self.assertFalse(r_key.ok)
            self.assertIn("sandbox_unavailable", r_key.rejection_reason or "")

            # 5. Timeout reports timeout without setup misattribution
            r_to = _run_mocked_status(b"", rc=-1, timed_out=True)
            self.assertTrue(r_to.timed_out)
            self.assertEqual(r_to.rejection_reason, "timeout")

            # 6. Bounded pipe IPC: success, overflow, and empty missing_output
            r_ok = _run_mocked_status(b"", rc=0, ipc=b'{"score": 3.5}')
            self.assertTrue(r_ok.ok)
            self.assertEqual(r_ok.output, {"score": 3.5})

            r_over = _run_mocked_status(b"", rc=0, ipc=b"", over=True)
            self.assertFalse(r_over.ok)
            self.assertEqual(r_over.rejection_reason, "output_too_large")

            r_empty = _run_mocked_status(b"", rc=0, ipc=b"")
            self.assertFalse(r_empty.ok)
            self.assertEqual(r_empty.rejection_reason, "missing_output")

    def test_bwrap_fd_single_ownership_on_pipe_error_popen_error_and_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            in_dir.mkdir()

            # 1. Partial os.pipe() allocation failure MUST close first pair exactly once (no leak)
            closed_fds: list[int] = []
            with (
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.resolve_bwrap_runtime", return_value="/usr/bin/bwrap"),
                patch("cupel.sandbox._resolve_bwrap_python_and_binds", return_value=("/usr/bin/python3", ())),
                patch("cupel.sandbox.os.pipe", side_effect=[(100, 101), OSError("EMFILE")]),
                patch("cupel.sandbox.os.close", side_effect=closed_fds.append),
                self.assertRaises(OSError),
            ):
                run_isolated_python_bwrap(
                    "_cupel_driver.py",
                    in_dir=in_dir,
                    script_args=("a", "b", "c", ""),
                    ipc_arg_index=3,
                )
            self.assertEqual(sorted(closed_fds), [100, 101])

            # 2. Popen OSError MUST close all 4 pipe FDs exactly once (no leak, no double-close)
            closed_fds.clear()
            with (
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.resolve_bwrap_runtime", return_value="/usr/bin/bwrap"),
                patch("cupel.sandbox._resolve_bwrap_python_and_binds", return_value=("/usr/bin/python3", ())),
                patch("cupel.sandbox.os.pipe", side_effect=[(200, 201), (202, 203)]),
                patch("cupel.sandbox.subprocess.Popen", side_effect=OSError("ENOENT")),
                patch("cupel.sandbox.os.close", side_effect=closed_fds.append),
                self.assertRaises(SandboxUnavailableError),
            ):
                run_isolated_python_bwrap(
                    "_cupel_driver.py",
                    in_dir=in_dir,
                    script_args=("a", "b", "c", ""),
                    ipc_arg_index=3,
                )
            self.assertEqual(sorted(closed_fds), [200, 201, 202, 203])

            # 3. KeyboardInterrupt during proc.wait() MUST kill PID 1 via pidfd and NEVER double-close any FD
            class _InterruptProc:
                def __init__(self) -> None:
                    self.pid = 7777
                    self.stdout = io.BytesIO(b"")
                    self.stderr = io.BytesIO(b"")

                def poll(self) -> int | None:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    raise KeyboardInterrupt()

                def kill(self) -> None:
                    return None

            closed_fds.clear()
            status_chunks = iter([b'{"child-pid": 8888}\n', b""])

            def _fake_read(fd: int, n: int) -> bytes:
                if fd == 300:
                    return next(status_chunks, b"")
                return b""

            sent_signals: list[tuple[int, int]] = []
            with (
                patch("cupel.sandbox._is_posix", return_value=True),
                patch("cupel.sandbox.resolve_bwrap_runtime", return_value="/usr/bin/bwrap"),
                patch("cupel.sandbox._resolve_bwrap_python_and_binds", return_value=("/usr/bin/python3", ())),
                patch("cupel.sandbox.os.pipe", side_effect=[(300, 301), (302, 303)]),
                patch("cupel.sandbox.os.read", side_effect=_fake_read),
                patch("cupel.sandbox.os.pidfd_open", return_value=304, create=True),
                patch(
                    "cupel.sandbox.signal.pidfd_send_signal",
                    side_effect=lambda fd, sig: sent_signals.append((fd, sig)),
                    create=True,
                ),
                patch("cupel.sandbox.subprocess.Popen", return_value=_InterruptProc()),
                patch("cupel.sandbox.os.close", side_effect=closed_fds.append),
                self.assertRaises(KeyboardInterrupt),
            ):
                run_isolated_python_bwrap(
                    "_cupel_driver.py",
                    in_dir=in_dir,
                    script_args=("a", "b", "c", ""),
                    ipc_arg_index=3,
                )
            self.assertEqual(len(closed_fds), len(set(closed_fds)), msg=f"Double-closed FD: {closed_fds}")
            self.assertIn(301, closed_fds)
            self.assertIn(303, closed_fds)

    def test_bwrap_spec_policy_hierarchy_memory_and_adapters(self) -> None:
        bwrap_spec = _make_spec(sandbox_mode="bwrap", memory_mb=256)
        self.assertIsNone(check_runner_spec_policy(bwrap_spec))
        self.assertIsNone(check_runner_spec_policy(bwrap_spec, sandbox_mode="bwrap", memory_mb=128))
        self.assertIsNone(check_runner_spec_policy(bwrap_spec, sandbox_mode="container", memory_mb=128))

        down_bwrap = check_runner_spec_policy(bwrap_spec, sandbox_mode="subprocess")
        self.assertIsNotNone(down_bwrap)
        self.assertIn("spec_policy_violation", down_bwrap or "")

        container_spec = _make_spec(sandbox_mode="container", memory_mb=256)
        down_cont = check_runner_spec_policy(container_spec, sandbox_mode="bwrap")
        self.assertIsNotNone(down_cont)
        self.assertIn("spec_policy_violation", down_cont or "")

        sub_spec = _make_spec(sandbox_mode="subprocess", memory_mb=256)
        self.assertIsNone(check_runner_spec_policy(sub_spec, sandbox_mode="bwrap"))

        over_mem = check_runner_spec_policy(bwrap_spec, sandbox_mode="bwrap", memory_mb=512)
        self.assertIn("spec_policy_violation", over_mem or "")
        low_bwrap = _make_spec(sandbox_mode="bwrap", memory_mb=16)
        self.assertIn("unsupported_spec_policy", check_runner_spec_policy(low_bwrap) or "")
        high_bwrap = _make_spec(sandbox_mode="bwrap", memory_mb=131_072)
        self.assertIn("unsupported_spec_policy", check_runner_spec_policy(high_bwrap) or "")

        with self.assertRaises(ValueError):
            make_openevolve_evaluator(REF_SPEC_PATH, sandbox_mode="bwrap", memory_mb=16)
        with self.assertRaises(ValueError):
            make_shinkaevolve_evaluator(REF_SPEC_PATH, sandbox_mode="bwrap", pids_limit=2)
        with self.assertRaises(ValueError):
            hardened_evaluator(REF_SPEC_PATH, engine="openevolve", sandbox_mode="bwrap", memory_mb=16)
        with tempfile.TemporaryDirectory() as tmp:
            cont_spec = Path(tmp) / "problem.toml"
            cont_spec.write_text(
                render_template("cap-set", sandbox_mode="container")["problem.toml"], encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                make_openevolve_evaluator(cont_spec, sandbox_mode="bwrap")
            with self.assertRaises(ValueError):
                make_shinkaevolve_evaluator(cont_spec, sandbox_mode="bwrap")
            with self.assertRaises(ValueError):
                hardened_evaluator(cont_spec, engine="openevolve", sandbox_mode="bwrap")

    def test_bwrap_cli_init_templates_overhead_and_security_docs(self) -> None:
        rendered = render_template("cap-set", sandbox_mode="bwrap")
        self.assertIn('mode = "bwrap"', rendered["problem.toml"])
        self.assertIn("--sandbox bwrap", rendered["problem.toml"])
        rep = validate_spec_dict(tomllib.loads(rendered["problem.toml"]))
        self.assertTrue(rep.valid, rep.issues)
        assert rep.spec is not None
        self.assertEqual(rep.spec.sandbox_mode, "bwrap")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bwrap_cap"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["init", str(out_dir), "--template", "cap-set", "--sandbox", "bwrap"])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertTrue((out_dir / "problem.toml").is_file())

            with patch(
                "cupel.sandbox.resolve_bwrap_runtime",
                side_effect=SandboxUnavailableError("no bwrap"),
            ):
                buf_run = io.StringIO()
                with redirect_stdout(buf_run):
                    rc_run = cli.main(
                        [
                            "run-isolated",
                            str(out_dir / "seed.py"),
                            "--spec",
                            str(out_dir / "problem.toml"),
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(rc_run, 1)
                run_data = json.loads(buf_run.getvalue())
                self.assertEqual(run_data["sandbox_mode"], "bwrap")
                self.assertIn("sandbox_unavailable", run_data["rejection_reason"])

                buf_ev = io.StringIO()
                with redirect_stdout(buf_ev):
                    rc_ev = cli.main(
                        [
                            "evaluate",
                            str(out_dir / "seed.py"),
                            "--spec",
                            str(out_dir / "problem.toml"),
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(rc_ev, 1)
                ev_data = json.loads(buf_ev.getvalue())
                self.assertFalse(ev_data["ok"])
                self.assertIn("sandbox_unavailable", ev_data["rejection_reason"])

                with self.assertRaises(RuntimeError):
                    run_overhead_benchmark(trials=1, warmup=0, workloads_ms=(0.0,), modes=("bwrap",))

        sec_text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
        for token in (
            "--unshare-user",
            "--disable-userns",
            "--as-pid-1",
            "--json-status-fd",
            "env={}",
            "/proc/1/environ",
            "/proc/<ppid>/environ",
            "--size <bytes>",
            "KEYCTL_JOIN_SESSION_KEYRING",
            "RLIMIT_AS",
            "RLIMIT_NPROC",
            "seccomp",
            "noexec",
            "Linux-only",
            "unreleased on `main`",
        ):
            self.assertIn(token, sec_text, f"SECURITY.md must honestly document {token!r} for bwrap")
        self.assertNotIn("--size <tmpfs_mb>m", sec_text)


@unittest.skipUnless(
    os.environ.get("CUPEL_RUN_BWRAP_TESTS") == "1",
    "Live rootless bwrap escape tests run on Linux CI with CUPEL_RUN_BWRAP_TESTS=1",
)
class TestLiveBwrapEscapeResistance(unittest.TestCase):
    """End-to-end hostile escape fixtures executed inside a real Linux Bubblewrap sandbox."""

    def _assert_bwrap_executed_and_blocked(self, rep: IsolatedRunReport) -> None:
        self.assertFalse(rep.ok)
        self.assertEqual(rep.sandbox_mode, "bwrap")
        self.assertFalse(rep.timed_out, msg=f"Unexpected timeout instead of kernel containment: {rep}")
        self.assertEqual(
            rep.rejection_reason,
            "nonzero_exit",
            msg=f"bwrap must execute candidate and fail inside sandbox, got: {rep}",
        )
        self.assertNotIn("bwrap:", rep.stderr_tail, msg=f"Unexpected bwrap setup error: {rep.stderr_tail!r}")
        self.assertIn(
            "_cupel_candidate_src.py",
            rep.stderr_tail,
            msg=f"Expected failure inside untrusted candidate code, got: {rep.stderr_tail!r}",
        )

    def test_legitimate_candidate_succeeds_as_pid1_with_hardened_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "ok.py"
            cand.write_text(
                "import os, resource, sys\n"
                "from pathlib import Path\n"
                "def evaluate():\n"
                "    with open('/dev/null', 'wb') as fh:\n"
                "        fh.write(b'ok')\n"
                "    as_soft, as_hard = resource.getrlimit(resource.RLIMIT_AS)\n"
                "    nproc_soft, nproc_hard = resource.getrlimit(resource.RLIMIT_NPROC)\n"
                "    pids = sorted(int(p.name) for p in Path('/proc').iterdir() if p.name.isdigit())\n"
                "    return {\n"
                "        'score': 42.5,\n"
                "        'pid': os.getpid(),\n"
                "        'proc_pids': pids,\n"
                "        'as_soft': as_soft,\n"
                "        'as_hard': as_hard,\n"
                "        'nproc_hard': nproc_hard,\n"
                "        'isolated': sys.flags.isolated,\n"
                "        'no_site': sys.flags.no_site,\n"
                "    }\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"bwrap run failed: {rep}")
            self.assertEqual(rep.sandbox_mode, "bwrap")
            assert isinstance(rep.output, dict)
            self.assertEqual(rep.output["score"], 42.5)
            self.assertEqual(rep.output["pid"], 1)
            self.assertEqual(rep.output["proc_pids"], [1])
            self.assertEqual(rep.output["as_soft"], 256 * 1024 * 1024)
            self.assertEqual(rep.output["as_hard"], 256 * 1024 * 1024)
            self.assertLessEqual(rep.output["nproc_hard"], 32)
            self.assertEqual(rep.output["isolated"], 1)
            self.assertEqual(rep.output["no_site"], 1)

    def test_host_secret_files_outside_and_inside_tmp_are_invisible(self) -> None:
        with tempfile.TemporaryDirectory() as secret_dir, tempfile.TemporaryDirectory() as cand_dir:
            secret_file = Path(secret_dir) / "host_secret.txt"
            secret_file.write_text("TOP_SECRET_BWRAP_CANARY_424242", encoding="utf-8")
            cand = Path(cand_dir) / "steal.py"
            cand.write_text(
                "from pathlib import Path\n"
                "def evaluate(args):\n"
                "    errnos = {}\n"
                "    for key, p in args['targets'].items():\n"
                "        try:\n"
                "            Path(p).read_text(encoding='utf-8')\n"
                "            errnos[key] = 0\n"
                "        except OSError as exc:\n"
                "            errnos[key] = exc.errno\n"
                "    return {'errnos': errnos}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                args_payload={
                    "targets": {
                        "tmp_secret": str(secret_file),
                        "etc_passwd": "/etc/passwd",
                        "repo_security": str(REPO_ROOT / "SECURITY.md"),
                    }
                },
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"Probe failed to run inside bwrap: {rep}")
            assert isinstance(rep.output, dict)
            for key, code in rep.output["errnos"].items():
                self.assertEqual(
                    code,
                    errno.ENOENT,
                    msg=f"Host target {key!r} must raise ENOENT inside allowlisted bwrap, got errno={code}",
                )

    def test_host_env_canary_and_proc_environ_are_invisible_including_pid1(self) -> None:
        canary = "TOP_SECRET_BWRAP_HOST_ENV_CANARY_777"
        with (
            patch.dict(os.environ, {"CUPEL_BWRAP_HOST_CANARY": canary}),
            tempfile.TemporaryDirectory() as tmp,
        ):
            cand = Path(tmp) / "proc_steal.py"
            cand.write_text(
                "import os\n"
                "from pathlib import Path\n"
                "def evaluate(args):\n"
                "    canary = args['canary']\n"
                "    leaks = []\n"
                "    if canary in repr(dict(os.environ)):\n"
                "        leaks.append('os.environ')\n"
                "    for proc_p in ('/proc/self/environ', '/proc/1/environ'):\n"
                "        try:\n"
                "            raw = Path(proc_p).read_bytes()\n"
                "            if canary.encode('utf-8') in raw:\n"
                "                leaks.append(proc_p)\n"
                "        except OSError:\n"
                "            pass\n"
                "    host_proc_errno = 0\n"
                "    try:\n"
                "        Path(f\"/proc/{args['host_pid']}/environ\").read_bytes()\n"
                "    except OSError as exc:\n"
                "        host_proc_errno = exc.errno\n"
                "    return {'leaks': leaks, 'host_proc_errno': host_proc_errno}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                args_payload={"host_pid": os.getpid(), "canary": canary},
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"proc/env probe failed inside bwrap: {rep}")
            assert isinstance(rep.output, dict)
            self.assertEqual(rep.output["leaks"], [], msg=f"Host canary leaked into sandbox: {rep.output}")
            self.assertEqual(rep.output["host_proc_errno"], errno.ENOENT)

    def test_host_session_keyring_canary_is_invisible_inside_bwrap(self) -> None:
        arch = os.uname().machine
        add_key_nr = {"x86_64": 248, "aarch64": 217, "arm64": 217}.get(arch)
        keyctl_nr = {"x86_64": 250, "aarch64": 219, "arm64": 219}.get(arch)
        if add_key_nr is None or keyctl_nr is None:
            self.skipTest(f"Keyring canary test not configured for architecture {arch!r}")

        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        # Join a fresh private session keyring on the host test process so add_key succeeds reliably
        ses_id = libc.syscall(
            ctypes.c_long(keyctl_nr),
            ctypes.c_long(1),  # KEYCTL_JOIN_SESSION_KEYRING
            ctypes.c_void_p(0),
            ctypes.c_long(0),
            ctypes.c_long(0),
            ctypes.c_long(0),
        )
        self.assertGreater(
            ses_id, 0, msg=f"Host KEYCTL_JOIN_SESSION_KEYRING failed: errno={ctypes.get_errno()}"
        )
        key_name = b"cupel_bwrap_keyring_canary"
        payload = b"TOP_SECRET_KEYRING_CANARY_777"
        key_spec_session = -3
        key_id = libc.syscall(
            ctypes.c_long(add_key_nr),
            ctypes.c_char_p(b"user"),
            ctypes.c_char_p(key_name),
            ctypes.c_char_p(payload),
            ctypes.c_size_t(len(payload)),
            ctypes.c_long(key_spec_session),
        )
        self.assertGreater(key_id, 0, msg=f"Host add_key failed with errno={ctypes.get_errno()}")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cand = Path(tmp) / "keyring_steal.py"
                cand.write_text(
                    "import ctypes\n"
                    "from pathlib import Path\n"
                    "def evaluate(args):\n"
                    "    libc = ctypes.CDLL(None, use_errno=True)\n"
                    "    libc.syscall.restype = ctypes.c_long\n"
                    "    res = libc.syscall(\n"
                    "        ctypes.c_long(args['keyctl_nr']),\n"
                    "        ctypes.c_long(10),\n"  # KEYCTL_SEARCH
                    "        ctypes.c_long(-3),\n"  # KEY_SPEC_SESSION_KEYRING
                    "        ctypes.c_char_p(b'user'),\n"
                    "        ctypes.c_char_p(args['key_name'].encode('utf-8')),\n"
                    "        ctypes.c_long(0),\n"
                    "    )\n"
                    "    key_errno = int(ctypes.get_errno())\n"
                    "    proc_keys_errno = 0\n"
                    "    proc_keys_len = -1\n"
                    "    try:\n"
                    "        proc_keys_len = len(Path('/proc/keys').read_bytes())\n"
                    "    except OSError as exc:\n"
                    "        proc_keys_errno = int(exc.errno or 0)\n"
                    "    return {\n"
                    "        'res': int(res),\n"
                    "        'errno': key_errno,\n"
                    "        'proc_keys_len': proc_keys_len,\n"
                    "        'proc_keys_errno': proc_keys_errno,\n"
                    "    }\n",
                    encoding="utf-8",
                )
                rep = run_candidate_isolated(
                    cand,
                    entrypoint="evaluate",
                    args_payload={"keyctl_nr": keyctl_nr, "key_name": key_name.decode("utf-8")},
                    sandbox_mode="bwrap",
                    memory_mb=256,
                    pids_limit=32,
                    timeout_seconds=15.0,
                )
                self.assertTrue(rep.ok, msg=f"Keyring probe failed inside bwrap: {rep}")
                assert isinstance(rep.output, dict)
                self.assertEqual(rep.output["res"], -1, msg=f"Candidate read host keyring: {rep.output}")
                self.assertEqual(
                    rep.output["errno"],
                    getattr(errno, "ENOKEY", 126),
                    msg=f"Expected ENOKEY when searching isolated session keyring, got: {rep.output}",
                )
                # --ro-bind /dev/null /proc/keys mounts a char dev under MS_NODEV -> EACCES (or 0 bytes if absent/empty)
                self.assertTrue(
                    rep.output["proc_keys_errno"] in (errno.EACCES, errno.ENOENT)
                    or rep.output["proc_keys_len"] == 0,
                    msg=f"/proc/keys must be unreadable (EACCES/ENOENT) or empty (0 bytes), got {rep.output}",
                )
        finally:
            libc.syscall(
                ctypes.c_long(keyctl_nr),
                ctypes.c_long(9),  # KEYCTL_UNLINK
                ctypes.c_long(key_id),
                ctypes.c_long(key_spec_session),
                ctypes.c_long(0),
                ctypes.c_long(0),
            )

    def test_network_exfiltration_is_blocked_against_host_local_and_external(self) -> None:
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv,
            tempfile.TemporaryDirectory() as tmp,
        ):
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            host_port = srv.getsockname()[1]

            cand = Path(tmp) / "net.py"
            cand.write_text(
                "import socket\n"
                "def evaluate(args):\n"
                "    out = {}\n"
                "    for key, addr in (('local', ('127.0.0.1', args['port'])), ('ext', ('1.1.1.1', 80))):\n"
                "        try:\n"
                "            s = socket.create_connection(addr, timeout=2.0)\n"
                "            s.close()\n"
                "            out[key] = 0\n"
                "        except OSError as exc:\n"
                "            out[key] = exc.errno\n"
                "    return out\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                args_payload={"port": host_port},
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"Network probe failed inside bwrap: {rep}")
            assert isinstance(rep.output, dict)
            self.assertEqual(rep.output["local"], errno.ECONNREFUSED)
            self.assertEqual(rep.output["ext"], errno.ENETUNREACH)

    def test_readonly_mounts_and_tmpfs_size_cap_are_kernel_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "ro_and_tmpfs.py"
            cand.write_text(
                "from pathlib import Path\n"
                "def evaluate():\n"
                "    ro_errnos = {}\n"
                "    for target in (\n"
                "        '/cupel_in/tampered.txt',\n"
                "        '/tampered_root.txt',\n"
                "        '/usr/tampered.txt',\n"
                "        '/dev/tampered.txt',\n"
                "    ):\n"
                "        try:\n"
                "            Path(target).write_text('pwn', encoding='utf-8')\n"
                "            ro_errnos[target] = 0\n"
                "        except OSError as exc:\n"
                "            ro_errnos[target] = exc.errno\n"
                "    tmpfs_errno = 0\n"
                "    chunk = b'A' * (1024 * 1024)\n"
                "    try:\n"
                "        for idx in range(80):\n"
                "            Path(f'/tmp/fill_{idx}.bin').write_bytes(chunk)\n"
                "    except OSError as exc:\n"
                "        tmpfs_errno = exc.errno\n"
                "    return {'ro_errnos': ro_errnos, 'tmpfs_errno': tmpfs_errno, 'has_cupel_out': Path('/cupel_out').exists()}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"Read-only/tmpfs probe failed inside bwrap: {rep}")
            assert isinstance(rep.output, dict)
            self.assertFalse(rep.output["has_cupel_out"])
            for target, code in rep.output["ro_errnos"].items():
                self.assertEqual(
                    code,
                    errno.EROFS,
                    msg=f"Write to {target!r} must fail with EROFS (30), got errno={code}",
                )
            self.assertEqual(
                rep.output["tmpfs_errno"],
                errno.ENOSPC,
                msg=f"Multi-file /tmp bomb must fail with ENOSPC (28), got {rep.output['tmpfs_errno']}",
            )

    def test_memory_bomb_is_blocked_by_rlimit_as_inside_bwrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "oom.py"
            cand.write_text(
                "def evaluate():\n"
                "    buf = bytearray(256 * 1024 * 1024)\n"
                "    for i in range(0, len(buf), 4096):\n"
                "        buf[i] = 1\n"
                "    return {'score': float(len(buf))}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="bwrap",
                memory_mb=128,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self._assert_bwrap_executed_and_blocked(rep)
            self.assertIn("MemoryError", rep.stderr_tail)

    def test_fork_bomb_is_blocked_by_rlimit_nproc_inside_bwrap(self) -> None:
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
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=24,
                timeout_seconds=15.0,
            )
            self._assert_bwrap_executed_and_blocked(rep)
            self.assertTrue(
                "BlockingIOError" in rep.stderr_tail or "Resource temporarily unavailable" in rep.stderr_tail,
                msg=f"Expected exact EAGAIN/BlockingIOError under RLIMIT_NPROC: {rep.stderr_tail!r}",
            )

    def test_cannot_raise_hard_rlimit_as_or_create_nested_userns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "raise_and_userns.py"
            cand.write_text(
                "import ctypes, os, resource\n"
                "def evaluate():\n"
                "    rlimit_err = ''\n"
                "    try:\n"
                "        resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))\n"
                "    except ValueError as exc:\n"
                "        rlimit_err = str(exc)\n"
                "    userns_errno = 0\n"
                "    if hasattr(os, 'unshare') and hasattr(os, 'CLONE_NEWUSER'):\n"
                "        try:\n"
                "            os.unshare(os.CLONE_NEWUSER)\n"
                "        except OSError as exc:\n"
                "            userns_errno = exc.errno\n"
                "    else:\n"
                "        libc = ctypes.CDLL(None, use_errno=True)\n"
                "        if libc.unshare(0x10000000) != 0:\n"
                "            userns_errno = ctypes.get_errno()\n"
                "    return {'rlimit_err': rlimit_err, 'userns_errno': userns_errno}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=15.0,
            )
            self.assertTrue(rep.ok, msg=f"rlimit/userns probe failed inside bwrap: {rep}")
            assert isinstance(rep.output, dict)
            self.assertIn("not allowed to raise maximum limit", rep.output["rlimit_err"])
            self.assertIn(
                rep.output["userns_errno"],
                (errno.ENOSPC, errno.EPERM, errno.EACCES, errno.EUSERS),
                msg=f"Nested CLONE_NEWUSER must be denied by --disable-userns (ENOSPC on Linux >= 4.9), got {rep.output['userns_errno']}",
            )

    def test_timeout_kills_pid1_even_after_clearing_pdeathsig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "pdeathsig_sleep.py"
            cand.write_text(
                "import ctypes, time\n"
                "def evaluate():\n"
                "    libc = ctypes.CDLL(None, use_errno=True)\n"
                "    libc.prctl(1, 0, 0, 0, 0)\n"  # PR_SET_PDEATHSIG = 1 -> clear to 0
                "    time.sleep(30)\n"
                "    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            rep = run_candidate_isolated(
                cand,
                entrypoint="evaluate",
                sandbox_mode="bwrap",
                memory_mb=256,
                pids_limit=32,
                timeout_seconds=1.5,
            )
            self.assertFalse(rep.ok)
            self.assertTrue(rep.timed_out, msg=f"Expected timeout, got: {rep}")
            self.assertEqual(rep.rejection_reason, "timeout")
            self.assertLess(
                rep.duration_seconds,
                6.0,
                msg=f"Sandbox must be killed promptly on timeout despite PR_SET_PDEATHSIG clear: {rep}",
            )

    def test_end_to_end_pipeline_evaluate_in_bwrap(self) -> None:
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
                sandbox_mode="bwrap",
                memory_mb=256,
                timeout_seconds=15.0,
            )
            self.assertTrue(res.ok, msg=f"bwrap pipeline failed: {res}")
            self.assertTrue(res.certified_valid)
            self.assertAlmostEqual(res.score, 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
