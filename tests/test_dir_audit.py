"""Tests for SPEC-023: safe single-file & recursive directory audit and CLI gating."""

from __future__ import annotations

import errno
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from cupel import cli
from cupel._safe_io import SafeReadError, read_regular_file_bounded
from cupel.dir_audit import (
    _MAX_AUDIT_SKIPPED_DETAILS,
    DirectoryAuditResult,
    SkippedEntry,
    _atomic_publish_posix,
    _open_or_create_parent_fd_posix,
    _read_bounded_checked,
    _resolve_selected_identity,
    _supports_dir_fd,
    audit_directory,
    audit_file_safe,
    classify_audit_extension,
    is_link_or_junction_stat,
    should_fail_audit,
    validate_output_json_path,
    write_json_bytes_atomic_safe,
)
from cupel.models import Severity
from cupel.static_audit import L1_VERSION


def _try_symlink(src: Path, dst: Path, *, target_is_directory: bool = False) -> bool:
    try:
        os.symlink(src, dst, target_is_directory=target_is_directory)
    except OSError:
        return False
    return True


def _try_windows_junction(target: Path, link_path: Path) -> bool:
    if sys.platform != "win32":
        return False
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return proc.returncode == 0


def _fake_stat(mode: int, *, ino: int = 0, dev: int = 0, reparse_tag: int = 0) -> object:
    class _FakeStat:
        st_mode = mode
        st_ino = ino
        st_dev = dev
        st_reparse_tag = reparse_tag
        st_size = 10

    return _FakeStat()


class TestAuditFileSafe(unittest.TestCase):
    def test_clean_vuln_bom_syntax_error_and_syntax_warning_suppressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = root / "clean.py"
            clean.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

            vuln = root / "vuln.py"
            vuln.write_text(
                "def evaluate(src):\n    exec(src, {})\n    return {'score': 1.0}\n",
                encoding="utf-8",
            )

            bom_py = root / "bom_clean.PY"
            bom_py.write_bytes(b"\xef\xbb\xbfdef ok():\n    return 1\n")

            bom_nb = root / "bom_nb.IPYNB"
            bom_nb.write_bytes(
                b"\xef\xbb\xbf"
                + json.dumps(
                    {"cells": [{"cell_type": "code", "source": ["import pickle\npickle.loads(b'x')\n"]}]}
                ).encode("utf-8")
            )

            warn_py = root / "legacy_escape.py"
            warn_py.write_text("PAT = '\\/foo\\ '\n", encoding="utf-8")

            broken = root / "broken.py"
            broken.write_text("def broken(:\n", encoding="utf-8")

            self.assertEqual(audit_file_safe(clean).findings, [])
            self.assertIsNone(audit_file_safe(bom_py).parse_error)

            rep_nb = audit_file_safe(bom_nb)
            self.assertIsNone(rep_nb.parse_error)
            self.assertTrue(any(f.rule_id == "C02-PICKLE-IPC" for f in rep_nb.findings))

            rep_vuln = audit_file_safe(vuln)
            self.assertEqual(rep_vuln.max_severity, Severity.CRITICAL)
            rep_crit = audit_file_safe(vuln, min_severity=Severity.CRITICAL)
            self.assertTrue(all(f.severity == Severity.CRITICAL for f in rep_crit.findings))

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rep_warn = audit_file_safe(warn_py)
            self.assertIsNone(rep_warn.parse_error)
            escape_warns = [
                w
                for w in caught
                if issubclass(w.category, SyntaxWarning)
                or (issubclass(w.category, DeprecationWarning) and "invalid escape" in str(w.message))
            ]
            self.assertEqual(escape_warns, [])

            rep_broken = audit_file_safe(broken)
            self.assertIsNotNone(rep_broken.parse_error)
            self.assertFalse(should_fail_audit(rep_broken, fail_on=None))
            self.assertTrue(should_fail_audit(rep_broken, fail_on=Severity.CRITICAL))

    def test_single_file_eager_validation_size_nul_and_symlink_or_reparse_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            big = root / "big.py"
            big.write_text("x = 1\n" * 100, encoding="utf-8")

            # Invalid min_severity must fail BEFORE touching filesystem
            with patch("cupel.dir_audit.read_regular_file_bounded") as mock_read:
                with self.assertRaises(ValueError):
                    audit_file_safe(big, min_severity="HIGH")  # type: ignore[arg-type]
                mock_read.assert_not_called()

            with self.assertRaises(ValueError):
                should_fail_audit(audit_file_safe(big), fail_on="HIGH")  # type: ignore[arg-type]

            with self.assertRaises(SafeReadError) as ctx_sz:
                audit_file_safe(big, max_file_bytes=20)
            self.assertEqual(ctx_sz.exception.code, "too_large")

            with self.assertRaises(ValueError):
                audit_file_safe("bad\x00.py")
            with self.assertRaises(ValueError):
                audit_file_safe("   ")

            for bad_bytes in (0, -1, True, 200 * 1024 * 1024):
                with self.subTest(bad_bytes=bad_bytes), self.assertRaises(ValueError):
                    audit_file_safe(big, max_file_bytes=bad_bytes)

            # Cross-platform deterministic symlink/reparse check via lstat
            with (
                patch("cupel.dir_audit.os.lstat", return_value=_fake_stat(stat.S_IFLNK | 0o777)),
                self.assertRaises(SafeReadError) as ctx_sym,
            ):
                audit_file_safe(big)
            self.assertEqual(ctx_sym.exception.code, "symlink")

            with (
                patch(
                    "cupel.dir_audit.os.lstat",
                    return_value=_fake_stat(stat.S_IFREG | 0o644, reparse_tag=0xA000000C),
                ),
                self.assertRaises(SafeReadError) as ctx_rep,
            ):
                audit_file_safe(big)
            self.assertEqual(ctx_rep.exception.code, "symlink")

            link = root / "link.py"
            if _try_symlink(big, link):
                with self.assertRaises(SafeReadError) as ctx_real:
                    audit_file_safe(link)
                self.assertEqual(ctx_real.exception.code, "symlink")


class TestAuditDirectory(unittest.TestCase):
    def test_recursive_py_ipynb_bare_dotfile_and_default_excludes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b_clean.py").write_text("def ok(x):\n    return x\n", encoding="utf-8")
            (root / ".ipynb").write_text('{"cells": []}\n', encoding="utf-8")
            (root / ".py").write_text("exec(x)\n", encoding="utf-8")
            sub = root / "a_pkg"
            sub.mkdir()
            (sub / "eval.PY").write_text(
                "def evaluate(src):\n    exec(src, {})\n    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            nb = {"cells": [{"cell_type": "code", "source": ["import pickle\nx = pickle.loads(b'a')\n"]}]}
            (sub / "check.IPYNB").write_text(json.dumps(nb), encoding="utf-8")
            (root / "notes.txt").write_text("exec('not python')\n", encoding="utf-8")

            self.assertIsNone(classify_audit_extension(".ipynb"))
            self.assertIsNone(classify_audit_extension(".py"))
            self.assertEqual(classify_audit_extension("check.IPYNB"), "ipynb")
            self.assertEqual(classify_audit_extension("eval.PY"), "py")

            for ignored in (".git", "__pycache__", ".venv", "node_modules", "build", "dist"):
                d = root / ignored
                d.mkdir()
                (d / "evil.py").write_text("exec(code, {})\n", encoding="utf-8")

            res = audit_directory(root)
            self.assertIsInstance(res, DirectoryAuditResult)
            self.assertEqual(res.l1_version, L1_VERSION)
            self.assertEqual(res.files_scanned, 3)  # .ipynb and .py bare dotfiles ignored consistently
            self.assertEqual(res.files_parsed_ok, 3)
            self.assertEqual(res.files_with_findings, 2)
            self.assertFalse(res.truncated)
            self.assertEqual([r.target for r in res.reports], ["a_pkg/check.IPYNB", "a_pkg/eval.PY"])
            self.assertEqual(res.files_by_rule["C01-INPROCESS-EXEC"], 1)
            self.assertEqual(res.files_by_rule["C02-PICKLE-IPC"], 1)

            res_all = audit_directory(root, use_default_excludes=False)
            self.assertEqual(res_all.files_scanned, 9)
            self.assertEqual(res_all.files_with_findings, 8)

    def test_lexicographic_posix_order_a_py_before_a_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "a" / "x.py").write_text("exec('dir')\n", encoding="utf-8")
            (root / "a.py").write_text("exec('file')\n", encoding="utf-8")

            res_full = audit_directory(root)
            self.assertEqual([r.target for r in res_full.reports], ["a.py", "a/x.py"])

            res_cap = audit_directory(root, max_files=1)
            self.assertEqual([r.target for r in res_cap.reports], ["a.py"])
            self.assertTrue(res_cap.truncated)

    def test_exclude_glob_edge_cases_and_bare_string_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Paired fixtures for /** vs same-named regular files, * vs /, **/tests, a/**/b.py
            for rel_path in (
                "report.py",
                "legacy_eval.py",
                "legacy_dir/inside.py",
                "a/eval.py",
                "a/sub/inside.py",
                "foo/drop.py",
                "foobar/keep.py",
                "examples/top.py",
                "examples/production/evaluator.py",
                "pkg/tests/t1.py",
                "tests/t0.py",
                "deep/b.py",
                "deep/x/y/b.py",
                "deep/x/keep.py",
            ):
                p = root / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("exec(code, {})\n", encoding="utf-8")

            res = audit_directory(
                root,
                excludes=(
                    "report.py/**",
                    "legacy*/**",
                    "a/*/**",
                    "foo/**",
                    "examples/*.py",
                    "**/tests",
                    "/deep/**/b.py",
                ),
            )
            scanned_targets = [r.target for r in res.reports]
            # Regular files matching prefix of /** MUST NOT be excluded; single * MUST NOT cross /
            self.assertEqual(
                scanned_targets,
                [
                    "a/eval.py",
                    "deep/x/keep.py",
                    "examples/production/evaluator.py",
                    "foobar/keep.py",
                    "legacy_eval.py",
                    "report.py",
                ],
            )

            # Backslash normalization
            res_bs = audit_directory(root, excludes=(r"examples\production\**",))
            self.assertNotIn("examples/production/evaluator.py", [r.target for r in res_bs.reports])

            # Bare string or non-sequence (set/dict) excludes must fail BEFORE filesystem access
            with patch("cupel.dir_audit._open_root_frame") as mock_open:
                for bad_container in ("tests", {"tests"}, {"tests": True}):
                    with self.subTest(bad_container=bad_container), self.assertRaises(ValueError):
                        audit_directory(root, excludes=bad_container)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    audit_directory(root, min_severity="HIGH")  # type: ignore[arg-type]
                mock_open.assert_not_called()

            for bad_pat in ("", "   ", "/", "./", "/**", "**", "a/../b", "bad\x00pat", "line\nbreak"):
                with self.subTest(bad_pat=bad_pat), self.assertRaises(ValueError):
                    audit_directory(root, excludes=(bad_pat,))

    def test_preexisting_symlink_vs_isolated_post_selection_toctou_and_junctions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = Path(tmp) / "_outside"
            outside.mkdir()
            (outside / "secret.py").write_text("exec(x)\n", encoding="utf-8")

            scan_root = root / "proj"
            scan_root.mkdir()
            (scan_root / "clean.py").write_text("def ok():\n    return 1\n", encoding="utf-8")

            # 1. Pre-existing symlinked child dir is skipped cleanly and passes --fail-on
            fake_sym_dir = MagicMock()
            fake_sym_dir.name = "linked_dir"
            fake_sym_dir.is_symlink.return_value = True
            real_scandir = os.scandir

            class _InjectSymScan:
                def __init__(self, target: object) -> None:
                    self._inner = real_scandir(target)  # type: ignore[arg-type]

                def __enter__(self) -> list[object]:
                    return [*list(self._inner.__enter__()), fake_sym_dir]

                def __exit__(self, *exc: object) -> None:
                    self._inner.__exit__(*exc)

            with patch("cupel.dir_audit.os.scandir", side_effect=_InjectSymScan):
                res_pre = audit_directory(scan_root)
            self.assertEqual(res_pre.skipped_symlinks, 1)
            self.assertEqual(res_pre.skipped_errors, 0)
            self.assertFalse(should_fail_audit(res_pre, fail_on=Severity.INFO))

            # 2. Post-selection TOCTOU file swap & identity change (ISOLATED!) MUST fail --fail-on
            with patch(
                "cupel.dir_audit._read_bounded_checked",
                side_effect=SafeReadError("toctou_changed", "TOCTOU swap"),
            ):
                res_toctou = audit_directory(scan_root)
            self.assertEqual(res_toctou.skipped_symlinks, 0)
            self.assertEqual(res_toctou.skipped_errors, 1)
            self.assertEqual(res_toctou.skipped_files[0].code, "toctou_changed")
            self.assertTrue(should_fail_audit(res_toctou, fail_on=Severity.CRITICAL))

            # Direct check: identity change or non-regular replacement on selected file -> toctou_changed
            clean_file = scan_root / "clean.py"
            with self.assertRaises(SafeReadError) as ctx_id:
                _read_bounded_checked(
                    path_str=str(clean_file),
                    dir_fd=None,
                    name="clean.py",
                    max_bytes=1024,
                    expected_identity=(999999, 999999),
                    selected_regular=True,
                )
            self.assertEqual(ctx_id.exception.code, "toctou_changed")

            with (
                patch("cupel.dir_audit.os.fstat", return_value=_fake_stat(stat.S_IFIFO | 0o600)),
                self.assertRaises(SafeReadError) as ctx_nr,
            ):
                _read_bounded_checked(
                    path_str=str(clean_file),
                    dir_fd=None,
                    name="clean.py",
                    max_bytes=1024,
                    expected_identity=None,
                    selected_regular=True,
                )
            self.assertEqual(ctx_nr.exception.code, "toctou_changed")

            # 3. Post-selection child directory ELOOP / change (ISOLATED!) MUST fail --fail-on
            sub = scan_root / "sub"
            sub.mkdir()
            (sub / "ok.py").write_text("x = 1\n", encoding="utf-8")
            if sys.platform == "win32":
                real_lstat = os.lstat
                sub_lstat_calls = 0

                def _swap_sub_lstat(p: str | os.PathLike[str]) -> object:
                    nonlocal sub_lstat_calls
                    if Path(p) == sub:
                        sub_lstat_calls += 1
                        if sub_lstat_calls >= 2:
                            return _fake_stat(stat.S_IFLNK | 0o777)
                    return real_lstat(p)

                with patch("cupel.dir_audit.os.lstat", side_effect=_swap_sub_lstat):
                    res_dir_swap = audit_directory(scan_root)
            else:
                real_open = os.open
                saw_dir_fd = False

                def _eloop_sub_open(path: object, flags: int, *a: object, **kw: object) -> int:
                    nonlocal saw_dir_fd
                    if path == "sub" and "dir_fd" in kw:
                        saw_dir_fd = True
                        raise OSError(errno.ELOOP, "loop")
                    return real_open(path, flags, *a, **kw)  # type: ignore[arg-type]

                with patch("cupel.dir_audit.os.open", side_effect=_eloop_sub_open):
                    res_dir_swap = audit_directory(scan_root)
                self.assertTrue(saw_dir_fd, "POSIX child open must pass dir_fd")
            self.assertEqual(res_dir_swap.skipped_errors, 1)
            self.assertEqual(res_dir_swap.skipped_files[0].code, "toctou_changed")
            self.assertTrue(should_fail_audit(res_dir_swap, fail_on=Severity.CRITICAL))

            # 4. Real Windows NTFS junction tests (root junction + child junction)
            junc_child = scan_root / "junc_child"
            if _try_windows_junction(outside, junc_child):
                res_junc = audit_directory(scan_root)
                self.assertEqual(res_junc.skipped_symlinks, 1)
                self.assertNotIn("junc_child/secret.py", [r.target for r in res_junc.reports])

            junc_root = root / "junc_root"
            if _try_windows_junction(outside, junc_root):
                with self.assertRaises(SafeReadError) as ctx_jr:
                    audit_directory(str(junc_root) + os.sep)  # trailing separator too!
                self.assertEqual(ctx_jr.exception.code, "symlink")

            # End-to-end file AND child-directory identity replacement MUST yield toctou_changed & fail gate
            e2e_root = root / "e2e_ident"
            e2e_root.mkdir()
            (e2e_root / "a.py").write_text("x = 1\n", encoding="utf-8")
            e2e_sub = e2e_root / "sub"
            e2e_sub.mkdir()
            (e2e_sub / "b.py").write_text("y = 2\n", encoding="utf-8")
            # On real Windows NTFS (and POSIX), os.lstat returns non-zero st_ino
            self.assertNotEqual(os.lstat(e2e_root / "a.py").st_ino, 0)
            if sys.platform != "win32":
                self.assertTrue(
                    _supports_dir_fd(), "POSIX must enable dir_fd path (os.rename in supports_dir_fd)"
                )

            real_fstat = os.fstat
            with patch(
                "cupel.dir_audit.os.fstat",
                side_effect=lambda fd: (
                    _fake_stat(stat.S_IFREG | 0o644, ino=123456789, dev=1)
                    if stat.S_ISREG(real_fstat(fd).st_mode)
                    else real_fstat(fd)
                ),
            ):
                res_id_swap = audit_directory(e2e_root)
            self.assertEqual(res_id_swap.skipped_errors, 2)
            self.assertTrue(all(s.code == "toctou_changed" for s in res_id_swap.skipped_files))
            self.assertTrue(should_fail_audit(res_id_swap, fail_on=Severity.CRITICAL))

            # Growing-file unbuffered read charges exc.bytes_read against max_total_bytes
            grow_root = root / "grow"
            grow_root.mkdir()
            (grow_root / "a.py").write_text("x = 1\n" * 4, encoding="utf-8")  # 24 bytes
            (grow_root / "b.py").write_text("y = 2\n" * 4, encoding="utf-8")  # 24 bytes
            real_read = os.read

            def _grow_fstat(fd: int) -> object:
                st = real_fstat(fd)
                if stat.S_ISREG(st.st_mode):
                    return _fake_stat(stat.S_IFREG | 0o644, ino=0, dev=0)
                return st

            with (
                patch("cupel.dir_audit.os.fstat", side_effect=_grow_fstat),
                patch("cupel.dir_audit._resolve_selected_identity", return_value=(False, False, True, None)),
                patch(
                    "cupel.dir_audit.os.read",
                    side_effect=lambda fd, n: b"A" * n if n in (1, 15) else real_read(fd, n),
                ),
            ):
                res_grow = audit_directory(grow_root, max_file_bytes=15, max_total_bytes=16)
            self.assertEqual(res_grow.skipped_too_large, 1)
            self.assertTrue(res_grow.truncated)
            self.assertIn("max_total_bytes", res_grow.truncated_reason or "")

    def test_posix_dir_fd_lifetime_and_deferred_dt_unknown_classification(self) -> None:
        """Verify entry classification runs strictly BEFORE dir_fd is closed (DT_UNKNOWN safe)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.py").write_text("x = 1\n", encoding="utf-8")

            fd_closed = False

            class _DeferredEntry:
                name = "ok.py"

                def is_symlink(self) -> bool:
                    assert not fd_closed, "entry.is_symlink() called AFTER dir_fd closed!"
                    return False

                def is_dir(self, *, follow_symlinks: bool = True) -> bool:
                    assert not fd_closed, "entry.is_dir() called AFTER dir_fd closed!"
                    return False

                def is_file(self, *, follow_symlinks: bool = True) -> bool:
                    assert not fd_closed, "entry.is_file() called AFTER dir_fd closed!"
                    return True

                def stat(self, *, follow_symlinks: bool = True) -> object:
                    assert not fd_closed, "entry.stat() called AFTER dir_fd closed!"
                    return _fake_stat(stat.S_IFREG | 0o644)

            class _FakeScanCtx:
                def __enter__(self) -> list[_DeferredEntry]:
                    return [_DeferredEntry()]

                def __exit__(self, *exc: object) -> None:
                    pass

            opened_fds: set[int] = set()

            def _fake_open(*args: object, **kwargs: object) -> int:
                opened_fds.add(42)
                return 42

            def _fake_close(fd: int) -> None:
                nonlocal fd_closed
                fd_closed = True
                opened_fds.discard(fd)

            with (
                patch("cupel.dir_audit._supports_dir_fd", return_value=True),
                patch("cupel.dir_audit.os.open", side_effect=_fake_open),
                patch(
                    "cupel.dir_audit.os.fstat", return_value=_fake_stat(stat.S_IFDIR | 0o755, ino=1, dev=1)
                ),
                patch("cupel.dir_audit.os.scandir", return_value=_FakeScanCtx()),
                patch("cupel.dir_audit.os.close", side_effect=_fake_close),
                patch(
                    "cupel.dir_audit._read_bounded_checked",
                    return_value=(b"def ok():\n    return 1\n", 23),
                ),
            ):
                res = audit_directory(root)
            self.assertEqual(res.files_scanned, 1)
            self.assertTrue(fd_closed)
            self.assertEqual(opened_fds, set(), "All opened POSIX dir_fds must be closed")

            # Verify FD cleanup even when a mid-walk RuntimeError aborts audit_directory
            fd_closed = False
            opened_fds.clear()
            with (
                patch("cupel.dir_audit._supports_dir_fd", return_value=True),
                patch("cupel.dir_audit.os.open", side_effect=_fake_open),
                patch(
                    "cupel.dir_audit.os.fstat", return_value=_fake_stat(stat.S_IFDIR | 0o755, ino=1, dev=1)
                ),
                patch("cupel.dir_audit.os.scandir", return_value=_FakeScanCtx()),
                patch("cupel.dir_audit.os.close", side_effect=_fake_close),
                patch("cupel.dir_audit._read_bounded_checked", side_effect=RuntimeError("boom")),
                self.assertRaises(RuntimeError),
            ):
                audit_directory(root)
            self.assertEqual(opened_fds, set(), "POSIX dir_fd leaked after mid-walk exception")

    def test_budgets_max_entries_max_total_bytes_max_depth_and_skipped_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Exact-boundary max_entries=1 with 1 empty subdir MUST NOT falsely truncate!
            one_empty = Path(tmp) / "exact_one"
            one_empty.mkdir()
            (one_empty / "empty_sub").mkdir()
            res_exact = audit_directory(one_empty, max_entries=1)
            self.assertFalse(res_exact.truncated)
            self.assertFalse(should_fail_audit(res_exact, fail_on=Severity.CRITICAL))

            # High fan-out empty dirs bounded by max_entries
            for i in range(12):
                (root / f"empty_{i:02d}").mkdir()
            res_entries = audit_directory(root, max_entries=5)
            self.assertTrue(res_entries.truncated)
            self.assertIn("max_entries", res_entries.truncated_reason or "")
            self.assertTrue(should_fail_audit(res_entries, fail_on=Severity.CRITICAL))

            # should_fail_audit rejects fail_on weaker than result.min_severity
            res_hi = audit_directory(one_empty, min_severity=Severity.HIGH)
            with self.assertRaises(ValueError):
                should_fail_audit(res_hi, fail_on=Severity.MEDIUM)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n" * 10, encoding="utf-8")  # 60 bytes
            (root / "b.py").write_text("y = 2\n" * 10, encoding="utf-8")  # 60 bytes
            res_tb = audit_directory(root, max_total_bytes=80)
            self.assertEqual(res_tb.files_scanned, 1)
            self.assertTrue(res_tb.truncated)
            self.assertIn("max_total_bytes", res_tb.truncated_reason or "")
            self.assertTrue(should_fail_audit(res_tb, fail_on=Severity.CRITICAL))

            # Multiple truncation reasons preserved (0_sub hits max_depth, then b.py hits max_files)
            a_sub = root / "0_sub"
            a_sub.mkdir()
            (a_sub / "deep.py").write_text("z = 3\n", encoding="utf-8")
            (root / "c.py").write_text("w = 4\n", encoding="utf-8")
            res_multi = audit_directory(root, max_depth=0, max_files=1)
            self.assertIn("max_depth", res_multi.truncated_reason or "")
            self.assertIn("max_files", res_multi.truncated_reason or "")

        # Skipped details capped at _MAX_AUDIT_SKIPPED_DETAILS while exact counter preserved
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_oversized = _MAX_AUDIT_SKIPPED_DETAILS + 10
            for i in range(n_oversized):
                (root / f"big_{i:03d}.py").write_text("x = 1\n" * 5, encoding="utf-8")
            res_cap = audit_directory(root, max_file_bytes=10)
            self.assertEqual(res_cap.skipped_too_large, n_oversized)
            self.assertEqual(len(res_cap.skipped_files), _MAX_AUDIT_SKIPPED_DETAILS)

    def test_active_ancestor_cycle_vs_aliased_directories_with_different_excludes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "alias_a"
            b = root / "alias_b"
            a.mkdir()
            b.mkdir()
            (a / "target.py").write_text("exec(code, {})\n", encoding="utf-8")
            (b / "target.py").write_text("exec(code, {})\n", encoding="utf-8")

            # Simulate alias_a and alias_b having identical (st_dev, st_ino):
            # excluding alias_a/target.py MUST NOT suppress alias_b/target.py!
            shared_st = _fake_stat(stat.S_IFDIR | 0o755, ino=7777, dev=9)
            real_lstat = os.lstat
            real_fstat = os.fstat

            if sys.platform == "win32":
                with patch(
                    "cupel.dir_audit.os.lstat",
                    side_effect=lambda p: shared_st if Path(p) in (a, b) else real_lstat(p),
                ):
                    res = audit_directory(root, excludes=("alias_a/target.py",))
            else:
                orig_open = os.open
                alias_fds: set[int] = set()

                def _track_open(p: object, flags: int, *args: object, **kw: object) -> int:
                    fd = orig_open(p, flags, *args, **kw)  # type: ignore[arg-type]
                    if p in ("alias_a", "alias_b"):
                        alias_fds.add(fd)
                    return fd

                def _alias_resolve(
                    entry: os.DirEntry[str], full_path: str
                ) -> tuple[bool, bool, bool, tuple[int, int] | None]:
                    if entry.name in ("alias_a", "alias_b"):
                        return False, True, False, (9, 7777)
                    return _resolve_selected_identity(entry, full_path)

                with (
                    patch("cupel.dir_audit.os.open", side_effect=_track_open),
                    patch("cupel.dir_audit._resolve_selected_identity", side_effect=_alias_resolve),
                    patch(
                        "cupel.dir_audit.os.fstat",
                        side_effect=lambda fd: shared_st if fd in alias_fds else real_fstat(fd),
                    ),
                ):
                    res = audit_directory(root, excludes=("alias_a/target.py",))
            self.assertEqual([r.target for r in res.reports], ["alias_b/target.py"])

            # True ancestor cycle (child matches root identity) MUST be detected and mark truncated
            real_root_id = _fake_stat(stat.S_IFDIR | 0o755, ino=8888, dev=9)
            if sys.platform == "win32":
                with patch(
                    "cupel.dir_audit.os.lstat",
                    side_effect=lambda p: real_root_id if Path(p) in (root, a) else real_lstat(p),
                ):
                    res_cyc = audit_directory(root)
            else:

                def _cycle_resolve(
                    entry: os.DirEntry[str], full_path: str
                ) -> tuple[bool, bool, bool, tuple[int, int] | None]:
                    if entry.name == "alias_a":
                        return False, True, False, (9, 8888)
                    return _resolve_selected_identity(entry, full_path)

                def _cycle_fstat(fd: int) -> object:
                    st = real_fstat(fd)
                    if stat.S_ISDIR(st.st_mode):
                        return real_root_id
                    return st

                with (
                    patch("cupel.dir_audit._resolve_selected_identity", side_effect=_cycle_resolve),
                    patch("cupel.dir_audit.os.fstat", side_effect=_cycle_fstat),
                ):
                    res_cyc = audit_directory(root)
            self.assertTrue(res_cyc.truncated)
            self.assertIn("cycle", (res_cyc.truncated_reason or "").lower())

    def test_trailing_slash_symlink_root_and_root_eloop_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            real.mkdir()
            (real / "vuln.py").write_text("exec(code, {})\n", encoding="utf-8")

            sym = root / "sym_root"
            if _try_symlink(real, sym, target_is_directory=True):
                with self.assertRaises(SafeReadError) as ctx_tr:
                    audit_directory(str(sym) + os.sep)
                self.assertEqual(ctx_tr.exception.code, "symlink")

            # Mocked root-level ELOOP AND Linux symlink-ENOTDIR both raise SafeReadError("symlink")
            with (
                patch("cupel.dir_audit._supports_dir_fd", return_value=True),
                patch("cupel.dir_audit.os.open", side_effect=OSError(errno.ELOOP, "Too many symlinks")),
                self.assertRaises(SafeReadError) as ctx_eloop,
            ):
                audit_directory(real)
            self.assertEqual(ctx_eloop.exception.code, "symlink")

            with (
                patch("cupel.dir_audit._supports_dir_fd", return_value=True),
                patch("cupel.dir_audit.os.open", side_effect=OSError(errno.ENOTDIR, "Not a directory")),
                patch("cupel.dir_audit.os.lstat", return_value=_fake_stat(stat.S_IFLNK | 0o777)),
                self.assertRaises(SafeReadError) as ctx_enotdir_sym,
            ):
                audit_directory(real)
            self.assertEqual(ctx_enotdir_sym.exception.code, "symlink")

            # Parse error inside directory fails --fail-on
            (real / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            res = audit_directory(real)
            self.assertEqual(res.parse_errors, 1)
            self.assertTrue(should_fail_audit(res, fail_on=Severity.CRITICAL))

            # Helper coverage for invalid bounds
            for kwargs in (
                {"max_files": 0},
                {"max_files": True},
                {"max_depth": -1},
                {"max_depth": 200},
                {"max_file_bytes": 0},
                {"max_entries": 0},
                {"max_total_bytes": 0},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    audit_directory(real, **kwargs)  # type: ignore[arg-type]

            with self.assertRaises(ValueError):
                audit_directory("bad\x00dir")
            with self.assertRaises(FileNotFoundError):
                audit_directory(root / "missing")
            with self.assertRaises(NotADirectoryError):
                audit_directory(real / "vuln.py")


class TestSafeAtomicOutJson(unittest.TestCase):
    def test_out_json_refuses_reserved_names_fifo_symlink_parent_and_preserves_hardlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Reserved Windows device names refused
            for bad_out in (
                root / "CON",
                root / "CON.json",
                root / "sub" / "NUL.json",
                Path("bad\x00.json"),
                Path("   "),
                str(root) + os.sep,
                "foo/.",
                "foo/..",
            ):
                with self.subTest(bad_out=bad_out), self.assertRaises(ValueError):
                    validate_output_json_path(bad_out)
            with self.assertRaises(SafeReadError) as ctx_dir_out:
                validate_output_json_path(root)
            self.assertEqual(ctx_dir_out.exception.code, "not_regular")

            # 2. Hard-link alias preservation (atomic replace must NOT mutate alias inode)
            dest = root / "report.json"
            dest.write_text('{"old": true}', encoding="utf-8")
            alias = root / "alias.json"
            os.link(dest, alias)
            write_json_bytes_atomic_safe(dest, b'{"new": true}')
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), {"new": True})
            self.assertEqual(json.loads(alias.read_text(encoding="utf-8")), {"old": True})

            # 3. Existing FIFO refused without blocking (real on POSIX + mocked cross-platform)
            fifo_path = root / "my.fifo"
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo_path)
                with self.assertRaises(SafeReadError) as ctx_fifo:
                    write_json_bytes_atomic_safe(fifo_path, b"{}")
                self.assertEqual(ctx_fifo.exception.code, "not_regular")
                self.assertTrue(stat.S_ISFIFO(os.lstat(fifo_path).st_mode))
            else:
                real_lstat = os.lstat
                with (
                    patch(
                        "cupel.dir_audit.os.lstat",
                        side_effect=lambda p: (
                            _fake_stat(stat.S_IFIFO | 0o600) if Path(p) == fifo_path else real_lstat(p)
                        ),
                    ),
                    self.assertRaises(SafeReadError) as ctx_mfifo,
                ):
                    validate_output_json_path(fifo_path)
                self.assertEqual(ctx_mfifo.exception.code, "not_regular")

            # 4. Symlinked/junctioned parent directory (existing AND non-existent child) refused
            victim = root / "victim"
            victim.mkdir()
            junc_parent = root / "junc_parent"
            if _try_windows_junction(victim, junc_parent) or _try_symlink(
                victim, junc_parent, target_is_directory=True
            ):
                with self.assertRaises(SafeReadError) as ctx_jp:
                    write_json_bytes_atomic_safe(junc_parent / "new_sub" / "out.json", b"{}")
                self.assertEqual(ctx_jp.exception.code, "symlink")
                self.assertFalse((victim / "new_sub").exists())

            # Mocked parent symlink refusal (runs on every platform)
            sym_parent = root / "sym_parent"
            real_lstat = os.lstat
            with (
                patch(
                    "cupel.dir_audit.os.lstat",
                    side_effect=lambda p: (
                        _fake_stat(stat.S_IFLNK | 0o777) if Path(p) == sym_parent else real_lstat(p)
                    ),
                ),
                self.assertRaises(SafeReadError) as ctx_sp,
            ):
                validate_output_json_path(sym_parent / "new_sub" / "out.json")
            self.assertEqual(ctx_sp.exception.code, "symlink")

            # 5. Direct symlink leaf refusal preserves target file unmodified
            target = root / "precious.json"
            target.write_text('{"keep": 1}', encoding="utf-8")
            sym_leaf = root / "sym_leaf.json"
            if _try_symlink(target, sym_leaf):
                with self.assertRaises(SafeReadError):
                    write_json_bytes_atomic_safe(sym_leaf, b'{"clobber": 2}')
                self.assertEqual(target.read_text(encoding="utf-8"), '{"keep": 1}')

            # Cross-platform reparse-tag check
            self.assertTrue(is_link_or_junction_stat(_fake_stat(stat.S_IFDIR, reparse_tag=0xA0000003)))  # type: ignore[arg-type]
            # Verify non-leading '..' fails eagerly WITHOUT creating phantom dir
            phantom = root / "nonexistent" / ".." / "target.json"
            with self.assertRaises(ValueError):
                validate_output_json_path(phantom)
            self.assertFalse((root / "nonexistent").exists())

            # Mocked POSIX segment-by-segment parent walk: allows macOS /tmp (no O_NOFOLLOW), requires it on sub
            seen_calls: list[tuple[str, int]] = []
            fd_seq = iter((10, 11, 12))
            closed_fds: list[int] = []
            nofollow_bit = 0x20000

            def _mac_open(seg: str, flags: int, *args: object, **kw: object) -> int:
                seen_calls.append((seg, flags))
                return next(fd_seq)

            with (
                patch("cupel.dir_audit.sys.platform", "darwin"),
                patch("cupel.dir_audit.os.O_NOFOLLOW", nofollow_bit, create=True),
                patch("cupel.dir_audit.os.open", side_effect=_mac_open),
                patch("cupel.dir_audit.os.close", side_effect=closed_fds.append),
                patch.object(Path, "is_absolute", return_value=True),
            ):
                out_fd = _open_or_create_parent_fd_posix(Path("/tmp/sub"))
            self.assertEqual(out_fd, 12)
            self.assertEqual(closed_fds, [10, 11])
            self.assertEqual([c[0] for c in seen_calls], ["/", "tmp", "sub"])
            self.assertEqual(seen_calls[1][1] & nofollow_bit, 0, "macOS top-level /tmp must omit O_NOFOLLOW")
            self.assertNotEqual(seen_calls[2][1] & nofollow_bit, 0, "sub below /tmp must enforce O_NOFOLLOW")

            # Mid-segment ELOOP, Linux symlink-ENOTDIR, and post-mkdir ELOOP race all raise SafeReadError("symlink")
            for mode in ("eloop", "enotdir_sym", "post_mkdir_eloop"):
                closed_fds.clear()
                fd_seq_m = iter((20, 21))
                mkdir_calls = 0

                def _race_open(
                    seg: str,
                    flags: int,
                    *args: object,
                    _mode: str = mode,
                    _seq: object = fd_seq_m,
                    **kw: object,
                ) -> int:
                    nonlocal mkdir_calls
                    if seg == "sym_mid":
                        if _mode == "eloop":
                            raise OSError(errno.ELOOP, "loop")
                        if _mode == "enotdir_sym":
                            raise OSError(errno.ENOTDIR, "not a dir")
                        if mkdir_calls == 0:
                            mkdir_calls += 1
                            raise FileNotFoundError("missing")
                        raise OSError(errno.ELOOP, "raced symlink")
                    return int(next(_seq))  # type: ignore[call-overload]

                with (
                    self.subTest(mode=mode),
                    patch("cupel.dir_audit.os.open", side_effect=_race_open),
                    patch("cupel.dir_audit.os.mkdir", side_effect=FileExistsError("raced")),
                    patch(
                        "cupel.dir_audit.os.stat",
                        return_value=_fake_stat(stat.S_IFLNK | 0o777),
                    ),
                    patch("cupel.dir_audit.os.close", side_effect=closed_fds.append),
                    self.assertRaises(SafeReadError) as ctx_p,
                ):
                    _atomic_publish_posix(Path("a/sym_mid/c"), "x.json", b"{}")
                self.assertEqual(ctx_p.exception.code, "symlink")
                self.assertEqual(closed_fds, [20, 21])

            # _read_bounded_checked ELOOP guard coverage
            with (
                patch("cupel.dir_audit.os.open", side_effect=OSError(errno.ELOOP, "loop")),
                self.assertRaises(SafeReadError) as ctx_r,
            ):
                _read_bounded_checked(
                    path_str=None,
                    dir_fd=3,
                    name="x.py",
                    max_bytes=100,
                    expected_identity=None,
                    selected_regular=True,
                )
            self.assertEqual(ctx_r.exception.code, "toctou_changed")
            self.assertIsNotNone(read_regular_file_bounded)


class TestCliAuditDirectoryAndGating(unittest.TestCase):
    def test_cli_audit_directory_text_json_out_json_control_escape_and_fail_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clean.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
            (root / "medium_only.py").write_text(
                "def evaluate(x):\n    return {'score': float(x)}\n",
                encoding="utf-8",
            )
            (root / "vuln.py").write_text(
                "def evaluate(code):\n    exec(code, {})\n    return {'score': 1.0}\n",
                encoding="utf-8",
            )
            (root / "tests").mkdir()
            (root / "tests" / "test_vuln.py").write_text("exec(code, {})\n", encoding="utf-8")
            out_json = root / "out" / "audit.json"

            # Text-only output MUST NOT call to_dict()
            with patch.object(DirectoryAuditResult, "to_dict", side_effect=AssertionError("no to_dict")):
                buf_txt = io.StringIO()
                with redirect_stdout(buf_txt):
                    rc_txt = cli.main(["audit", str(root), "--exclude", "tests", "--format", "text"])
            self.assertEqual(rc_txt, 0)
            self.assertIn("CUPEL L1 Directory Audit:", buf_txt.getvalue())

            # --out-json + --min-severity HIGH
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "audit",
                        str(root),
                        "--exclude",
                        "tests",
                        "--min-severity",
                        "HIGH",
                        "--format",
                        "text",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            written = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(written["files_scanned"], 3)
            self.assertEqual(written["files_with_findings"], 1)

            # Finding strictly BELOW --fail-on threshold passes with exit code 0!
            buf_below = io.StringIO()
            with redirect_stdout(buf_below):
                rc_below = cli.main(
                    [
                        "audit",
                        str(root),
                        "--exclude",
                        "tests",
                        "--exclude",
                        "vuln.py",
                        "--fail-on",
                        "HIGH",
                    ]
                )
            self.assertEqual(rc_below, 0)

            # --fail-on HIGH fails with exit code 1 when CRITICAL exists
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = cli.main(
                    [
                        "audit",
                        str(root),
                        "--exclude",
                        "tests",
                        "--min-severity",
                        "HIGH",
                        "--fail-on",
                        "HIGH",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_fail, 1)
            self.assertEqual(json.loads(buf_fail.getvalue())["counts_by_severity"]["CRITICAL"], 1)

            # --no-default-excludes and --max-depth via CLI
            (root / ".venv").mkdir()
            (root / ".venv" / "hidden.py").write_text("exec(x)\n", encoding="utf-8")
            buf_nd = io.StringIO()
            with redirect_stdout(buf_nd):
                rc_nd = cli.main(["audit", str(root), "--no-default-excludes", "--format", "json"])
            self.assertEqual(rc_nd, 0)
            self.assertTrue(
                any(r["target"] == ".venv/hidden.py" for r in json.loads(buf_nd.getvalue())["reports"])
            )

            buf_md = io.StringIO()
            with redirect_stdout(buf_md):
                rc_md = cli.main(["audit", str(root), "--max-depth", "0", "--fail-on", "CRITICAL"])
            self.assertEqual(rc_md, 1)
            self.assertIn("TRUNCATED", buf_md.getvalue())

            # Control-character escaping prevents log line injection in text output
            fake_res = DirectoryAuditResult(
                root="root\nFORGED_LINE\x1b[31m",
                l1_version=L1_VERSION,
                min_severity="INFO",
                skipped_errors=1,
            )
            fake_res.skipped_files.append(SkippedEntry("evil\nINJECTED.py", "io_error", "msg\r\nEXTRA"))
            buf_esc = io.StringIO()
            with redirect_stdout(buf_esc):
                cli._print_dir_audit_text(fake_res)
            rendered = buf_esc.getvalue()
            self.assertNotIn("\nFORGED_LINE", rendered)
            self.assertNotIn("\nINJECTED.py", rendered)
            self.assertIn("\\x0aFORGED_LINE\\x1b[31m", rendered)
            self.assertIn("evil\\x0aINJECTED.py", rendered)

    def test_cli_audit_single_file_json_errors_and_parse_vs_runtime_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vuln = root / "vuln.py"
            vuln.write_text("def evaluate(c):\n    exec(c, {})\n", encoding="utf-8")
            clean = root / "clean.py"
            clean.write_text("def ok():\n    return 1\n", encoding="utf-8")

            # Command-time error under --format json emits valid JSON error payload & exit 1
            buf_jerr = io.StringIO()
            with redirect_stdout(buf_jerr):
                rc_jerr = cli.main(["audit", str(root / "missing.py"), "--format", "json"])
            self.assertEqual(rc_jerr, 1)
            self.assertIn("error", json.loads(buf_jerr.getvalue()))

            # Out-of-range integer -> command-time exit 1
            buf_oor = io.StringIO()
            with redirect_stdout(buf_oor):
                rc_oor = cli.main(["audit", str(clean), "--max-files", "0"])
            self.assertEqual(rc_oor, 1)

            # Parse-time invalid int token / severity -> argparse SystemExit(2)
            for bad_argv in (
                ["audit", str(clean), "--max-files", "notanint"],
                ["audit", str(clean), "--min-severity", "BOGUS"],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx_se:
                    cli.main(bad_argv)
                self.assertEqual(ctx_se.exception.code, 2)

            # --fail-on < --min-severity -> exit 1
            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                rc_bad = cli.main(["audit", str(clean), "--min-severity", "CRITICAL", "--fail-on", "MEDIUM"])
            self.assertEqual(rc_bad, 1)

            # Single-file --fail-on HIGH fails on CRITICAL and passes on clean
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["audit", str(vuln), "--fail-on", "HIGH"]), 1)
                self.assertEqual(cli.main(["audit", str(clean), "--fail-on", "HIGH"]), 0)

            # Eager --out-json validation fails BEFORE scanning directory (reserved name AND trailing slash!)
            with patch("cupel.cli.audit_directory") as mock_scan:
                buf_eag = io.StringIO()
                with redirect_stdout(buf_eag):
                    rc_eag = cli.main(["audit", str(root), "--out-json", str(root / "CON.json")])
                self.assertEqual(rc_eag, 1)
                mock_scan.assert_not_called()

                newdir_slash = str(root / "newdir") + os.sep
                buf_tr = io.StringIO()
                with redirect_stdout(buf_tr):
                    rc_tr = cli.main(["audit", str(clean), "--out-json", newdir_slash])
                self.assertEqual(rc_tr, 1)
                self.assertFalse((root / "newdir").exists())

                # Empty target string MUST fail closed (NOT silently audit CWD via Path("") -> Path("."))
                buf_empty = io.StringIO()
                with redirect_stdout(buf_empty):
                    rc_empty = cli.main(["audit", ""])
                self.assertEqual(rc_empty, 1)
                mock_scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
