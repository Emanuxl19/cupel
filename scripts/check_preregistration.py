"""Verify the public pre-registration of frozen holdouts (stdlib only; needs full git history).

For every ``corpus/*.json`` that declares ``preregistration_commit``:

(a) the commit is a full 40-character sha that exists and is an ancestor of HEAD;
(b) the corpus file at that commit has no ``recorded_first_run`` (the run was recorded later);
(c) the case list at that commit, and the current case list, hash to ``frozen_cases_sha256``;
(d) when the corpus names its frozen auditor (``static_auditor.sha256_lf_normalised``), ``src/cupel/static_audit.py``
    at that commit has that sha256 (LF line endings).

A push of the pre-registration commit to the public repository, before the run, is the third-party timestamp; this
script checks the order inside the history. Exit status 0 when every check passes, 1 otherwise.

Usage: python scripts/check_preregistration.py [--repo PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

_FULL_SHA = re.compile(r"\A[0-9a-f]{40}\Z")
_AUDITOR_PATH = "src/cupel/static_audit.py"


def cases_sha256(cases: object) -> str:
    """sha256 of the canonical case list (same convention as every frozen corpus in this repository)."""
    return hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is not available")
    return subprocess.run([git, *args], cwd=repo, capture_output=True, timeout=60, check=False)


def _check_commit_contents(repo: Path, rel: str, sha: str, data: dict[str, object]) -> list[str]:
    errors: list[str] = []
    shown = _git(repo, "show", f"{sha}:{rel}")
    if shown.returncode != 0:
        return [f"{rel}: the corpus does not exist at pre-registration commit {sha}"]
    old = json.loads(shown.stdout.decode("utf-8"))
    expected = data.get("frozen_cases_sha256")
    if "recorded_first_run" in old:
        errors.append(
            f"{rel}: the corpus at {sha} already has recorded_first_run (the run is not after the freeze)"
        )
    if old.get("frozen_cases_sha256") != expected or cases_sha256(old.get("cases")) != expected:
        errors.append(f"{rel}: the cases at the pre-registration commit do not hash to frozen_cases_sha256")
    auditor = old.get("static_auditor")
    frozen_auditor = auditor.get("sha256_lf_normalised") if isinstance(auditor, dict) else None
    if frozen_auditor is not None:
        blob = _git(repo, "show", f"{sha}:{_AUDITOR_PATH}")
        digest = (
            hashlib.sha256(blob.stdout.replace(b"\r\n", b"\n")).hexdigest() if blob.returncode == 0 else None
        )
        if digest != frozen_auditor:
            errors.append(f"{rel}: {_AUDITOR_PATH} at the pre-registration commit is not the frozen auditor")
    return errors


def check_corpus(repo: Path, rel: str, data: dict[str, object]) -> list[str]:
    sha = data.get("preregistration_commit")
    if not isinstance(sha, str) or not _FULL_SHA.match(sha):
        return [f"{rel}: preregistration_commit must be a full 40-character lowercase sha"]
    if _git(repo, "cat-file", "-e", f"{sha}^{{commit}}").returncode != 0:
        return [f"{rel}: pre-registration commit {sha} does not exist in this clone"]
    errors: list[str] = []
    if _git(repo, "merge-base", "--is-ancestor", sha, "HEAD").returncode != 0:
        errors.append(f"{rel}: pre-registration commit {sha} is not an ancestor of HEAD")
    errors += _check_commit_contents(repo, rel, sha, data)
    if cases_sha256(data.get("cases")) != data.get("frozen_cases_sha256"):
        errors.append(
            f"{rel}: the current cases do not hash to frozen_cases_sha256 (edited after the freeze)"
        )
    return errors


def check_repository(repo: Path) -> list[str]:
    errors: list[str] = []
    for path in sorted((repo / "corpus").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "preregistration_commit" in data:
            errors += check_corpus(repo, path.relative_to(repo).as_posix(), data)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="repository root (default: current directory)")
    repo = Path(parser.parse_args(argv).repo).resolve()
    top = _git(repo, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.decode("utf-8").strip()).resolve() != repo:
        print(f"FAIL: {repo} is not the root of a git repository", file=sys.stderr)
        return 1
    shallow = _git(repo, "rev-parse", "--is-shallow-repository")
    if shallow.stdout.strip() == b"true":
        print(
            "FAIL: shallow clone; the pre-registration check needs full history (fetch-depth: 0)",
            file=sys.stderr,
        )
        return 1
    errors = check_repository(repo)
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    if not errors:
        print("Pre-registration check: OK")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
