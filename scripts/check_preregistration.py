"""Verify the public pre-registration of frozen holdouts (stdlib only; needs full git history).

``corpus/preregistrations.json`` lists every pre-registered corpus with its pre-registration commit, repository and
branch. Every snapshot of that file on the branch must keep every earlier entry unchanged (append-only), and a corpus
that declares ``preregistration_commit`` without an entry is an error. For every entry:

1. the corpus exists, is a JSON object, names the same commit, has inline case sources, and its case list (now and at
   that commit) hashes to ``frozen_cases_sha256``;
2. the commit is a full sha on the first-parent history of HEAD (pushed to the branch, not merged in from elsewhere);
3. the corpus at that commit has no ``recorded_first_run``, and its frozen identity and benchmark policy (suite name,
   split, blind versions, GO #3 applicability, regression floor, exclusions, auditor) are unchanged since;
4. the auditor is bound: ``src/cupel/static_audit.py`` at that commit has the declared git blob and LF sha256, and the
   declared freeze commit is an ancestor with the same blob;
5. once a run is recorded it is permanent (the first committed record and timestamp stay identical in every later
   snapshot of the branch and in the working copy), it names the same auditor blob, its counts are non-negative
   integers that add up to the frozen label totals, any recall / FPR / GO #3 / Wilson interval it states agrees with
   those counts, ``corpus/l1-versions.json`` lists the corpus under the auditor's exact version, and the CI run created
   by the push (``preregistration_timestamp``) precedes ``run_at``.

Histories are read commit by commit along the first-parent chain of HEAD (no path-limited ``git log``, whose history
simplification can skip commits), every comparison is type-strict (canonical JSON), and any git read error fails.

``--verify-remote`` (used in CI) also asks the GitHub API that the CI run has the declared id, ran in the registered
repository on a push of exactly that commit to the registered branch, was created at the declared time, and that the
repository is public now. GitHub's run record makes the publication time independently checkable. The API reports
today's visibility, not the visibility at the time, and that no private run happened earlier remains the author's
attestation.

Exit status 0 when every check passes, 1 otherwise.

Usage: python scripts/check_preregistration.py [--repo PATH] [--verify-remote]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REGISTRY = "corpus/preregistrations.json"
AUDITOR = "src/cupel/static_audit.py"
L1_REGISTRY = "corpus/l1-versions.json"
POLICY_KEYS = (
    "suite_name",
    "split",
    "blind_for_l1_versions",
    "go3_applicable",
    "regression_floor",
    "excluded_cases",
)
RECORD_KEYS = ("recorded_first_run", "preregistration_timestamp")
SEVERITIES = ("MEDIUM", "HIGH", "CRITICAL", "LOW", "INFO")
_SHA40 = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA64 = re.compile(r"\A[0-9a-f]{64}\Z")
_UTC = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
_CORPUS_PATH = re.compile(r"\Acorpus/[A-Za-z0-9._-]+\.json\Z")
_REPOSITORY = re.compile(r"\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
_BRANCH = re.compile(r"\A[A-Za-z0-9._/-]+\Z")
_VERSION = re.compile(r"\Av(\d+\.\d+)\Z")
_WILSON_Z_95 = 1.959963984540054
_TOLERANCE = 5e-5


class CheckError(Exception):
    """A pre-registration check failed; the message says which and why."""


def cases_sha256(cases: object) -> str:
    """sha256 of the canonical case list (same convention as every frozen corpus in this repository)."""
    return hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise CheckError(message)


def _canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _same_field(a: dict[str, object], b: dict[str, object], key: str) -> bool:
    """Type-strict equality of one field (absent stays absent; 1 is not true)."""
    return (key in a) == (key in b) and (key not in a or _canon(a[key]) == _canon(b[key]))


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    git = shutil.which("git")
    if git is None:
        raise CheckError("git is not available")
    return subprocess.run([git, *args], cwd=repo, capture_output=True, timeout=120, check=False)


def _git_out(repo: Path, *args: str) -> str | None:
    res = _git(repo, *args)
    return res.stdout.decode("utf-8").strip() if res.returncode == 0 else None


def _git_required(repo: Path, *args: str) -> str:
    out = _git_out(repo, *args)
    _require(out is not None, f"git {' '.join(args[:2])} failed; the history cannot be verified")
    assert out is not None
    return out


def _first_parent_commits(repo: Path, rev_range: str) -> list[str]:
    return _git_required(repo, "rev-list", "--first-parent", "--reverse", rev_range).split()


def _read_at(repo: Path, commit: str, path: str) -> bytes | None:
    """File bytes at ``commit``; None only when the path is confirmed absent there. Any git error fails closed."""
    listed = _git(repo, "ls-tree", "--name-only", commit, "--", path)
    _require(listed.returncode == 0, f"git ls-tree failed at {commit[:12]}; the history cannot be verified")
    if not listed.stdout.strip():
        return None
    shown = _git(repo, "show", f"{commit}:{path}")
    _require(
        shown.returncode == 0, f"git show {path} failed at {commit[:12]}; the history cannot be verified"
    )
    return shown.stdout


def _json_object(raw: bytes | str, where: str) -> dict[str, object]:
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise CheckError(f"{where}: invalid JSON ({exc})") from exc
    _require(isinstance(data, dict), f"{where}: top level must be a JSON object")
    return data  # type: ignore[no-any-return]


def _utc(value: object, where: str) -> datetime:
    _require(
        isinstance(value, str) and bool(_UTC.match(value)),
        f"{where}: expected a UTC time like 2026-01-31T12:00:00Z",
    )
    assert isinstance(value, str)
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise CheckError(f"{where}: impossible date {value!r}") from exc


def _registered_entries(snapshot: dict[str, object], where: str) -> dict[str, dict[str, object]]:
    entries = snapshot.get("registered")
    _require(isinstance(entries, dict), f"{where}: 'registered' must be an object")
    assert isinstance(entries, dict)
    for rel, entry in entries.items():
        _require(bool(_CORPUS_PATH.match(rel)), f"{where}: bad corpus path {rel!r}")
        _require(isinstance(entry, dict), f"{where}: entry for {rel} must be an object")
        assert isinstance(entry, dict)
        sha, repository, branch = (
            entry.get("preregistration_commit"),
            entry.get("repository"),
            entry.get("branch"),
        )
        _require(isinstance(sha, str) and bool(_SHA40.match(sha)), f"{where}: {rel} needs a full commit sha")
        _require(
            isinstance(repository, str) and bool(_REPOSITORY.match(repository)),
            f"{where}: bad repository for {rel}",
        )
        _require(isinstance(branch, str) and bool(_BRANCH.match(branch)), f"{where}: bad branch for {rel}")
    return entries  # type: ignore[return-value]


def _check_registry_history(repo: Path, current: dict[str, dict[str, object]]) -> None:
    """Every first-parent snapshot keeps every entry of the snapshot before it, unchanged; so does the working copy."""
    previous: dict[str, dict[str, object]] = {}
    for commit in _first_parent_commits(repo, "HEAD"):
        raw = _read_at(repo, commit, REGISTRY)
        where = f"{REGISTRY}@{commit[:12]}"
        snapshot = {} if raw is None else _registered_entries(_json_object(raw, where), where)
        for rel, entry in previous.items():
            _require(
                rel in snapshot and _canon(snapshot[rel]) == _canon(entry),
                f"{REGISTRY}: entry {rel} was removed or changed at {commit[:12]}",
            )
        previous = snapshot
    for rel, entry in previous.items():
        _require(
            rel in current and _canon(current[rel]) == _canon(entry),
            f"{REGISTRY}: entry {rel} was removed or changed after it was committed",
        )


def _check_frozen_shape(data: dict[str, object], where: str) -> dict[str, object]:
    cases = data.get("cases")
    _require(isinstance(cases, list) and bool(cases), f"{where}: needs a non-empty case list")
    assert isinstance(cases, list)
    for case in cases:
        _require(
            isinstance(case, dict)
            and isinstance(case.get("source"), str)
            and bool(case["source"].strip())
            and case.get("expected") in ("VULN", "SAFE"),
            f"{where}: every case needs an inline, non-empty source and a VULN/SAFE label",
        )
    digest = data.get("frozen_cases_sha256")
    _require(
        isinstance(digest, str) and bool(_SHA64.match(digest)),
        f"{where}: frozen_cases_sha256 is not a sha256",
    )
    _require(cases_sha256(cases) == digest, f"{where}: cases do not hash to frozen_cases_sha256")
    auditor = data.get("static_auditor")
    _require(isinstance(auditor, dict), f"{where}: static_auditor is missing")
    assert isinstance(auditor, dict)
    _require(
        isinstance(auditor.get("version"), str) and bool(_VERSION.match(auditor["version"])),
        f"{where}: static_auditor.version must look like v0.4",
    )
    blob, lf = auditor.get("git_blob"), auditor.get("sha256_lf_normalised")
    _require(isinstance(blob, str) and bool(_SHA40.match(blob)), f"{where}: bad git_blob")
    _require(isinstance(lf, str) and bool(_SHA64.match(lf)), f"{where}: bad sha256_lf_normalised")
    _require(
        isinstance(auditor.get("last_changed_in_commit"), str), f"{where}: last_changed_in_commit is missing"
    )
    return auditor


def _check_auditor_binding(repo: Path, sha: str, auditor: dict[str, object], where: str) -> None:
    blob = _git_out(repo, "rev-parse", f"{sha}:{AUDITOR}")
    _require(
        blob == auditor["git_blob"],
        f"{where}: {AUDITOR} at the pre-registration commit is not the frozen blob",
    )
    raw = _read_at(repo, sha, AUDITOR) or b""
    lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    _require(lf == auditor["sha256_lf_normalised"], f"{where}: auditor sha256 mismatch")
    freeze = _git_out(repo, "rev-parse", "--verify", f"{auditor['last_changed_in_commit']}^{{commit}}")
    _require(freeze is not None, f"{where}: freeze commit {auditor['last_changed_in_commit']} does not exist")
    assert freeze is not None
    _require(
        _git(repo, "merge-base", "--is-ancestor", freeze, sha).returncode == 0,
        f"{where}: the freeze commit is not an ancestor of the pre-registration commit",
    )
    _require(
        _git_out(repo, "rev-parse", f"{freeze}:{AUDITOR}") == auditor["git_blob"],
        f"{where}: {AUDITOR} at the freeze commit is not the frozen blob",
    )


def _wilson(successes: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson interval, the same formula as cupel.metrics.wilson_ci."""
    if total == 0:
        return (0.0, 1.0)
    p, z2 = successes / total, _WILSON_Z_95 * _WILSON_Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_WILSON_Z_95 * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total))) / denom
    lo = 0.0 if successes == 0 else max(0.0, min(1.0, center - margin))
    hi = 1.0 if successes == total else max(0.0, min(1.0, center + margin))
    return (lo, hi)


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))  # type: ignore[arg-type]


def _close(value: object, expected: float) -> bool:
    return _is_number(value) and abs(float(value) - expected) <= _TOLERANCE  # type: ignore[arg-type]


def _check_claims(rec: dict[str, object], where: str, counts: list[int]) -> None:
    """Derived figures stated next to the counts must agree with them (GO #3: recall >= 80% and FPR <= 5%)."""
    tp, fp, fn, tn = counts
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    for key, value in (("recall", recall), ("fpr", fpr)):
        _require(key not in rec or _close(rec[key], value), f"{where}.{key} disagrees with the counts")
    _require(
        "passes_go_criterion_3" not in rec
        or rec["passes_go_criterion_3"] is (recall >= 0.80 and fpr <= 0.05),
        f"{where}.passes_go_criterion_3 disagrees with the counts",
    )


def _check_counts(run: dict[str, object], data: dict[str, object], rel: str) -> None:
    cases = data["cases"]
    assert isinstance(cases, list)
    vuln = sum(c["expected"] == "VULN" for c in cases)
    safe = len(cases) - vuln
    _require("MEDIUM" in run, f"{rel}: recorded_first_run needs the MEDIUM (gate) result")
    for sev in SEVERITIES:
        if sev not in run:
            continue
        rec = run[sev]
        where = f"{rel}: recorded_first_run.{sev}"
        _require(isinstance(rec, dict), f"{where} must be an object")
        assert isinstance(rec, dict)
        counts = [rec.get(k) for k in ("TP", "FP", "FN", "TN")]
        _require(
            all(type(n) is int and n >= 0 for n in counts), f"{where} needs non-negative integer TP/FP/FN/TN"
        )
        tp, fp, fn, tn = counts
        _require(
            tp + fn == vuln and fp + tn == safe,  # type: ignore[operator]
            f"{where} does not add up to {vuln} VULN and {safe} SAFE cases",
        )
        _check_claims(rec, where, counts)  # type: ignore[arg-type]
    if "recall_ci95_medium" in run:
        medium = run["MEDIUM"]
        assert isinstance(medium, dict)
        lo, hi = _wilson(medium["TP"], medium["TP"] + medium["FN"])
        ci = run["recall_ci95_medium"]
        _require(
            isinstance(ci, list) and len(ci) == 2 and _close(ci[0], lo) and _close(ci[1], hi),
            f"{rel}: recall_ci95_medium disagrees with the MEDIUM counts",
        )


def _check_version_binding(repo: Path, rel: str, auditor: dict[str, object]) -> None:
    versions = _json_object((repo / L1_REGISTRY).read_bytes(), L1_REGISTRY).get("versions")
    _require(isinstance(versions, dict), f"{L1_REGISTRY}: versions is missing")
    assert isinstance(versions, dict)
    match = _VERSION.match(str(auditor["version"]))
    assert match is not None
    entry = versions.get(match.group(1))
    _require(
        isinstance(entry, dict), f"{rel}: {L1_REGISTRY} has no entry {match.group(1)} for the frozen auditor"
    )
    assert isinstance(entry, dict)
    _require(entry.get("sha256_lf") == auditor["sha256_lf_normalised"], f"{rel}: {L1_REGISTRY} hash differs")
    recorded_in = entry.get("recorded_in")
    _require(
        isinstance(recorded_in, list) and rel in recorded_in,
        f"{rel}: {L1_REGISTRY} does not list this corpus under version {match.group(1)}",
    )


def _ci_run_id(stamp: dict[str, object], repository: str, rel: str) -> str:
    url = stamp.get("ci_run")
    m = re.fullmatch(
        rf"https://github\.com/{re.escape(repository)}/actions/runs/(\d+)",
        url if isinstance(url, str) else "",
    )
    _require(m is not None, f"{rel}: preregistration_timestamp.ci_run is not a run URL of {repository}")
    assert m is not None
    return m.group(1)


def _check_timestamp(stamp: object, entry: dict[str, object], rel: str) -> dict[str, object]:
    _require(isinstance(stamp, dict), f"{rel}: preregistration_timestamp must be an object")
    assert isinstance(stamp, dict)
    _ci_run_id(stamp, str(entry["repository"]), rel)
    _utc(stamp.get("ci_run_created_at"), f"{rel}: preregistration_timestamp.ci_run_created_at")
    return stamp


def _check_recorded_run(repo: Path, rel: str, data: dict[str, object], entry: dict[str, object]) -> None:
    auditor = data["static_auditor"]
    assert isinstance(auditor, dict)
    run = data["recorded_first_run"]
    _require(isinstance(run, dict), f"{rel}: recorded_first_run must be an object")
    assert isinstance(run, dict)
    run_at = _utc(run.get("run_at"), f"{rel}: recorded_first_run.run_at")
    _require(
        run.get("static_auditor_git_blob") == auditor["git_blob"], f"{rel}: the run names another auditor"
    )
    _check_counts(run, data, rel)
    _require("preregistration_timestamp" in data, f"{rel}: a recorded run needs preregistration_timestamp")
    stamp = _check_timestamp(data["preregistration_timestamp"], entry, rel)
    created = _utc(stamp["ci_run_created_at"], rel)
    _require(created < run_at, f"{rel}: the run is not after the CI run created by the pre-registration push")
    _check_version_binding(repo, rel, auditor)


def _check_record_is_permanent(repo: Path, rel: str, sha: str, data: dict[str, object]) -> None:
    """The first committed run record and timestamp stay identical in every later first-parent snapshot and now."""
    first: dict[str, object] | None = None
    for commit in _first_parent_commits(repo, f"{sha}..HEAD"):
        raw = _read_at(repo, commit, rel)
        if raw is None:
            _require(
                first is None, f"{rel}: the corpus was deleted at {commit[:12]} after its run was recorded"
            )
            continue
        old = _json_object(raw, f"{rel}@{commit[:12]}")
        if first is None:
            first = old if "recorded_first_run" in old else None
            continue
        for key in RECORD_KEYS:
            _require(
                _same_field(old, first, key), f"{rel}: {key} changed at {commit[:12]} after it was recorded"
            )
    if first is not None:
        for key in RECORD_KEYS:
            _require(_same_field(data, first, key), f"{rel}: {key} differs from the record first committed")


def _fetch_run(api: str, rel: str) -> dict[str, object]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "cupel-preregistration-check"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=20) as resp:
                return _json_object(resp.read(), api)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2:
                raise CheckError(f"{rel}: could not fetch {api} ({exc})") from exc
            time.sleep(2 * (attempt + 1))
    raise CheckError(f"{rel}: could not fetch {api}")  # pragma: no cover - the loop always returns or raises


def _verify_remote(entry: dict[str, object], stamp: dict[str, object], rel: str) -> None:
    repository = str(entry["repository"])
    run_id = _ci_run_id(stamp, repository, rel)
    run = _fetch_run(f"https://api.github.com/repos/{repository}/actions/runs/{run_id}", rel)
    repo_info = run.get("repository")
    head_info = run.get("head_repository")
    repo_info = repo_info if isinstance(repo_info, dict) else {}
    head_info = head_info if isinstance(head_info, dict) else {}
    observed = {
        "id": run.get("id"),
        "head_sha": run.get("head_sha"),
        "event": run.get("event"),
        "head_branch": run.get("head_branch"),
        "created_at": run.get("created_at"),
        "repository": repo_info.get("full_name"),
        "head_repository": head_info.get("full_name"),
        "repository_private": repo_info.get("private"),
    }
    expected = {
        "id": int(run_id),
        "head_sha": entry["preregistration_commit"],
        "event": "push",
        "head_branch": entry["branch"],
        "created_at": stamp.get("ci_run_created_at"),
        "repository": repository,
        "head_repository": repository,
        "repository_private": False,
    }
    for key, value in expected.items():
        _require(
            _canon(observed[key]) == _canon(value),
            f"{rel}: GitHub reports {key}={observed[key]!r}, expected {value!r}",
        )


def _check_entry(
    repo: Path, rel: str, entry: dict[str, object], first_parent: set[str], verify_remote: bool
) -> None:
    sha = str(entry["preregistration_commit"])
    path = repo / rel
    _require(path.is_file(), f"{rel}: registered corpus is missing")
    data = _json_object(path.read_bytes(), rel)
    _require(
        data.get("preregistration_commit") == sha, f"{rel}: preregistration_commit differs from {REGISTRY}"
    )
    auditor = _check_frozen_shape(data, rel)
    _require(sha in first_parent, f"{rel}: {sha} is not on the first-parent history of HEAD")
    raw = _read_at(repo, sha, rel)
    _require(raw is not None, f"{rel}: the corpus does not exist at pre-registration commit {sha}")
    assert raw is not None
    old = _json_object(raw, f"{rel}@{sha[:12]}")
    _require(
        "recorded_first_run" not in old, f"{rel}: the corpus at {sha[:12]} already has recorded_first_run"
    )
    old_auditor = _check_frozen_shape(old, f"{rel}@{sha[:12]}")
    _require(_canon(old_auditor) == _canon(auditor), f"{rel}: static_auditor changed after the freeze")
    for key in ("frozen_cases_sha256", *POLICY_KEYS):
        _require(_same_field(data, old, key), f"{rel}: {key} changed after the pre-registration commit")
    _check_auditor_binding(repo, sha, auditor, rel)
    if "recorded_first_run" in data:
        _check_recorded_run(repo, rel, data, entry)
    elif "preregistration_timestamp" in data:
        _check_timestamp(data["preregistration_timestamp"], entry, rel)
    _check_record_is_permanent(repo, rel, sha, data)
    if verify_remote and "recorded_first_run" in data:
        stamp = data["preregistration_timestamp"]
        assert isinstance(stamp, dict)
        _verify_remote(entry, stamp, rel)


def check_repository(repo: Path, *, verify_remote: bool = False) -> list[str]:
    try:
        entries = _registered_entries(_json_object((repo / REGISTRY).read_bytes(), REGISTRY), REGISTRY)
        _check_registry_history(repo, entries)
        first_parent = set(_first_parent_commits(repo, "HEAD"))
    except FileNotFoundError:
        return [f"{REGISTRY} is missing"]
    except CheckError as exc:
        return [str(exc)]
    errors: list[str] = []
    for rel, entry in sorted(entries.items()):
        try:
            _check_entry(repo, rel, entry, first_parent, verify_remote)
        except CheckError as exc:
            errors.append(str(exc))
    for path in sorted((repo / "corpus").glob("*.json")):
        rel = path.relative_to(repo).as_posix()
        if rel in entries or rel == REGISTRY:
            continue
        try:
            data = _json_object(path.read_bytes(), rel)
        except CheckError:
            continue  # not a corpus object; other suites validate their own files
        if "preregistration_commit" in data:
            errors.append(f"{rel}: declares preregistration_commit but is not listed in {REGISTRY}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=".", help="repository root (default: current directory)")
    parser.add_argument(
        "--verify-remote", action="store_true", help="also confirm the CI runs with the GitHub API"
    )
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    try:
        top = _git_out(repo, "rev-parse", "--show-toplevel")
        if top is None or Path(top).resolve() != repo:
            raise CheckError(f"{repo} is not the root of a git repository")
        if _git_out(repo, "rev-parse", "--is-shallow-repository") == "true":
            raise CheckError("shallow clone; the pre-registration check needs full history (fetch-depth: 0)")
        errors = check_repository(repo, verify_remote=args.verify_remote)
    except CheckError as exc:
        errors = [str(exc)]
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    if not errors:
        print("Pre-registration check: OK")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
