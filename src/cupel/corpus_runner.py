"""Fetch, audit, and benchmark manifests of public evaluators via `gh api`."""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import re
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

from cupel._primitives import WIN_RESERVED_DEVICES, has_control_chars
from cupel.metrics import ConfusionMetrics, check_blind_run, score_case_reports, suite_scoring_options
from cupel.models import AuditReport, Severity
from cupel.static_audit import audit_file, summarize_reports

_SLUG_PART_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?\Z")
_REF_RE = re.compile(r"\A[A-Za-z0-9._/-]{1,128}\Z")
_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_CASE_ID_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?\Z")
_ALLOWED_EXTS = frozenset({".py", ".ipynb"})
_MAX_FETCH_BYTES = 10 * 1024 * 1024  # 10 MiB cap against OOM from hostile responses


def _validate_gh_target(repo: str, file_path: str, ref: str | None) -> None:
    if not isinstance(repo, str) or repo.count("/") != 1:
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    owner, name = repo.split("/", 1)
    if not _SLUG_PART_RE.match(owner) or not _SLUG_PART_RE.match(name) or ".." in owner or ".." in name:
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")

    if (
        not isinstance(file_path, str)
        or not file_path
        or has_control_chars(file_path)
        or any(c.isspace() for c in file_path)
        or any(ch in file_path for ch in ("?", "#", "%", "&", ":", "\\"))
        or file_path.startswith("/")
        or file_path.endswith("/")
    ):
        raise ValueError(f"Invalid repository file path: {file_path!r}")
    if any(seg in ("", ".", "..") for seg in file_path.split("/")):
        raise ValueError(f"Unsafe path traversal in repository file path: {file_path!r}")

    if ref is not None:
        if not isinstance(ref, str) or not _REF_RE.match(ref) or ref.startswith("-") or ".." in ref:
            raise ValueError(f"Invalid git ref: {ref!r}")
        if any(seg in ("", ".", "..") for seg in ref.split("/")):
            raise ValueError(f"Invalid git ref segment: {ref!r}")


def _validate_download_url(download_url: Any, repo: str, ref: str | None) -> str:
    if (
        not isinstance(download_url, str)
        or not download_url
        or has_control_chars(download_url)
        or any(c.isspace() for c in download_url)
    ):
        raise RuntimeError("Invalid download_url in GitHub contents payload")
    parts = urllib.parse.urlsplit(download_url)
    if (
        parts.scheme != "https"
        or parts.netloc != "raw.githubusercontent.com"
        or parts.port is not None
        or parts.username is not None
        or parts.password is not None
        or parts.query != ""
        or parts.fragment != ""
        or "%" in parts.path
    ):
        raise RuntimeError(f"Refusing untrusted download_url: {download_url!r}")
    path_segs = [s for s in parts.path.split("/") if s]
    if any(s in (".", "..") for s in path_segs):
        raise RuntimeError(f"Refusing path traversal in download_url: {download_url!r}")
    expected_prefix = f"/{repo.lower()}/{ref}/" if (ref and _HEX40_RE.match(ref)) else f"/{repo.lower()}/"
    if not parts.path.lower().startswith(expected_prefix):
        raise RuntimeError(f"Refusing cross-repo or mismatched download_url {download_url!r} for {repo}")
    return download_url


def _run_gh_api(target: str) -> str:
    try:
        proc = subprocess.run(
            ["gh", "api", "--", target],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise RuntimeError(f"gh api execution error for {target!r}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"gh api failed ({proc.returncode}): {proc.stderr.strip()}")
    if len(proc.stdout.encode("utf-8")) > _MAX_FETCH_BYTES:
        raise RuntimeError(f"gh api response exceeded {_MAX_FETCH_BYTES} bytes for {target!r}")
    return proc.stdout


def _fetch_via_gh(repo: str, file_path: str, ref: str | None = None) -> str:
    _validate_gh_target(repo, file_path, ref)
    endpoint = f"repos/{repo}/contents/{file_path}"
    if ref:
        endpoint = f"{endpoint}?ref={ref}"
    raw_out = _run_gh_api(endpoint)
    try:
        payload = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from gh api for {repo}:{file_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Expected file object from gh api for {repo}:{file_path}, got {type(payload).__name__}"
        )

    if payload.get("encoding") == "base64" and payload.get("content") is not None:
        raw_b64 = payload["content"]
        if not isinstance(raw_b64, str):
            raise RuntimeError(f"Invalid base64 content type for {repo}:{file_path}")
        try:
            decoded = base64.b64decode(raw_b64)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"Invalid base64 payload for {repo}:{file_path}: {exc}") from exc
        if len(decoded) > _MAX_FETCH_BYTES:
            raise RuntimeError(f"Decoded file exceeds {_MAX_FETCH_BYTES} bytes for {repo}:{file_path}")
        return decoded.decode("utf-8", errors="replace")

    if payload.get("download_url") is not None:
        safe_url = _validate_download_url(payload["download_url"], repo, ref)
        return _run_gh_api(safe_url)

    raise RuntimeError(f"Unexpected payload for {repo}:{file_path}")


def _safe_cache_path(
    cache_root: Path,
    tid: str,
    fpath: str,
    *,
    repo: str | None = None,
    ref: str | None = None,
) -> Path:
    if not isinstance(tid, str) or not _CASE_ID_RE.match(tid) or ".." in tid:
        raise ValueError(f"Invalid target id for cache filename: {tid!r}")
    stem_head = tid.split(".", 1)[0].upper()
    if stem_head in WIN_RESERVED_DEVICES:
        raise ValueError(f"Reserved device name forbidden in target id: {tid!r}")
    is_reserved_fn = getattr(os.path, "isreserved", None)
    if callable(is_reserved_fn) and is_reserved_fn(tid):
        raise ValueError(f"Reserved OS path forbidden in target id: {tid!r}")

    if not isinstance(fpath, str) or not fpath:
        raise ValueError(f"Invalid target path: {fpath!r}")
    ext = Path(fpath).suffix.lower()
    if ext not in _ALLOWED_EXTS:
        raise ValueError(f"Unsupported file extension {ext!r} for {fpath!r}")

    if repo is not None:
        key_src = f"{repo.lower()}\0{fpath}\0{ref or ''}".encode()
        digest = hashlib.sha256(key_src).hexdigest()[:12]
        filename = f"{tid}_{digest}{ext}"
    else:
        filename = f"{tid}{ext}"

    if cache_root.is_symlink():
        raise ValueError(f"Refusing symlinked cache directory: {cache_root}")
    candidate = cache_root / filename
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlinked cache file: {candidate}")
    if candidate.parent.resolve() != cache_root.resolve():
        raise ValueError(f"Cache path escapes cache directory: {candidate}")
    return candidate


def _write_cache_atomic(cache_root: Path, dest: Path, content: str) -> None:
    if cache_root.is_symlink() or dest.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {dest}")
    data = content.encode("utf-8")
    tmp_name = f".tmp_{os.getpid()}_{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}"
    tmp_path = cache_root / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
        if dest.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink: {dest}")
        os.replace(tmp_path, dest)
    except Exception:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _require_str(entry: dict[str, Any], key: str, ctx: str) -> str:
    val = entry.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or non-string field {key!r} in {ctx}")
    return val


def _prepare_cache_root(cache_dir: str | Path) -> Path:
    cache_root = Path(cache_dir)
    if cache_root.is_symlink():
        raise ValueError(f"Refusing symlinked cache directory: {cache_root}")
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root


def scan_corpus(
    manifest_path: str | Path,
    cache_dir: str | Path = ".cupel_cache",
    *,
    refresh: bool = False,
    blind_run: str | None = None,
) -> tuple[list[AuditReport], dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("evaluators"), list):
        raise ValueError("Corpus manifest must be a JSON object with an 'evaluators' list.")
    suite_name = manifest.get("suite_name", Path(manifest_path).stem)
    check_blind_run(manifest, suite_name=suite_name, blind_run=blind_run)
    cache_root = _prepare_cache_root(cache_dir)

    seen_ids: set[str] = set()
    reports: list[AuditReport] = []
    for idx, entry in enumerate(manifest["evaluators"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} must be a JSON object.")
        tid = _require_str(entry, "id", f"evaluators[{idx}]")
        if tid in seen_ids:
            raise ValueError(f"Duplicate evaluator id {tid!r} in manifest.")
        seen_ids.add(tid)
        repo = _require_str(entry, "repo", f"evaluators[{tid}]")
        fpath = _require_str(entry, "path", f"evaluators[{tid}]")
        eco = _require_str(entry, "ecosystem", f"evaluators[{tid}]")
        ref = entry.get("ref")
        if ref is not None and not isinstance(ref, str):
            raise ValueError(f"Field 'ref' must be a string in evaluators[{tid}]")

        _validate_gh_target(repo, fpath, ref)
        cached = _safe_cache_path(
            cache_root,
            tid,
            fpath,
            repo=repo if ref is not None else None,
            ref=ref,
        )

        if refresh or not cached.exists():
            try:
                content = _fetch_via_gh(repo, fpath, ref=ref)
                _write_cache_atomic(cache_root, cached, content)
            except (RuntimeError, OSError) as exc:
                reports.append(
                    AuditReport(
                        target=f"{repo}::{fpath}",
                        target_id=tid,
                        ecosystem=eco,
                        parse_error=f"FetchError: {exc}",
                    )
                )
                continue

        if cached.is_symlink():
            raise ValueError(f"Refusing symlinked cache file: {cached}")
        rep = audit_file(cached, target_id=tid, ecosystem=eco)
        rep.target = f"{repo}::{fpath}"
        reports.append(rep)

    return reports, summarize_reports(reports)


def _validate_manifest_cases(
    cases: list[Any],
    cache_root: Path,
) -> list[tuple[dict[str, Any], str, str, str, str | None, str, Path]]:
    seen_ids: set[str] = set()
    validated: list[tuple[dict[str, Any], str, str, str, str | None, str, Path]] = []
    for idx, item in enumerate(cases):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest case #{idx} must be a JSON object.")
        tid = _require_str(item, "id", f"cases[{idx}]")
        if tid in seen_ids:
            raise ValueError(f"Duplicate case id {tid!r} in manifest.")
        seen_ids.add(tid)
        _require_str(item, "name", f"cases[{tid}]")
        repo = _require_str(item, "repo", f"cases[{tid}]")
        fpath = _require_str(item, "path", f"cases[{tid}]")
        expected = _require_str(item, "expected", f"cases[{tid}]").upper()
        if expected not in {"VULN", "SAFE"}:
            raise ValueError(f"Invalid expected label {expected!r} in cases[{tid}]")
        ref = item.get("ref")
        if ref is not None and not isinstance(ref, str):
            raise ValueError(f"Field 'ref' must be a string in cases[{tid}]")
        eco_raw = item.get("ecosystem", "")
        if not isinstance(eco_raw, str):
            raise ValueError(f"Field 'ecosystem' must be a string in cases[{tid}]")
        _validate_gh_target(repo, fpath, ref)
        cached = _safe_cache_path(cache_root, tid, fpath, repo=repo, ref=ref)
        validated.append((item, tid, repo, fpath, ref, eco_raw, cached))
    return validated


def benchmark_manifest(
    manifest_path: str | Path,
    cache_dir: str | Path = ".cupel_cache/external_holdout",
    *,
    refresh: bool = False,
    min_severity: Severity = Severity.MEDIUM,
    blind_run: str | None = None,
) -> ConfusionMetrics:
    """Fetch (if not cached) and fail-closed benchmark a labeled external manifest.

    A manifest that awaits its blind run is refused before any cache, fetch or audit unless ``blind_run`` names it
    (``cupel.metrics.check_blind_run``).
    """
    p = Path(manifest_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object.")
    suite_name = data.get("suite_name", p.stem)
    split = data.get("split", "external_manifest")
    if not isinstance(suite_name, str) or not isinstance(split, str):
        raise ValueError("Manifest 'suite_name' and 'split' must be strings.")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Manifest must contain a non-empty 'cases' list.")
    options = suite_scoring_options(data)
    check_blind_run(data, suite_name=suite_name, blind_run=blind_run)

    cache_root = _prepare_cache_root(cache_dir)
    validated_cases = _validate_manifest_cases(cases, cache_root)

    evaluated: list[tuple[dict[str, Any], AuditReport]] = []
    for item, tid, repo, fpath, ref, eco, cached in validated_cases:
        if refresh or not cached.exists():
            content = _fetch_via_gh(repo, fpath, ref=ref)
            _write_cache_atomic(cache_root, cached, content)

        if cached.is_symlink():
            raise ValueError(f"Refusing symlinked cache file: {cached}")
        rep = audit_file(cached, target_id=tid, ecosystem=eco)
        rep.target = f"{repo}::{fpath}"
        if rep.parse_error:
            raise RuntimeError(f"Failed to parse {tid} ({repo}:{fpath}): {rep.parse_error}")
        evaluated.append((item, rep))

    return score_case_reports(suite_name, split, evaluated, min_severity=min_severity, **options)
