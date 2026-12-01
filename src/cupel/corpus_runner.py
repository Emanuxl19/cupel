"""Fetch and audit a manifest of public evaluators via `gh api` (zero-clone, tiny footprint)."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

from cupel.models import AuditReport
from cupel.static_audit import audit_file, summarize_reports


def _fetch_via_gh(repo: str, file_path: str) -> str:
    endpoint = f"repos/{repo}/contents/{file_path}"
    proc = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh api failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    if payload.get("encoding") == "base64" and payload.get("content"):
        return base64.b64decode(payload["content"]).decode("utf-8", errors="replace")
    download_url = payload.get("download_url")
    if download_url:
        proc2 = subprocess.run(
            ["gh", "api", download_url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc2.returncode == 0:
            return proc2.stdout
    raise RuntimeError(f"Unexpected payload for {repo}:{file_path}")


def scan_corpus(
    manifest_path: str | Path,
    cache_dir: str | Path = ".cupel_cache",
    *,
    refresh: bool = False,
) -> tuple[list[AuditReport], dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = manifest["evaluators"]
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    reports: list[AuditReport] = []
    for entry in entries:
        tid = entry["id"]
        repo = entry["repo"]
        fpath = entry["path"]
        eco = entry["ecosystem"]
        ext = Path(fpath).suffix or ".py"
        cached = cache_root / f"{tid}{ext}"

        if refresh or not cached.exists():
            try:
                content = _fetch_via_gh(repo, fpath)
                cached.write_text(content, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                reports.append(
                    AuditReport(
                        target=f"{repo}::{fpath}",
                        target_id=tid,
                        ecosystem=eco,
                        parse_error=f"FetchError: {exc}",
                    )
                )
                continue

        rep = audit_file(cached, target_id=tid, ecosystem=eco)
        rep.target = f"{repo}::{fpath}"
        reports.append(rep)

    return reports, summarize_reports(reports)
