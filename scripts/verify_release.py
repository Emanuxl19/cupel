"""Stdlib-only release gate verifier and sdist normalizer for ``cupel-guard`` (SPEC-021).

Enforces:
- ``verify-tag``: exact agreement between ``pyproject.toml``, ``src/cupel/__init__.py``,
  and the pushed Git tag ``v<version>`` (fails closed on mismatch).
- ``normalize-sdist``: rewrites a setuptools ``.tar.gz`` sdist with sorted entries,
  canonical metadata, and fixed gzip ``mtime=SOURCE_DATE_EPOCH`` so identical source
  revisions produce bit-identical SHA256 digests across builds.
- ``verify-dist``: ``dist/`` must contain ONLY the two expected regular non-symlink
  distribution files (wheel + sdist), with regular ``cupel/py.typed``, ``METADATA``
  headers, wheel license at the exact ``dist-info/licenses/<License-File>`` path, and
  regular sdist ``LICENSE`` / ``src/cupel/py.typed`` entries.
- ``verify-testpypi-digests``: verifies that TestPyPI's JSON API serves both local
  ``dist/`` filenames with identical SHA256 digests before production publishing advances.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
import stat
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

PACKAGE_NAME = "cupel-guard"
DIST_PREFIX = "cupel_guard"


def _read_init_version(init_path: Path) -> str:
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__version__"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
    raise ValueError(f"Could not find string __version__ assignment in {init_path}")


def verify_tag(
    repo_root: Path,
    *,
    event_name: str,
    ref_type: str,
    ref_name: str,
) -> str:
    """Verify pyproject.toml == cupel.__version__, and tag == v<version> on push/tag runs."""
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    if not isinstance(version, str) or not version:
        raise ValueError("pyproject.toml project.version must be a non-empty string")
    init_version = _read_init_version(repo_root / "src" / "cupel" / "__init__.py")
    if init_version != version:
        raise ValueError(f"Version mismatch: __init__.py={init_version!r} != pyproject.toml={version!r}")

    if event_name == "push" or ref_type == "tag":
        expected_tag = f"v{version}"
        if ref_name != expected_tag:
            raise ValueError(f"Tag mismatch: ref_name={ref_name!r} != expected {expected_tag!r}")
    return version


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_sdist(sdist_path: Path, *, source_date_epoch: int) -> str:
    """Rewrite sdist .tar.gz with deterministic tar metadata and gzip header mtime."""
    if sdist_path.is_symlink() or not sdist_path.is_file():
        raise ValueError(f"sdist must be a regular non-symlink file: {sdist_path}")
    if source_date_epoch < 0:
        raise ValueError(f"source_date_epoch must be non-negative, got {source_date_epoch}")

    entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    with tarfile.open(sdist_path, "r:gz") as src_tf:
        for member in sorted(src_tf.getmembers(), key=lambda m: m.name):
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Refusing non-regular/non-dir sdist member: {member.name!r}")
            data: bytes | None = None
            if member.isfile():
                extracted = src_tf.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Could not extract sdist member: {member.name!r}")
                data = extracted.read()
            clean = tarfile.TarInfo(name=member.name)
            clean.type = tarfile.DIRTYPE if member.isdir() else tarfile.REGTYPE
            clean.size = 0 if member.isdir() else len(data or b"")
            clean.mtime = source_date_epoch
            clean.uid = 0
            clean.gid = 0
            clean.uname = ""
            clean.gname = ""
            if member.isdir():
                clean.mode = 0o755
            else:
                clean.mode = 0o755 if (member.mode & 0o111) else 0o644
            entries.append((clean, data))

    fd, tmp_name = tempfile.mkstemp(prefix=".norm_sdist_", suffix=".tar.gz", dir=sdist_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as raw_out,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=source_date_epoch
            ) as gz_out,
            tarfile.open(fileobj=gz_out, mode="w", format=tarfile.PAX_FORMAT) as dst_tf,
        ):
            for info, payload in entries:
                if payload is None:
                    dst_tf.addfile(info)
                else:
                    dst_tf.addfile(info, io.BytesIO(payload))
        os.replace(tmp_path, sdist_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return _sha256_file(sdist_path)


def _assert_zip_regular_member(zf: zipfile.ZipFile, member_name: str, *, wheel_name: str) -> None:
    try:
        info = zf.getinfo(member_name)
    except KeyError as exc:
        raise ValueError(f"Wheel {wheel_name} is missing required member {member_name!r}") from exc
    if info.is_dir():
        raise ValueError(f"Wheel {wheel_name} member {member_name!r} must be a regular file, not a directory")
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if file_type != 0 and not stat.S_ISREG(mode):
        raise ValueError(
            f"Wheel {wheel_name} member {member_name!r} must be a regular file (mode={oct(mode)})"
        )


def _verify_wheel(whl_path: Path, *, version: str) -> None:
    whl_name = whl_path.name
    meta_path = f"{DIST_PREFIX}-{version}.dist-info/METADATA"
    with zipfile.ZipFile(whl_path) as zf:
        _assert_zip_regular_member(zf, "cupel/py.typed", wheel_name=whl_name)
        _assert_zip_regular_member(zf, meta_path, wheel_name=whl_name)
        meta_text = zf.read(meta_path).decode("utf-8")
        header_lines = meta_text.replace("\r\n", "\n").split("\n\n", 1)[0].splitlines()
        for required_line in (
            f"Name: {PACKAGE_NAME}",
            f"Version: {version}",
            "License-Expression: Apache-2.0",
        ):
            if required_line not in header_lines:
                raise ValueError(f"Wheel METADATA missing required header line: {required_line!r}")

        license_files = [
            line.split(":", 1)[1].strip() for line in header_lines if line.startswith("License-File:")
        ]
        if "LICENSE" not in license_files:
            raise ValueError(f"Wheel METADATA must declare 'License-File: LICENSE', got {license_files!r}")
        for lf in license_files:
            if not lf or lf.startswith("/") or "\\" in lf or ".." in Path(lf).parts:
                raise ValueError(f"Unsafe License-File path in wheel METADATA: {lf!r}")
            expected_lic = f"{DIST_PREFIX}-{version}.dist-info/licenses/{lf}"
            _assert_zip_regular_member(zf, expected_lic, wheel_name=whl_name)


def _verify_sdist(sdist_path: Path, *, version: str) -> None:
    prefix = f"{DIST_PREFIX}-{version}/"
    required = (f"{prefix}src/cupel/py.typed", f"{prefix}LICENSE")
    with tarfile.open(sdist_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for req in required:
            member = members.get(req)
            if member is None:
                raise ValueError(f"Sdist {sdist_path.name} is missing {req}")
            if not member.isfile():
                raise ValueError(f"Sdist {sdist_path.name} member {req} must be a regular file")


def verify_dist(dist_dir: Path, *, version: str) -> dict[str, str]:
    """Validate dist_dir contains ONLY the two expected archives and return {filename: sha256}."""
    if dist_dir.is_symlink() or not dist_dir.is_dir():
        raise ValueError(f"dist directory is missing or not a real directory: {dist_dir}")

    expected_whl = f"{DIST_PREFIX}-{version}-py3-none-any.whl"
    expected_sdist = f"{DIST_PREFIX}-{version}.tar.gz"
    expected_names = {expected_whl, expected_sdist}

    entries = sorted(dist_dir.iterdir(), key=lambda p: p.name)
    actual_names = {e.name for e in entries}
    if len(entries) != 2 or actual_names != expected_names:
        raise ValueError(
            f"dist/ must contain exactly {sorted(expected_names)}, got {sorted(e.name for e in entries)}"
        )
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise ValueError(f"dist/ entry must be a regular non-symlink file: {entry.name}")

    whl_path = dist_dir / expected_whl
    sdist_path = dist_dir / expected_sdist
    _verify_wheel(whl_path, version=version)
    _verify_sdist(sdist_path, version=version)
    return {
        expected_whl: _sha256_file(whl_path),
        expected_sdist: _sha256_file(sdist_path),
    }


def _default_fetch_json(url: str) -> dict[str, Any]:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS URL: {url!r}")
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "cupel-guard-release"}
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        if getattr(resp, "status", 200) != 200:
            raise ValueError(f"Unexpected HTTP status {resp.status} for {url}")
        raw = resp.read(2_000_000)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Index JSON response must be an object")
    return data


def verify_testpypi_digests(
    dist_dir: Path,
    *,
    version: str,
    api_base: str = "https://test.pypi.org",
    attempts: int = 6,
    delay_seconds: float = 5.0,
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Assert TestPyPI serves both local dist/ artifacts with matching SHA256 digests."""
    local_digests = verify_dist(dist_dir, version=version)
    fetcher = fetch_json or _default_fetch_json
    url = f"{api_base.rstrip('/')}/pypi/{PACKAGE_NAME}/{version}/json"

    last_err: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            data = fetcher(url)
            remote_urls = data.get("urls", [])
            if not isinstance(remote_urls, list):
                raise ValueError("TestPyPI JSON missing 'urls' list")
            remote_digests = {
                item["filename"]: item["digests"]["sha256"]
                for item in remote_urls
                if isinstance(item, dict)
                and isinstance(item.get("filename"), str)
                and isinstance(item.get("digests"), dict)
                and isinstance(item["digests"].get("sha256"), str)
            }
            missing = sorted(set(local_digests) - set(remote_digests))
            if missing:
                raise ValueError(f"TestPyPI release {version} missing expected artifact(s): {missing}")
            for fname, expected_sha in local_digests.items():
                actual_sha = remote_digests[fname]
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"TestPyPI digest mismatch for {fname}: "
                        f"remote={actual_sha} != local={expected_sha} (refusing to advance to PyPI)"
                    )
            return local_digests
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            last_err = exc
            if "digest mismatch" in str(exc) or attempt >= attempts:
                break
            time.sleep(delay_seconds)
    raise ValueError(f"TestPyPI digest verification failed for {PACKAGE_NAME}=={version}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify cupel-guard release metadata, artifacts, and digests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tag = sub.add_parser("verify-tag", help="Verify pyproject.toml, __version__, and Git tag match.")
    p_tag.add_argument("--repo-root", type=Path, default=Path("."))

    p_norm = sub.add_parser("normalize-sdist", help="Normalize sdist tar metadata and gzip header mtime.")
    p_norm.add_argument("--sdist", type=Path, required=True)
    p_norm.add_argument("--source-date-epoch", type=int, required=True)

    p_dist = sub.add_parser("verify-dist", help="Verify dist/ contains only the two expected valid archives.")
    p_dist.add_argument("--dist-dir", type=Path, required=True)
    p_dist.add_argument("--version", required=True)

    p_tp = sub.add_parser(
        "verify-testpypi-digests",
        help="Verify TestPyPI serves both local dist/ artifacts with matching SHA256 digests.",
    )
    p_tp.add_argument("--dist-dir", type=Path, required=True)
    p_tp.add_argument("--version", required=True)
    p_tp.add_argument("--attempts", type=int, default=6)
    p_tp.add_argument("--delay-seconds", type=float, default=5.0)

    args = parser.parse_args(argv)
    if args.command == "verify-tag":
        ver = verify_tag(
            args.repo_root,
            event_name=os.environ.get("GITHUB_EVENT_NAME", ""),
            ref_type=os.environ.get("GITHUB_REF_TYPE", ""),
            ref_name=os.environ.get("GITHUB_REF_NAME", ""),
        )
        print(f"Release tag/version check PASS: {ver}")
        return 0
    if args.command == "normalize-sdist":
        digest = normalize_sdist(args.sdist, source_date_epoch=args.source_date_epoch)
        print(f"NORMALIZED {args.sdist.name} sha256={digest}")
        return 0
    if args.command == "verify-dist":
        digests = verify_dist(args.dist_dir, version=args.version)
        for name, digest in sorted(digests.items()):
            print(f"VERIFIED {name} sha256={digest}")
        return 0
    if args.command == "verify-testpypi-digests":
        digests = verify_testpypi_digests(
            args.dist_dir,
            version=args.version,
            attempts=args.attempts,
            delay_seconds=args.delay_seconds,
        )
        for name, digest in sorted(digests.items()):
            print(f"TESTPYPI DIGEST MATCH {name} sha256={digest}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
