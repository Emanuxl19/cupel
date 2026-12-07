"""Release v0.4.0 packaging, CLI --version, README link pinning, smoke, and workflow tests (SPEC-021)."""

from __future__ import annotations

import hashlib
import html
import importlib.util
import io
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
import urllib.parse
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cupel
from cupel import cli
from cupel.certifiers import BUILTIN_CERTIFICATE_BACKENDS

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/Emanuxl19/cupel"
RAW_REPO_URL = "https://raw.githubusercontent.com/Emanuxl19/cupel"


def _load_script_module(script_name: str) -> Any:
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"cupel_test_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# CommonMark + HTML README link extractor & strict URL/version-pin validator
# ---------------------------------------------------------------------------


def _strip_fenced_code_blocks(md_text: str) -> str:
    """Replace fenced code blocks (3+ backticks or tildes) with blank lines, preserving line numbers."""
    out: list[str] = []
    fence_char = ""
    fence_len = 0
    for line in md_text.splitlines():
        if not fence_char:
            m = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if m:
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                out.append("")
                continue
            out.append(line)
        else:
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                fence_char = ""
                fence_len = 0
            out.append("")
    return "\n".join(out)


def _strip_inline_code_spans(md_text: str) -> str:
    """Replace CommonMark inline code spans (preserving newlines) so code examples do not false-match."""
    out: list[str] = []
    i = 0
    n = len(md_text)
    while i < n:
        if md_text[i] != "`":
            out.append(md_text[i])
            i += 1
            continue
        j = i
        while j < n and md_text[j] == "`":
            j += 1
        ticks = md_text[i:j]
        end = md_text.find(ticks, j)
        while end != -1 and (
            (end > 0 and md_text[end - 1] == "`")
            or (end + len(ticks) < n and md_text[end + len(ticks)] == "`")
        ):
            end = md_text.find(ticks, end + 1)
        if end == -1:
            out.append(ticks)
            i = j
        else:
            span = md_text[i : end + len(ticks)]
            out.append("".join("\n" if ch == "\n" else " " for ch in span))
            i = end + len(ticks)
    return "".join(out)


def _lineno_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _scan_inline_destinations(text: str) -> list[tuple[int, str]]:
    """Extract destinations from all inline links/images, including nested badges and `<...>` forms."""
    found: list[tuple[int, str]] = []
    n = len(text)
    i = 0
    while True:
        idx = text.find("](", i)
        if idx == -1:
            break
        lineno = _lineno_at(text, idx)
        p = idx + 2
        while p < n and text[p] in " \t\r\n":
            p += 1
        if p >= n:
            break
        if text[p] == "<":
            end = p + 1
            while end < n and text[end] not in ">\r\n":
                if text[end] == "\\" and end + 1 < n:
                    end += 2
                    continue
                end += 1
            if end < n and text[end] == ">":
                found.append((lineno, text[p + 1 : end]))
                i = end + 1
                continue
        start = p
        depth = 0
        while p < n:
            ch = text[p]
            if ch == "\\" and p + 1 < n:
                p += 2
                continue
            if ch in " \t\r\n":
                break
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            p += 1
        found.append((lineno, text[start:p]))
        i = idx + 2
    return found


class _HtmlLinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lineno, _ = self.getpos()
        for key, val in attrs:
            if key.lower() in {"href", "src"} and val is not None:
                self.found.append((lineno, val))


def _extract_markdown_targets(md_text: str) -> list[tuple[int, str]]:
    """Extract (1-based line, url) from inline/nested/reference links, autolinks, and HTML attributes."""
    cleaned = _strip_inline_code_spans(_strip_fenced_code_blocks(md_text))
    targets: list[tuple[int, str]] = []

    # 1. Inline links and images (including nested badges, leading whitespace, `<...>` destinations)
    targets.extend(_scan_inline_destinations(cleaned))

    # 2. Single-line and multi-line reference link definitions, including inside block quotes (`>`) or lists (`- `)
    ref_re = re.compile(
        r"(?m)^(?: {0,3}(?:>|[-+*]|\d{1,9}[.)])[ \t]*)* {0,3}\[[^\]\n]+\]:[ \t]*(?:\r?\n(?: {0,3}>[ \t]*)*[ \t]*)?(?:<([^<>\r\n]*)>|([^\s<>()]+))"
    )
    for m in ref_re.finditer(cleaned):
        dest = m.group(1) if m.group(1) is not None else m.group(2)
        targets.append((_lineno_at(cleaned, m.start()), dest))

    # 3. Angle-bracket autolinks: `<https://...>` / `<http://...>` / `<scheme:...>`
    targets.extend(
        (_lineno_at(cleaned, m.start()), m.group(1))
        for m in re.finditer(r"<([A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]+)>", cleaned)
    )

    # 4. Raw HTML href/src attributes (quoted or unquoted)
    parser = _HtmlLinkExtractor()
    parser.feed(cleaned)
    parser.close()
    targets.extend(parser.found)

    return targets


def _exact_case_child(parent: Path, name: str) -> Path | None:
    try:
        for entry in parent.iterdir():
            if entry.name == name:
                return entry
    except OSError:
        return None
    return None


def _resolve_exact_repo_path(repo_root: Path, rel: str, *, expect_dir: bool) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = [p for p in rel.split("/") if p != ""]
    if not parts or any(p in {".", ".."} for p in parts):
        return False
    if rel.rstrip("/") != "/".join(parts):
        return False
    cur = repo_root.resolve()
    for part in parts:
        nxt = _exact_case_child(cur, part)
        if nxt is None or nxt.is_symlink():
            return False
        cur = nxt
    try:
        cur.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    return cur.is_dir() if expect_dir else cur.is_file()


def _validate_repo_url(
    lineno: int,
    target: str,
    parsed: urllib.parse.SplitResult,
    *,
    version: str,
    repo_root: Path,
) -> str | None:
    tag = f"v{version}"
    host = (parsed.hostname or "").lower()
    raw_path = parsed.path
    lower_path = raw_path.lower()

    if host in {"github.com", "raw.githubusercontent.com"}:
        if any(tok in lower_path for tok in ("%2e", "%2f", "%5c", "\\")):
            return f"L{lineno}: GitHub URL contains encoded/unsafe path separator: {target!r}"
        raw_parts = raw_path.split("/")
        if any(seg in {".", ".."} for seg in raw_parts) or "//" in raw_path:
            return f"L{lineno}: GitHub URL contains dot or empty path segment: {target!r}"

    is_github_repo = host == "github.com" and (
        lower_path == "/emanuxl19/cupel" or lower_path.startswith("/emanuxl19/cupel/")
    )
    is_raw_repo = host == "raw.githubusercontent.com" and (
        lower_path == "/emanuxl19/cupel" or lower_path.startswith("/emanuxl19/cupel/")
    )
    if not (is_github_repo or is_raw_repo):
        return None

    if parsed.query:
        return f"L{lineno}: repo link must not include query parameters: {target!r}"

    if is_raw_repo:
        raw_prefix = f"/Emanuxl19/cupel/{tag}/"
        if not raw_path.startswith(raw_prefix):
            return f"L{lineno}: raw repo link not pinned to {tag}: {target!r}"
        rel = raw_path[len(raw_prefix) :]
        if not _resolve_exact_repo_path(repo_root, rel, expect_dir=False):
            return f"L{lineno}: raw repo link target missing: {rel!r}"
        return None

    blob_prefix = f"/Emanuxl19/cupel/blob/{tag}/"
    tree_prefix = f"/Emanuxl19/cupel/tree/{tag}/"
    if raw_path.startswith(blob_prefix):
        rel = raw_path[len(blob_prefix) :]
        if not _resolve_exact_repo_path(repo_root, rel, expect_dir=False):
            return f"L{lineno}: pinned /blob/{tag}/ target does not exist as file: {rel!r}"
        return None
    if raw_path.startswith(tree_prefix):
        rel = raw_path[len(tree_prefix) :].rstrip("/")
        if not _resolve_exact_repo_path(repo_root, rel, expect_dir=True):
            return f"L{lineno}: pinned /tree/{tag}/ target does not exist as directory: {rel!r}"
        return None
    return f"L{lineno}: unpinned repository link (must pin to {tag}): {target!r}"


def _find_readme_link_issues(md_text: str, *, version: str, repo_root: Path) -> list[str]:
    """Validate that README has zero relative links and all repo links are strictly pinned to ``v{version}``."""
    issues: list[str] = []
    for lineno, raw_target in _extract_markdown_targets(md_text):
        target = html.unescape(raw_target.strip())
        if not target:
            issues.append(f"L{lineno}: empty link target")
            continue
        if any(ch.isspace() or ord(ch) < 32 for ch in target) or "\\" in target:
            issues.append(f"L{lineno}: whitespace/control/backslash in link target {target!r}")
            continue
        if target.startswith("#"):
            continue
        parsed = urllib.parse.urlsplit(target)
        scheme = parsed.scheme.lower()
        if scheme != "https":
            issues.append(f"L{lineno}: relative or non-HTTPS link {target!r}")
            continue
        if not parsed.netloc or not parsed.hostname or parsed.username or parsed.password:
            issues.append(f"L{lineno}: malformed HTTPS URL {target!r}")
            continue
        repo_err = _validate_repo_url(lineno, target, parsed, version=version, repo_root=repo_root)
        if repo_err is not None:
            issues.append(repo_err)
    return issues


# ---------------------------------------------------------------------------
# Comment-immune stdlib GitHub Actions workflow YAML parser (for tests)
# ---------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single and (idx == 0 or line[idx - 1] != "\\"):
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1]
    return val


def _parse_yaml_list_inline(raw: str) -> list[str]:
    val = raw.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_unquote_yaml_scalar(item) for item in inner.split(",") if item.strip()]
    return [_unquote_yaml_scalar(val)] if val else []


def _consume_block_scalar(lines: list[str], start: int, parent_indent: int) -> tuple[str, int]:
    block: list[str] = []
    idx = start
    while idx < len(lines):
        raw = lines[idx]
        if raw.strip() == "":
            block.append("")
            idx += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent <= parent_indent:
            break
        block.append(raw)
        idx += 1
    return "\n".join(block), idx


def _new_job() -> dict[str, Any]:
    return {
        "if": None,
        "needs": [],
        "timeout-minutes": None,
        "permissions": {},
        "environment": {},
        "matrix_python": [],
        "steps": [],
    }


def _is_block_scalar(val: str) -> bool:
    return bool(re.fullmatch(r"[|>][+-]?\d*", val))


def _parse_step_line(
    lines: list[str],
    i: int,
    indent: int,
    text: str,
    cur_job: dict[str, Any],
    cur_step: dict[str, Any] | None,
    step_sub: str | None,
) -> tuple[dict[str, Any] | None, str | None, int]:
    if indent == 6 and text.startswith("- "):
        rest = text[2:].strip()
        if rest.startswith(("{", "[")):
            raise ValueError(f"Unsupported flow-style YAML step at L{i + 1}: {rest!r}")
        cur_step = {
            "name": None,
            "uses": None,
            "with": {},
            "env": {},
            "run": None,
            "if": None,
            "continue-on-error": None,
        }
        cur_job["steps"].append(cur_step)
        if ":" in rest:
            k, v = rest.split(":", 1)
            key, val = _unquote_yaml_scalar(k), v.strip()
            if key == "run" and _is_block_scalar(val):
                block, nxt = _consume_block_scalar(lines, i + 1, 8)
                cur_step["run"] = block
                return cur_step, None, nxt
            cur_step[key] = _unquote_yaml_scalar(val)
        return cur_step, None, i + 1

    if cur_step is not None and indent == 8 and ":" in text:
        k, v = text.split(":", 1)
        key, val = _unquote_yaml_scalar(k), v.strip()
        if key in {"with", "env"}:
            if val.startswith("{"):
                raise ValueError(f"Unsupported flow-style YAML mapping for {key} at L{i + 1}: {val!r}")
            if not val:
                return cur_step, key, i + 1
        if key == "run" and _is_block_scalar(val):
            block, nxt = _consume_block_scalar(lines, i + 1, 8)
            cur_step["run"] = block
            return cur_step, None, nxt
        cur_step[key] = _unquote_yaml_scalar(val)
        return cur_step, None, i + 1

    if cur_step is not None and step_sub in {"with", "env"} and indent == 10 and ":" in text:
        k, v = text.split(":", 1)
        key, val = _unquote_yaml_scalar(k), v.strip()
        if _is_block_scalar(val):
            block, nxt = _consume_block_scalar(lines, i + 1, 10)
            cur_step[step_sub][key] = block
            return cur_step, step_sub, nxt
        cur_step[step_sub][key] = _unquote_yaml_scalar(val)
    return cur_step, step_sub, i + 1


def _parse_job_header_line(
    indent: int, text: str, cur_job: dict[str, Any], job_sub: str | None
) -> str | None:
    if indent == 4 and ":" in text:
        k, v = text.split(":", 1)
        key, val = _unquote_yaml_scalar(k), v.strip()
        if key in {"permissions", "environment", "strategy", "steps"}:
            return key
        if key == "needs":
            if val:
                cur_job["needs"] = _parse_yaml_list_inline(val)
                return None
            return "needs"
        if key in {"if", "timeout-minutes"}:
            cur_job[key] = _unquote_yaml_scalar(val)
        return None
    if job_sub in {"permissions", "environment"} and indent == 6 and ":" in text:
        k, v = text.split(":", 1)
        cur_job[job_sub][_unquote_yaml_scalar(k)] = _unquote_yaml_scalar(v)
    elif job_sub == "needs" and indent == 6 and text.startswith("- "):
        cur_job["needs"].append(_unquote_yaml_scalar(text[2:]))
    elif job_sub == "strategy" and text.startswith("python-version:"):
        _, v = text.split(":", 1)
        cur_job["matrix_python"] = _parse_yaml_list_inline(v)
    return job_sub


def _parse_workflow_yaml(wf_text: str) -> dict[str, Any]:
    """Parse top-level triggers/permissions and per-job/per-step fields, immune to YAML comments."""
    lines = wf_text.splitlines()
    result: dict[str, Any] = {"on_triggers": set(), "on_tags": [], "permissions": {}, "jobs": {}}
    i = 0
    section: str | None = None
    on_state = [False, False]  # [in_push, in_tags]
    cur_job: dict[str, Any] | None = None
    job_sub: str | None = None
    cur_step: dict[str, Any] | None = None
    step_sub: str | None = None

    while i < len(lines):
        cleaned = _strip_yaml_comment(lines[i])
        if not cleaned.strip():
            i += 1
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        text = cleaned.strip()
        if indent == 0:
            section = text[:-1] if text in {"on:", "permissions:", "jobs:"} else None
            on_state = [False, False]
            cur_job = cur_step = job_sub = step_sub = None
            i += 1
            continue
        if section == "on":
            if indent == 2 and text.endswith(":"):
                trig = text[:-1].strip()
                result["on_triggers"].add(trig)
                on_state = [trig == "push", False]
            elif indent == 4 and on_state[0] and text == "tags:":
                on_state[1] = True
            elif indent >= 6 and on_state[1] and text.startswith("- "):
                result["on_tags"].append(_unquote_yaml_scalar(text[2:]))
        elif section == "permissions" and indent == 2 and ":" in text:
            k, v = text.split(":", 1)
            result["permissions"][k.strip()] = _unquote_yaml_scalar(v)
        elif section == "jobs":
            if indent == 2 and text.endswith(":"):
                cur_job = _new_job()
                result["jobs"][text[:-1].strip()] = cur_job
                job_sub = cur_step = step_sub = None
            elif cur_job is not None and job_sub == "steps" and indent >= 6:
                cur_step, step_sub, i = _parse_step_line(lines, i, indent, text, cur_job, cur_step, step_sub)
                continue
            elif cur_job is not None:
                job_sub = _parse_job_header_line(indent, text, cur_job, job_sub)
                cur_step = step_sub = None
        i += 1
    return result


def _eval_publish_pypi_if(expr: str, *, event_name: str, ref_type: str, ref: str) -> bool:
    """Evaluate the exact GitHub Actions condition expected on `publish-pypi`."""
    expected = (
        "github.event_name == 'push' && github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v')"
    )
    if expr.strip() != expected:
        raise AssertionError(f"Unexpected publish-pypi if expression: {expr!r} != {expected!r}")
    return event_name == "push" and ref_type == "tag" and ref.startswith("refs/tags/v")


def _shell_command_lines(run_text: str) -> list[str]:
    """Return non-empty, non-comment shell lines (stripping `#` comments outside quotes)."""
    cmds: list[str] = []
    for raw in run_text.splitlines():
        stripped = _strip_yaml_comment(raw).strip()
        if stripped:
            cmds.append(stripped)
    return cmds


def _find_step_index_with_cmd(steps: list[dict[str, Any]], needle: str) -> int:
    for idx, step in enumerate(steps):
        for line in _shell_command_lines(step.get("run") or ""):
            if needle in line and "||" not in line:
                return idx
    return -1


def _validate_step_hygiene(jobs: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for name, job in jobs.items():
        if not job["timeout-minutes"]:
            errors.append(f"Job {name} missing timeout-minutes")
        for idx, step in enumerate(job["steps"]):
            if (step.get("continue-on-error") or "").lower() == "true":
                errors.append(f"Step {name}[{idx}] must not set continue-on-error: true")
            if step.get("if") is not None:
                errors.append(f"Step {name}[{idx}] must not bypass release gates with step-level if:")
            run_text = step.get("run") or ""
            if re.search(r"\$\{\{\s*(?:github\.(?:ref|event|head_ref)|inputs\.)", run_text):
                errors.append(f"Direct expression interpolation in {name} step[{idx}] run block")
            if "secrets." in run_text or any("secrets." in str(v) for v in step.get("with", {}).values()):
                errors.append(f"Secret reference found in {name} step[{idx}]")
    return errors


def _validate_build_and_testpypi_order(jobs: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    b_steps = jobs["build"]["steps"]
    tag_idx = _find_step_index_with_cmd(b_steps, "scripts/verify_release.py verify-tag")
    build_idx = _find_step_index_with_cmd(b_steps, "python -m build --no-isolation --outdir dist")
    norm_idx = _find_step_index_with_cmd(b_steps, "scripts/verify_release.py normalize-sdist")
    dist_idx = _find_step_index_with_cmd(b_steps, "scripts/verify_release.py verify-dist")
    twine_idx = _find_step_index_with_cmd(b_steps, "twine check --strict")
    up_idx = next(
        (i for i, s in enumerate(b_steps) if (s.get("uses") or "").startswith("actions/upload-artifact@")), -1
    )
    if min(tag_idx, build_idx, norm_idx, dist_idx, twine_idx, up_idx) < 0:
        errors.append("build job missing required non-comment tag/build/normalize/dist/twine/upload steps")
    elif not (tag_idx < build_idx <= norm_idx < dist_idx <= twine_idx < up_idx):
        errors.append("build job steps are out of required gating order")

    tp_steps = jobs["publish-testpypi"]["steps"]
    dl_idx = next(
        (i for i, s in enumerate(tp_steps) if (s.get("uses") or "").startswith("actions/download-artifact@")),
        -1,
    )
    copy_idx = _find_step_index_with_cmd(tp_steps, 'Path("upload_dist")')
    pub_idx = next(
        (
            i
            for i, s in enumerate(tp_steps)
            if (s.get("uses") or "").startswith("pypa/gh-action-pypi-publish@")
        ),
        -1,
    )
    dig_idx = _find_step_index_with_cmd(tp_steps, "test.pypi.org/pypi/cupel-guard/")
    if min(dl_idx, copy_idx, pub_idx, dig_idx) < 0 or not (dl_idx < copy_idx < pub_idx < dig_idx):
        errors.append("publish-testpypi missing required ordered download -> copy -> publish -> digest steps")
    elif tp_steps[pub_idx].get("with", {}).get("packages-dir") != "upload_dist/":
        errors.append(
            "publish-testpypi must publish from upload_dist/ so attestations never contaminate dist/"
        )
    return errors


def _validate_publish_jobs(jobs: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for pub_name, env_name in (("publish-testpypi", "testpypi"), ("publish-pypi", "pypi")):
        job = jobs[pub_name]
        if job["permissions"] != {"id-token": "write"}:
            errors.append(f"{pub_name} permissions must be id-token: write only, got {job['permissions']!r}")
        if job["environment"].get("name") != env_name:
            errors.append(f"{pub_name} environment must be {env_name!r}, got {job['environment']!r}")
        if any((s.get("uses") or "").startswith("actions/checkout@") for s in job["steps"]):
            errors.append(f"{pub_name} must not check out repository code")
        if not any((s.get("uses") or "").startswith("pypa/gh-action-pypi-publish@") for s in job["steps"]):
            errors.append(f"{pub_name} missing pypa/gh-action-pypi-publish step")
    prod_if = jobs["publish-pypi"]["if"] or ""
    try:
        checks = (
            _eval_publish_pypi_if(prod_if, event_name="push", ref_type="tag", ref="refs/tags/v0.4.0"),
            not _eval_publish_pypi_if(
                prod_if, event_name="workflow_dispatch", ref_type="branch", ref="refs/heads/main"
            ),
            not _eval_publish_pypi_if(
                prod_if, event_name="workflow_dispatch", ref_type="tag", ref="refs/tags/v0.4.0"
            ),
            not _eval_publish_pypi_if(prod_if, event_name="push", ref_type="branch", ref="refs/heads/main"),
        )
        if not all(checks):
            errors.append(f"publish-pypi condition evaluated incorrectly: {prod_if!r}")
    except AssertionError as exc:
        errors.append(str(exc))
    return errors


def _validate_release_workflow_parsed(parsed: dict[str, Any]) -> list[str]:
    """Check all security and gating invariants on a parsed release.yml dict."""
    errors: list[str] = []
    if parsed["on_triggers"] != {"push", "workflow_dispatch"}:
        errors.append(f"Unexpected triggers: {parsed['on_triggers']!r}")
    if "v*.*.*" not in parsed["on_tags"]:
        errors.append(f"Missing v*.*.* tag trigger: {parsed['on_tags']!r}")
    if parsed["permissions"] != {"contents": "read"}:
        errors.append(f"Top-level permissions must be contents: read only, got {parsed['permissions']!r}")

    jobs = parsed["jobs"]
    if set(jobs.keys()) != {"build", "smoke", "publish-testpypi", "publish-pypi"}:
        errors.append(f"Unexpected job set: {sorted(jobs.keys())}")
        return errors

    errors.extend(_validate_step_hygiene(jobs))
    errors.extend(_validate_build_and_testpypi_order(jobs))
    errors.extend(
        f"Job {name} must not elevate permissions: {jobs[name]['permissions']!r}"
        for name in ("build", "smoke")
        if jobs[name]["permissions"]
    )
    errors.extend(_validate_publish_jobs(jobs))
    if set(jobs["smoke"]["matrix_python"]) != {"3.11", "3.13"}:
        errors.append(f"smoke matrix must be 3.11 & 3.13, got {jobs['smoke']['matrix_python']!r}")
    if jobs["publish-testpypi"]["needs"] != ["build", "smoke"]:
        errors.append(f"publish-testpypi needs mismatch: {jobs['publish-testpypi']['needs']!r}")
    if jobs["publish-pypi"]["needs"] != ["build", "smoke", "publish-testpypi"]:
        errors.append(f"publish-pypi needs mismatch: {jobs['publish-pypi']['needs']!r}")
    return errors


# ---------------------------------------------------------------------------
# Test suites
# ---------------------------------------------------------------------------


class TestReleaseMetadataAndCli(unittest.TestCase):
    def test_pyproject_metadata_pep639_and_py_typed(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        build_reqs = pyproject["build-system"]["requires"]
        self.assertTrue(
            any(
                req.startswith("setuptools>=") and int(req.split(">=", 1)[1].split(".")[0]) >= 77
                for req in build_reqs
            ),
            f"PEP 639 requires setuptools>=77 in build-system.requires, got {build_reqs!r}",
        )

        proj = pyproject["project"]
        self.assertEqual(proj["name"], "cupel-guard")
        self.assertEqual(proj["version"], "0.4.0")
        self.assertEqual(cupel.__version__, "0.4.0")
        self.assertEqual(proj["dependencies"], [])
        self.assertEqual(proj["license"], "Apache-2.0")
        self.assertEqual(proj["license-files"], ["LICENSE"])

        desc = proj["description"].lower()
        for phrase in ("static", "isolation", "geometric", "combinatorial"):
            self.assertIn(phrase, desc, f"Updated description should mention {phrase!r}")

        maintainers = proj.get("maintainers", [])
        self.assertEqual(maintainers, [{"name": "Emanuxl19"}])
        self.assertNotIn("authors", proj)
        self.assertNotIn("@", str(maintainers))

        keywords = proj.get("keywords", [])
        self.assertGreaterEqual(len(keywords), 5)

        classifiers = set(proj.get("classifiers", []))
        required_classifiers = {
            "Development Status :: 3 - Alpha",
            "Intended Audience :: Science/Research",
            "Intended Audience :: Developers",
            "Operating System :: OS Independent",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
            "Programming Language :: Python :: 3.13",
            "Topic :: Security",
            "Topic :: Scientific/Engineering",
            "Typing :: Typed",
        }
        self.assertTrue(
            required_classifiers <= classifiers,
            f"Missing classifiers: {sorted(required_classifiers - classifiers)}",
        )
        self.assertFalse(
            any(c.startswith("License ::") for c in classifiers),
            "PEP 639 license expression must not be combined with deprecated License :: classifiers",
        )

        urls = proj.get("urls", {})
        for key in ("Homepage", "Repository", "Issues", "Changelog", "Security"):
            self.assertIn(key, urls, f"Missing [project.urls] key: {key}")
            self.assertTrue(urls[key].startswith("https://"))
        self.assertEqual(urls["Changelog"], f"{REPO_URL}/blob/v{proj['version']}/CHANGELOG.md")
        self.assertEqual(urls["Security"], f"{REPO_URL}/blob/v{proj['version']}/SECURITY.md")

        py_typed = REPO_ROOT / "src" / "cupel" / "py.typed"
        self.assertTrue(py_typed.is_file(), "src/cupel/py.typed must exist for PEP 561 typing support")
        pkg_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
        self.assertIn("py.typed", pkg_data.get("cupel", []))

    def test_cli_version_flag_in_process_and_subprocess(self) -> None:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf), self.assertRaises(SystemExit) as ctx:
            cli.main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(out_buf.getvalue(), f"cupel-guard {cupel.__version__}\n")
        self.assertEqual(err_buf.getvalue(), "")

        proc = subprocess.run(
            [sys.executable, "-m", "cupel.cli", "--version"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), f"cupel-guard {cupel.__version__}")
        self.assertEqual(proc.stderr, "")


class TestReadmeChangelogSecurityInvariants(unittest.TestCase):
    def test_readme_has_no_relative_or_unpinned_repo_links(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"`v{cupel.__version__}` — alpha research release", readme)
        issues = _find_readme_link_issues(readme, version=cupel.__version__, repo_root=REPO_ROOT)
        self.assertEqual(issues, [], "README.md link issues:\n  " + "\n  ".join(issues))

    def test_readme_link_checker_catches_negative_controls_and_accepts_angle_brackets(self) -> None:
        ver = cupel.__version__
        bad_samples = [
            "[![License](https://img.shields.io/badge/x-blue.svg)](LICENSE)",
            f"[![CI]({REPO_URL}/actions/workflows/ci.yml/badge.svg)]({REPO_URL}/actions/workflows/ci.yml)",
            "See [sec](SECURITY.md).",
            "See [x]( LICENSE).",
            "See [x](<my license.md>).",
            "[ref]:\n  LICENSE\n\nUse [ref].",
            "> [ref]: SECURITY.md\n>\n> Use [ref].",
            "- [ref]: SECURITY.md\n\nSee [ref].",
            "<img src=diagram.png>",
            f"<{REPO_URL}/blob/main/LICENSE>",
            "See [bad](https:///).",
            "See [dot-owner](https://github.com/./Emanuxl19/cupel/blob/main/LICENSE).",
            "See [ent](https://github.com/&#46;/Emanuxl19/cupel/blob/main/LICENSE).",
            f"See [raw-esc]({RAW_REPO_URL}/v{ver}/../cupel/LICENSE).",
            "See [upper](https://GITHUB.COM/emanuxl19/cupel/blob/main/LICENSE).",
            f"See [main]({REPO_URL}/blob/main/LICENSE).",
            f"See [old]({REPO_URL}/blob/v0.3.0/LICENSE).",
            f"See [missing]({REPO_URL}/blob/v{ver}/does-not-exist.md).",
            f"See [wrong-kind]({REPO_URL}/blob/v{ver}/corpus/blind-holdout-v3-authoring).",
            f"See [raw-main]({RAW_REPO_URL}/main/LICENSE).",
            f"See [pct]({REPO_URL}/blob/v{ver}/%2e%2e/LICENSE).",
            "[ref]: LICENSE",
            '<a href="SECURITY.md">sec</a>',
            "![img](diagram.png)",
        ]
        for sample in bad_samples:
            with self.subTest(sample=sample):
                found = _find_readme_link_issues(sample, version=ver, repo_root=REPO_ROOT)
                self.assertNotEqual(found, [], f"Checker failed to reject: {sample}")

        good_sample = (
            f"[![CI Workflow](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)]({REPO_URL}/blob/v{ver}/.github/workflows/ci.yml)\n"
            f"[![License](https://img.shields.io/badge/x-blue.svg)]({REPO_URL}/blob/v{ver}/LICENSE)\n"
            f"[angle](<{REPO_URL}/blob/v{ver}/LICENSE>)\n"
            f"[dir]({REPO_URL}/tree/v{ver}/corpus/blind-holdout-v3-authoring)\n"
            "``[code](LICENSE)``\n"
            "```bash\ncupel-guard audit [not](a_link.py)\n```\n"
        )
        self.assertEqual(_find_readme_link_issues(good_sample, version=ver, repo_root=REPO_ROOT), [])

    def test_changelog_and_security_docs_match_registered_backends_and_boundaries(self) -> None:
        changelog_path = REPO_ROOT / "CHANGELOG.md"
        self.assertTrue(changelog_path.is_file(), "CHANGELOG.md must exist")
        changelog = changelog_path.read_text(encoding="utf-8")
        security = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn(f"[{cupel.__version__}]", changelog)
        for required in (
            "20.9%",
            "subprocess",
            "container",
            "init",
            "/proc/<ppid>/environ",
            "cupel-guard evaluate --spec",
            "notebook auditing",
            "POSIX",
        ):
            self.assertIn(required, changelog, f"CHANGELOG.md should document {required!r}")

        self.assertIn("/proc/<ppid>/environ", security)
        self.assertIn("`HOME` on POSIX", security)
        self.assertIn("best-effort process-tree termination", security)
        self.assertIn("`O_NOFOLLOW` IPC read on POSIX", security)

        # Every documented `*_v1` certifier ID must exist in BUILTIN_CERTIFICATE_BACKENDS,
        # and all registered backends must appear in SECURITY.md and CHANGELOG.md.
        registered = set(BUILTIN_CERTIFICATE_BACKENDS.keys())
        for doc_name, text in (("SECURITY.md", security), ("CHANGELOG.md", changelog), ("README.md", readme)):
            found_ids = set(re.findall(r"`((?:interval|exact)_[a-z0-9_]+_v1)`", text))
            unknown = found_ids - registered
            self.assertEqual(
                unknown, set(), f"{doc_name} references unregistered certifier IDs: {sorted(unknown)}"
            )
            if doc_name in {"SECURITY.md", "CHANGELOG.md"}:
                self.assertEqual(
                    found_ids,
                    registered,
                    f"{doc_name} must list all registered L3 certifier IDs: missing {sorted(registered - found_ids)}",
                )


class TestReleaseWorkflowVerifyAndSmoke(unittest.TestCase):
    def test_release_workflow_parsed_security_and_mutation_controls(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
        self.assertTrue(wf_path.is_file(), ".github/workflows/release.yml must exist")
        wf_text = wf_path.read_text(encoding="utf-8")
        parsed = _parse_workflow_yaml(wf_text)
        self.assertEqual(_validate_release_workflow_parsed(parsed), [])

        # Confirm build invokes verify_release.py, enforces UserWarning/DeprecationWarning, and twine --strict
        build_runs = "\n".join(s.get("run") or "" for s in parsed["jobs"]["build"]["steps"])
        self.assertIn("scripts/verify_release.py verify-tag", build_runs)
        self.assertIn("scripts/verify_release.py verify-dist", build_runs)
        self.assertIn("twine check --strict", build_runs)
        build_envs = [s.get("env", {}) for s in parsed["jobs"]["build"]["steps"]]
        self.assertTrue(
            any("error::UserWarning" in e.get("PYTHONWARNINGS", "") for e in build_envs),
            "Build step must turn UserWarning (SetuptoolsDeprecationWarning) into an error",
        )

        # Mutation negative controls: disabling guards or injecting expressions MUST be caught
        mutated_prod_if = wf_text.replace(
            "if: github.event_name == 'push' && github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v')",
            "if: true # github.event_name == 'push' && github.ref_type == 'tag' && startsWith(github.ref, 'refs/tags/v')",
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_prod_if)), [])

        mutated_injection = wf_text.replace(
            'twine check --strict "dist/cupel_guard-${VERSION}-py3-none-any.whl" "dist/cupel_guard-${VERSION}.tar.gz"',
            'echo "${{ github.ref_name }}"\n          twine check --strict "dist/cupel_guard-${VERSION}-py3-none-any.whl" "dist/cupel_guard-${VERSION}.tar.gz"',
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_injection)), [])

        # F8 Cycle 2 mutation controls: continue-on-error, commented tag gate, folded `run: >-`, flow checkout
        mutated_coe = wf_text.replace(
            "      - name: Verify TestPyPI serves exact matching SHA256 digests against untouched dist/",
            "      - name: Verify TestPyPI serves exact matching SHA256 digests against untouched dist/\n        continue-on-error: true",
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_coe)), [])

        mutated_comment_tag = wf_text.replace(
            "        run: python scripts/verify_release.py verify-tag",
            "        run: |\n          # python scripts/verify_release.py verify-tag\n          true",
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_comment_tag)), [])

        mutated_folded = wf_text.replace(
            "        run: python scripts/verify_release.py verify-tag",
            "        run: >-\n          echo ${{ github.ref_name }}\n          python scripts/verify_release.py verify-tag",
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_folded)), [])

        mutated_flow_step = wf_text.replace(
            "      - name: Install pinned build, setuptools, and twine tools",
            "      - { uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 }\n      - name: Install pinned build, setuptools, and twine tools",
        )
        with self.assertRaises(ValueError):
            _parse_workflow_yaml(mutated_flow_step)

        # F8 Cycle 3 mutation controls: quoted "if", quoted "uses" unpinned checkout, and `|| true` on twine
        mutated_quoted_if = wf_text.replace(
            "      - name: Verify version metadata and tag match",
            '      - name: Verify version metadata and tag match\n        "if": ${{ false }}',
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_quoted_if)), [])

        mutated_quoted_uses = wf_text.replace(
            "      - name: Install pinned build, setuptools, and twine tools",
            '      - "uses": actions/checkout@v4\n      - name: Install pinned build, setuptools, and twine tools',
        )
        parsed_qu = _parse_workflow_yaml(mutated_quoted_uses)
        self.assertTrue(
            any(
                s.get("uses") == "actions/checkout@v4"
                and s.get("with", {}).get("persist-credentials") != "false"
                for s in parsed_qu["jobs"]["build"]["steps"]
            )
        )

        mutated_or_true = wf_text.replace(
            'twine check --strict "dist/cupel_guard-${VERSION}-py3-none-any.whl" "dist/cupel_guard-${VERSION}.tar.gz"',
            'twine check --strict "dist/cupel_guard-${VERSION}-py3-none-any.whl" "dist/cupel_guard-${VERSION}.tar.gz" || true',
        )
        self.assertNotEqual(_validate_release_workflow_parsed(_parse_workflow_yaml(mutated_or_true)), [])

        # F3 regression: execute BOTH the copy-to-upload_dist step AND the post-upload TestPyPI digest step
        # from publish-testpypi, writing simulated `.publish.attestation` sidecars into upload_dist/ in between.
        tp_steps = parsed["jobs"]["publish-testpypi"]["steps"]
        copy_step = next(s for s in tp_steps if "copy to upload staging" in (s.get("name") or ""))
        digest_step = next(
            s
            for s in tp_steps
            if "Verify TestPyPI serves exact matching SHA256 digests" in (s.get("name") or "")
        )

        def _extract_heredoc(run_body: str) -> str:
            m_py = re.search(r"python3 - <<'PY'\n(.*?)\n\s*PY\s*$", run_body, re.DOTALL)
            self.assertIsNotNone(m_py, "publish-testpypi step must contain inline python3 heredoc")
            assert m_py is not None
            return "\n".join(
                line[10:] if line.startswith(" " * 10) else line for line in m_py.group(1).splitlines()
            )

        copy_src = _extract_heredoc(copy_step["run"])
        py_src = _extract_heredoc(digest_step["run"])

        ver = cupel.__version__
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            dist = tmp_path / "dist"
            dist.mkdir()
            whl = dist / f"cupel_guard-{ver}-py3-none-any.whl"
            sdist = dist / f"cupel_guard-{ver}.tar.gz"
            whl.write_bytes(b"wheel-bytes")
            sdist.write_bytes(b"sdist-bytes")
            whl_sha = hashlib.sha256(b"wheel-bytes").hexdigest()
            sdist_sha = hashlib.sha256(b"sdist-bytes").hexdigest()

            copy_res = subprocess.run(
                [sys.executable, "-c", copy_src],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(copy_res.returncode, 0, copy_res.stderr)
            upload_dist = tmp_path / "upload_dist"
            # F3 regression: verify staging actually received byte-identical copies of both archives
            self.assertEqual(sorted(p.name for p in upload_dist.iterdir()), sorted([whl.name, sdist.name]))
            self.assertEqual((upload_dist / whl.name).read_bytes(), whl.read_bytes())
            self.assertEqual((upload_dist / sdist.name).read_bytes(), sdist.read_bytes())
            # Simulate pypa/gh-action-pypi-publish writing PEP 740 attestation sidecars inside upload_dist/
            (upload_dist / f"{whl.name}.publish.attestation").write_text("{}", encoding="utf-8")
            (upload_dist / f"{sdist.name}.publish.attestation").write_text("{}", encoding="utf-8")

            def _run_inline(remote_payload: dict[str, Any]) -> subprocess.CompletedProcess[str]:
                harness = (
                    "import io, json, urllib.request\n"
                    f"_DATA = json.dumps({remote_payload!r}).encode('utf-8')\n"
                    "class _Resp(io.BytesIO):\n"
                    "    status = 200\n"
                    "    def __enter__(self): return self\n"
                    "    def __exit__(self, *a): return False\n"
                    "urllib.request.urlopen = lambda req, timeout=20: _Resp(_DATA)\n" + py_src
                )
                return subprocess.run(
                    [sys.executable, "-c", harness],
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=15,
                )

            ok_res = _run_inline(
                {
                    "urls": [
                        {"filename": whl.name, "digests": {"sha256": whl_sha}},
                        {"filename": sdist.name, "digests": {"sha256": sdist_sha}},
                    ]
                }
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)

            bad_res = _run_inline(
                {
                    "urls": [
                        {"filename": whl.name, "digests": {"sha256": "f" * 64}},
                        {"filename": sdist.name, "digests": {"sha256": sdist_sha}},
                    ]
                }
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("digest mismatch", bad_res.stderr)

            extra = dist / "cupel_guard-0.3.0.zip"
            extra.write_bytes(b"extra")
            extra_res = _run_inline({"urls": []})
            self.assertNotEqual(extra_res.returncode, 0)
            self.assertIn("Expected 2 regular files", extra_res.stderr)

    def test_verify_release_tag_dist_and_testpypi_digest_behaviors(self) -> None:
        vr = _load_script_module("verify_release.py")
        ver = cupel.__version__

        # 1. Tag gate: matching tag & workflow_dispatch pass; mismatched tags fail closed
        self.assertEqual(vr.verify_tag(REPO_ROOT, event_name="push", ref_type="tag", ref_name=f"v{ver}"), ver)
        self.assertEqual(
            vr.verify_tag(REPO_ROOT, event_name="workflow_dispatch", ref_type="branch", ref_name="main"), ver
        )
        for bad_tag in ("v9.9.9", f"v{ver}-rc1", ver, ""):
            with self.subTest(bad_tag=bad_tag), self.assertRaises(ValueError):
                vr.verify_tag(REPO_ROOT, event_name="push", ref_type="tag", ref_name=bad_tag)
            with self.subTest(dispatch_bad_tag=bad_tag), self.assertRaises(ValueError):
                vr.verify_tag(REPO_ROOT, event_name="workflow_dispatch", ref_type="tag", ref_name=bad_tag)

        # 2. Dist gate: valid 2-file dist passes; extra file, missing py.typed/LICENSE, bad metadata fail closed
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dist = Path(tmp) / "dist"
            dist.mkdir()
            whl = dist / f"cupel_guard-{ver}-py3-none-any.whl"
            sdist = dist / f"cupel_guard-{ver}.tar.gz"
            valid_meta = (
                f"Metadata-Version: 2.4\nName: cupel-guard\nVersion: {ver}\n"
                "License-Expression: Apache-2.0\nLicense-File: LICENSE\n\nBody\n"
            )
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("cupel/py.typed", "")
                zf.writestr(f"cupel_guard-{ver}.dist-info/licenses/LICENSE", "Apache-2.0")
                zf.writestr(f"cupel_guard-{ver}.dist-info/METADATA", valid_meta)
            with tarfile.open(sdist, "w:gz") as tf:
                for rel, data in (
                    (f"cupel_guard-{ver}/src/cupel/py.typed", b""),
                    (f"cupel_guard-{ver}/LICENSE", b"A"),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))

            # F11 regression: normalizing two sdists built with different member orders/timestamps
            # yields byte-identical archives and SHA256 digests.
            sdist_b = Path(tmp) / f"cupel_guard-{ver}-alt.tar.gz"
            with tarfile.open(sdist_b, "w:gz") as tf:
                for rel, data, mtime in (
                    (f"cupel_guard-{ver}/LICENSE", b"A", 1700000100),
                    (f"cupel_guard-{ver}/src/cupel/py.typed", b"", 1700000200),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(data)
                    info.mtime = mtime
                    info.uid = 1000
                    tf.addfile(info, io.BytesIO(data))
            sha_a = vr.normalize_sdist(sdist, source_date_epoch=1796416086)
            sha_b = vr.normalize_sdist(sdist_b, source_date_epoch=1796416086)
            self.assertEqual(sha_a, sha_b)
            self.assertEqual(sdist.read_bytes(), sdist_b.read_bytes())

            digests = vr.verify_dist(dist, version=ver)
            self.assertEqual(set(digests.keys()), {whl.name, sdist.name})
            self.assertEqual(digests[whl.name], hashlib.sha256(whl.read_bytes()).hexdigest())
            self.assertEqual(digests[sdist.name], sha_a)

            # TestPyPI digest match passes; mismatch and missing file fail closed
            matching_resp = {
                "urls": [
                    {"filename": whl.name, "digests": {"sha256": digests[whl.name]}},
                    {"filename": sdist.name, "digests": {"sha256": digests[sdist.name]}},
                ]
            }
            self.assertEqual(
                vr.verify_testpypi_digests(
                    dist, version=ver, attempts=1, fetch_json=lambda _u: matching_resp
                ),
                digests,
            )

            mismatched_resp = {
                "urls": [
                    {"filename": whl.name, "digests": {"sha256": "0" * 64}},
                    {"filename": sdist.name, "digests": {"sha256": digests[sdist.name]}},
                ]
            }
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                vr.verify_testpypi_digests(
                    dist, version=ver, attempts=1, fetch_json=lambda _u: mismatched_resp
                )

            missing_resp = {"urls": [{"filename": whl.name, "digests": {"sha256": digests[whl.name]}}]}
            with self.assertRaisesRegex(ValueError, "missing expected artifact"):
                vr.verify_testpypi_digests(dist, version=ver, attempts=1, fetch_json=lambda _u: missing_resp)

            # Extra unvalidated file in dist/ (e.g. stray .zip) MUST fail closed
            extra = dist / "cupel_guard-0.3.0.zip"
            extra.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            with self.assertRaisesRegex(ValueError, "must contain exactly"):
                vr.verify_dist(dist, version=ver)
            extra.unlink()

            # F2 regression: misplaced wheel LICENSE (unrelated/LICENSE) MUST fail closed
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("cupel/py.typed", "")
                zf.writestr("unrelated/LICENSE", "Apache-2.0")
                zf.writestr(f"cupel_guard-{ver}.dist-info/METADATA", valid_meta)
            with self.assertRaisesRegex(ValueError, "licenses/LICENSE"):
                vr.verify_dist(dist, version=ver)

            # F2 Cycle 3 regression: non-regular Unix modes (FIFO / DIR without trailing slash) MUST fail closed
            for unix_mode in (stat.S_IFIFO | 0o644, stat.S_IFDIR | 0o755):
                with zipfile.ZipFile(whl, "w") as zf:
                    zf.writestr("cupel/py.typed", "")
                    lic_info = zipfile.ZipInfo(f"cupel_guard-{ver}.dist-info/licenses/LICENSE")
                    lic_info.external_attr = unix_mode << 16
                    zf.writestr(lic_info, "Apache-2.0")
                    zf.writestr(f"cupel_guard-{ver}.dist-info/METADATA", valid_meta)
                with (
                    self.subTest(unix_mode=oct(unix_mode)),
                    self.assertRaisesRegex(ValueError, "regular file"),
                ):
                    vr.verify_dist(dist, version=ver)

            # F2 regression: missing cupel/py.typed MUST fail closed
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr(f"cupel_guard-{ver}.dist-info/licenses/LICENSE", "Apache-2.0")
                zf.writestr(f"cupel_guard-{ver}.dist-info/METADATA", valid_meta)
            with self.assertRaisesRegex(ValueError, "py.typed"):
                vr.verify_dist(dist, version=ver)

            # Restore valid wheel; F2 regression: dangling symlink members in sdist MUST fail closed
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("cupel/py.typed", "")
                zf.writestr(f"cupel_guard-{ver}.dist-info/licenses/LICENSE", "Apache-2.0")
                zf.writestr(f"cupel_guard-{ver}.dist-info/METADATA", valid_meta)
            with tarfile.open(sdist, "w:gz") as tf:
                for rel in (f"cupel_guard-{ver}/src/cupel/py.typed", f"cupel_guard-{ver}/LICENSE"):
                    sym = tarfile.TarInfo(rel)
                    sym.type = tarfile.SYMTYPE
                    sym.linkname = "/nonexistent/target"
                    tf.addfile(sym)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                vr.verify_dist(dist, version=ver)

    def test_warning_env_turns_userwarning_subclass_into_error(self) -> None:
        env = dict(os.environ)
        env["PYTHONWARNINGS"] = "error::UserWarning,error::DeprecationWarning"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import warnings\nclass FakeSetuptoolsDeprecation(UserWarning): pass\nwarnings.warn('dep', FakeSetuptoolsDeprecation)",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertNotEqual(proc.returncode, 0, "UserWarning subclass must fail under build PYTHONWARNINGS")
        self.assertIn("FakeSetuptoolsDeprecation", proc.stderr)

    def test_smoke_release_resolver_preserves_symlinked_venv_and_rejects_bad_evals(self) -> None:
        sr = _load_script_module("smoke_release.py")

        # F1 regression: symlinked venv Python executable must resolve launcher inside venv scripts dir
        # without calling .resolve() on sys.executable (which jumps out of POSIX virtualenvs).
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            venv_bin = Path(tmp) / "venv" / "bin"
            base_bin = Path(tmp) / "base" / "bin"
            venv_bin.mkdir(parents=True)
            base_bin.mkdir(parents=True)
            launcher = venv_bin / "cupel-guard"
            launcher.write_text("#!/bin/sh\n", encoding="utf-8")
            with (
                patch.object(sr.sysconfig, "get_path", return_value=str(venv_bin)),
                patch.object(sr.sys, "executable", str(base_bin / "python3")),
            ):
                self.assertEqual(sr._resolve_cli_command(False), [str(launcher)])

            # Fallback when sysconfig returns None still preserves venv parent without .resolve()
            with (
                patch.object(sr.sysconfig, "get_path", return_value=None),
                patch.object(sr.sys, "executable", str(venv_bin / "python3")),
            ):
                self.assertEqual(sr._resolve_cli_command(False), [str(launcher)])

        # F4 regressions: inverted bounds, huge intervals, NaN fitness, string/bool scores, invalid flags
        good_matmul = {
            "ok": True,
            "certified_valid": True,
            "repaired": False,
            "rejection_reason": None,
            "violations": [],
            "score": 8.0,
            "score_lower_bound": 8.0,
            "score_upper_bound": 8.0,
            "openevolve_metrics": {"certified": 1.0, "combined_score": 1.0 / 9.0},
        }
        self.assertEqual(
            sr._assert_certified_eval(
                good_matmul,
                label="matmul",
                expected_score=8.0,
                exact_singleton=True,
                expected_fitness=1.0 / 9.0,
            ),
            8.0,
        )

        bad_matmul_cases: list[tuple[str, dict[str, Any]]] = [
            (
                "inverted_bounds",
                {**good_matmul, "score_lower_bound": 8.0 + 5e-13, "score_upper_bound": 8.0 - 5e-13},
            ),
            ("wide_bounds", {**good_matmul, "score_lower_bound": -1e99, "score_upper_bound": 1e99}),
            (
                "nan_fitness",
                {**good_matmul, "openevolve_metrics": {"certified": 1.0, "combined_score": float("nan")}},
            ),
            (
                "inf_fitness",
                {**good_matmul, "openevolve_metrics": {"certified": 1.0, "combined_score": float("inf")}},
            ),
            ("string_score", {**good_matmul, "score": "8.0"}),
            ("bool_score", {**good_matmul, "score": True}),
            ("not_ok", {**good_matmul, "ok": False}),
            ("not_certified", {**good_matmul, "certified_valid": False}),
            ("repaired_true", {**good_matmul, "repaired": True}),
            ("non_empty_violations", {**good_matmul, "violations": [{"code": "v"}]}),
            (
                "bad_certified_metric",
                {**good_matmul, "openevolve_metrics": {"certified": 0.0, "combined_score": 1.0 / 9.0}},
            ),
        ]
        for case_name, payload in bad_matmul_cases:
            with self.subTest(bad_matmul=case_name), self.assertRaises(AssertionError):
                sr._assert_certified_eval(
                    payload,
                    label="matmul",
                    expected_score=8.0,
                    exact_singleton=True,
                    expected_fitness=1.0 / 9.0,
                )

        # Wide interval on circle-packing must also be rejected
        exact_cp = Fraction(0.99 * (1.0 / 12)) * 26
        wide_cp = {
            **good_matmul,
            "score": float(exact_cp),
            "score_lower_bound": -1e99,
            "score_upper_bound": 1e99,
            "openevolve_metrics": {"certified": 1.0, "combined_score": float(exact_cp)},
        }
        with self.assertRaises(AssertionError):
            sr._assert_certified_eval(
                wide_cp,
                label="circle-packing",
                expected_exact=exact_cp,
                exact_singleton=False,
                expected_fitness=float(exact_cp),
            )

    def test_smoke_release_script_end_to_end_and_version_mismatch(self) -> None:
        smoke_script = REPO_ROOT / "scripts" / "smoke_release.py"
        self.assertTrue(smoke_script.is_file(), "scripts/smoke_release.py must exist")

        proc = subprocess.run(
            [
                sys.executable,
                str(smoke_script),
                "--expected-version",
                cupel.__version__,
                "--use-python-module",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("circle-packing", proc.stdout)
        self.assertIn("cap-set", proc.stdout)
        self.assertIn("matmul-tensor", proc.stdout)

        bad = subprocess.run(
            [
                sys.executable,
                str(smoke_script),
                "--expected-version",
                "9.9.9",
                "--use-python-module",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
