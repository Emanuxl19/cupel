"""Declarative ``problem.toml`` loader and fail-closed security validator for CUPEL.

Pure Python 3.11+ stdlib (``tomllib``, ``errno``, ``keyword``, ``math``, ``os``,
``stat``, ``re``). Zero internal or third-party dependencies. Validates structural
schema, path traversal hygiene, and CUPEL security invariants (C01, C02, C06, C07,
C08, and budget bounds) before any evaluator or runner executes untrusted code.
"""

from __future__ import annotations

import contextlib
import errno
import keyword
import math
import os
import re
import stat
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TypeGuard

_SUPPORTED_SCHEMA_VERSIONS = frozenset({"0.1"})
_ALLOWED_SANDBOX_MODES = frozenset({"auto", "subprocess", "bwrap", "container"})
_ALLOWED_IPC_MODES = frozenset({"json", "json_or_npz_no_pickle", "npz_no_pickle"})
_ALLOWED_OBJECTIVES = frozenset({"maximize", "minimize"})
_ALLOWED_FS_MODES = frozenset({"readonly", "tempdir", "isolated"})
_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "problem",
        "candidate",
        "evaluator",
        "sandbox",
        "certification",
        "budget",
        "adapters",
    }
)
_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "problem": frozenset({"id", "domain", "summary", "license", "source_repo", "source_commit"}),
    "candidate": frozenset({"language", "entrypoint", "seed_file", "mutable_regions", "output_schema"}),
    "evaluator": frozenset(
        {"host_module", "recomputes_score", "objective", "primary_metric", "reject_non_finite"}
    ),
    "sandbox": frozenset(
        {"mode", "network", "env_allowlist", "filesystem", "timeout_seconds", "memory_mb", "ipc"}
    ),
    "certification": frozenset({"required", "certifiers", "exact_tolerance", "auto_repair_ulps"}),
    "budget": frozenset({"max_llm_cost_usd", "max_iterations", "seeds", "track_tokens_by_role"}),
}
_WIN_RESERVED_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)

_MAX_SPEC_BYTES = 262_144  # 256 KiB cap against TOML memory DoS
_MAX_TIMEOUT_SECONDS = 3600.0
_MIN_MEMORY_MB = 16
_MAX_MEMORY_MB = 1_048_576
_MAX_EXACT_TOLERANCE = 1e-6

_ENV_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_SECRET_ENV_RE = re.compile(
    r"(\*|KEY|SECRET|TOKEN|PASS(WORD)?|CREDENTIAL|PRIVATE|AUTH|COOKIE)",
    re.IGNORECASE,
)
_HIJACK_ENV_RE = re.compile(
    r"\A(LD_|DYLD_|PYTHON|NODE_OPTIONS\Z|BASH_ENV\Z|ENV\Z|IFS\Z|PATH\Z)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SpecIssue:
    """One validation defect detected in a ``problem.toml`` specification."""

    code: str
    field: str
    severity: str
    message: str


@dataclass(frozen=True)
class ProblemSpec:
    """Validated, immutable representation of a CUPEL ``problem.toml`` contract."""

    schema_version: str
    problem_id: str
    domain: str
    summary: str
    language: str
    entrypoint: str
    objective: str
    primary_metric: str
    sandbox_mode: str
    network: str
    env_allowlist: tuple[str, ...]
    timeout_seconds: float
    memory_mb: int
    ipc: str
    certification_required: bool
    exact_tolerance: float
    max_llm_cost_usd: float | None = None
    max_iterations: int | None = None
    seeds: tuple[int, ...] = ()
    seed_file: str | None = None
    output_schema: str | None = None
    host_module: str | None = None
    filesystem: str | None = None
    certifiers: tuple[str, ...] = ()
    auto_repair_ulps: int = 0
    adapters: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["adapters"] = dict(self.adapters)
        return payload


@dataclass(frozen=True)
class SpecValidationReport:
    """Complete fail-closed outcome of loading and validating a ``problem.toml``."""

    valid: bool
    path: str
    spec: ProblemSpec | None
    issues: tuple[SpecIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "path": self.path,
            "issue_count": len(self.issues),
            "issues": [asdict(i) for i in self.issues],
            "spec": self.spec.to_dict() if self.spec is not None else None,
        }


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _is_strict_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _has_control_chars(val: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in val)


def _is_clean_token(val: Any) -> TypeGuard[str]:
    """Return True iff ``val`` is a non-empty string with no whitespace or control chars."""
    if not isinstance(val, str) or not val:
        return False
    if val != val.strip() or _has_control_chars(val):
        return False
    return not any(ch.isspace() for ch in val)


def _is_safe_relative_path(raw: Any) -> bool:
    if not isinstance(raw, str) or not raw:
        return False
    if raw != raw.strip() or _has_control_chars(raw):
        return False
    if ":" in raw or raw.startswith(("/", "\\", "~")) or raw.endswith(("/", "\\")):
        return False

    normalized = raw.replace("\\", "/")
    segments = normalized.split("/")
    for seg in segments:
        if seg in ("", ".", "..") or seg.endswith((" ", ".")):
            return False
        stem = seg.split(".", 1)[0].upper()
        if stem in _WIN_RESERVED_DEVICES:
            return False

    win_p = PureWindowsPath(raw)
    posix_p = PurePosixPath(normalized)
    if win_p.is_absolute() or posix_p.is_absolute() or win_p.drive:
        return False
    return bool(posix_p.parts) and ".." not in win_p.parts and ".." not in posix_p.parts


def validate_spec_dict(
    data: dict[str, Any],
    *,
    source_path: str = "<memory>",
) -> SpecValidationReport:
    """Validate a parsed ``problem.toml`` mapping against CUPEL security invariants."""
    issues: list[SpecIssue] = []

    def add(code: str, field_name: str, severity: str, message: str) -> None:
        issues.append(SpecIssue(code=code, field=field_name, severity=severity, message=message))

    if not isinstance(data, dict):
        add("SPEC-ROOT-TYPE", "<root>", "CRITICAL", "TOML root must be a table.")
        return SpecValidationReport(valid=False, path=source_path, spec=None, issues=tuple(issues))

    for top_key in sorted(k for k in data if k not in _ALLOWED_TOP_LEVEL_KEYS):
        add(
            "SPEC-UNKNOWN-KEY",
            str(top_key),
            "HIGH",
            f"Unknown top-level key or section {top_key!r} (fail-closed against typos).",
        )

    schema_version = data.get("schema_version")
    if not isinstance(schema_version, str) or schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
        add(
            "SPEC-SCHEMA-VERSION",
            "schema_version",
            "HIGH",
            f"Unsupported or missing schema_version {schema_version!r}; expected one of {sorted(_SUPPORTED_SCHEMA_VERSIONS)}.",
        )

    # Required top-level tables
    tables: dict[str, dict[str, Any]] = {}
    for section in ("problem", "candidate", "evaluator", "sandbox"):
        raw_sec = data.get(section)
        if not isinstance(raw_sec, dict):
            add(
                "SPEC-MISSING-SECTION",
                section,
                "CRITICAL",
                f"Required section [{section}] is missing or not a table.",
            )
            tables[section] = {}
        else:
            allowed_keys = _ALLOWED_SECTION_KEYS[section]
            for extra in sorted(k for k in raw_sec if k not in allowed_keys):
                add(
                    "SPEC-UNKNOWN-KEY",
                    f"{section}.{extra}",
                    "HIGH",
                    f"Unknown key {extra!r} in [{section}] (fail-closed against typos).",
                )
            tables[section] = raw_sec

    prob = tables["problem"]
    cand = tables["candidate"]
    ev = tables["evaluator"]
    sb = tables["sandbox"]

    # [problem]
    problem_id = prob.get("id")
    if not _is_clean_token(problem_id):
        add(
            "SPEC-PROBLEM-ID",
            "problem.id",
            "HIGH",
            "problem.id must be a clean non-empty identifier without whitespace or control chars.",
        )
        problem_id = ""
    domain = prob.get("domain")
    if not _is_clean_token(domain):
        add(
            "SPEC-PROBLEM-DOMAIN",
            "problem.domain",
            "HIGH",
            "problem.domain must be a clean non-empty token without whitespace or control chars.",
        )
        domain = ""
    summary = prob.get("summary", "")
    if not isinstance(summary, str) or _has_control_chars(summary):
        add(
            "SPEC-PROBLEM-SUMMARY",
            "problem.summary",
            "MEDIUM",
            "problem.summary must be a string without control characters.",
        )
        summary = ""
    for meta_key in ("license", "source_repo", "source_commit"):
        if meta_key in prob:
            meta_val = prob[meta_key]
            if not isinstance(meta_val, str) or not meta_val.strip() or _has_control_chars(meta_val):
                add(
                    f"SPEC-PROBLEM-{meta_key.upper()}",
                    f"problem.{meta_key}",
                    "MEDIUM",
                    f"problem.{meta_key} must be a non-empty string without control characters.",
                )

    # [candidate]
    language = cand.get("language")
    if not _is_clean_token(language):
        add(
            "SPEC-CAND-LANGUAGE",
            "candidate.language",
            "HIGH",
            "candidate.language must be a clean non-empty token without whitespace or control chars.",
        )
        language = ""
    entrypoint = cand.get("entrypoint")
    if not _is_clean_token(entrypoint):
        add(
            "SPEC-CAND-ENTRYPOINT",
            "candidate.entrypoint",
            "HIGH",
            "candidate.entrypoint must be a clean non-empty token without whitespace or control chars.",
        )
        entrypoint = ""
    elif language.lower() == "python" and (not entrypoint.isidentifier() or keyword.iskeyword(entrypoint)):
        add(
            "SPEC-CAND-ENTRYPOINT",
            "candidate.entrypoint",
            "HIGH",
            f"candidate.entrypoint {entrypoint!r} is not a valid non-keyword Python identifier.",
        )

    seed_file: str | None = None
    output_schema: str | None = None
    for path_key in ("seed_file", "output_schema"):
        if path_key in cand:
            if not _is_safe_relative_path(cand[path_key]):
                add(
                    "SPEC-PATH-UNSAFE",
                    f"candidate.{path_key}",
                    "HIGH",
                    f"candidate.{path_key} must be a safe relative path without traversal.",
                )
            elif path_key == "seed_file":
                seed_file = cand[path_key]
            else:
                output_schema = cand[path_key]

    if "mutable_regions" in cand:
        mr = cand["mutable_regions"]
        if not isinstance(mr, list) or not all(isinstance(x, str) and x.strip() for x in mr):
            add(
                "SPEC-CAND-REGIONS",
                "candidate.mutable_regions",
                "MEDIUM",
                "candidate.mutable_regions must be a list of non-empty strings.",
            )

    # [evaluator]
    host_module: str | None = None
    if "host_module" in ev:
        if not _is_safe_relative_path(ev["host_module"]):
            add(
                "SPEC-PATH-UNSAFE",
                "evaluator.host_module",
                "HIGH",
                "evaluator.host_module must be a safe relative path without traversal.",
            )
        else:
            host_module = ev["host_module"]
    if ev.get("recomputes_score") is not True:
        add(
            "SPEC-C06-SELF-SCORE",
            "evaluator.recomputes_score",
            "CRITICAL",
            "evaluator.recomputes_score must be true (host must never trust candidate self-reported scores).",
        )
    if ev.get("reject_non_finite") is not True:
        add(
            "SPEC-C07-NON-FINITE",
            "evaluator.reject_non_finite",
            "HIGH",
            "evaluator.reject_non_finite must be true to block NaN/±inf score inflation.",
        )
    objective = ev.get("objective")
    if not isinstance(objective, str) or objective not in _ALLOWED_OBJECTIVES:
        add(
            "SPEC-EVAL-OBJECTIVE",
            "evaluator.objective",
            "HIGH",
            f"evaluator.objective must be one of {sorted(_ALLOWED_OBJECTIVES)}, got {objective!r}.",
        )
        objective = ""
    primary_metric = ev.get("primary_metric")
    if not _is_clean_token(primary_metric):
        add(
            "SPEC-EVAL-METRIC",
            "evaluator.primary_metric",
            "HIGH",
            "evaluator.primary_metric must be a clean non-empty token without whitespace or control chars.",
        )
        primary_metric = ""

    # [sandbox]
    sb_mode = sb.get("mode")
    if not isinstance(sb_mode, str) or sb_mode not in _ALLOWED_SANDBOX_MODES:
        add(
            "SPEC-C01-SANDBOX-MODE",
            "sandbox.mode",
            "CRITICAL",
            f"sandbox.mode must be one of {sorted(_ALLOWED_SANDBOX_MODES)} (in-process execution forbidden), got {sb_mode!r}.",
        )
        sb_mode = ""
    network = sb.get("network")
    if network != "deny":
        add(
            "SPEC-C01-NETWORK",
            "sandbox.network",
            "HIGH",
            f"sandbox.network must be 'deny' to prevent secret exfiltration, got {network!r}.",
        )
    filesystem: str | None = None
    if "filesystem" in sb:
        fs_val = sb["filesystem"]
        if not isinstance(fs_val, str) or fs_val not in _ALLOWED_FS_MODES:
            add(
                "SPEC-C01-FILESYSTEM",
                "sandbox.filesystem",
                "MEDIUM",
                f"sandbox.filesystem must be one of {sorted(_ALLOWED_FS_MODES)}, got {fs_val!r}.",
            )
        else:
            filesystem = fs_val

    raw_env = sb.get("env_allowlist", [])
    clean_env_list: list[str] = []
    if not isinstance(raw_env, list) or not all(isinstance(v, str) for v in raw_env):
        add(
            "SPEC-C01-ENV-ALLOWLIST",
            "sandbox.env_allowlist",
            "HIGH",
            "sandbox.env_allowlist must be a list of strings.",
        )
    else:
        for var_name in raw_env:
            if _SECRET_ENV_RE.search(var_name):
                add(
                    "SPEC-C01-ENV-SECRET",
                    "sandbox.env_allowlist",
                    "CRITICAL",
                    f"Forbidden wildcard or secret-like variable {var_name!r} in sandbox.env_allowlist.",
                )
            elif not _ENV_NAME_RE.match(var_name):
                add(
                    "SPEC-C01-ENV-INVALID",
                    "sandbox.env_allowlist",
                    "HIGH",
                    f"Malformed environment variable name {var_name!r} in sandbox.env_allowlist.",
                )
            elif _HIJACK_ENV_RE.match(var_name):
                add(
                    "SPEC-C01-ENV-HIJACK",
                    "sandbox.env_allowlist",
                    "CRITICAL",
                    f"Forbidden interpreter/linker hijacking variable {var_name!r} in sandbox.env_allowlist.",
                )
            else:
                clean_env_list.append(var_name)

    timeout_raw = sb.get("timeout_seconds")
    if not _is_finite_number(timeout_raw) or not (0 < float(timeout_raw) <= _MAX_TIMEOUT_SECONDS):
        add(
            "SPEC-SANDBOX-TIMEOUT",
            "sandbox.timeout_seconds",
            "HIGH",
            f"sandbox.timeout_seconds must be a finite number in (0, {_MAX_TIMEOUT_SECONDS}], got {timeout_raw!r}.",
        )
        timeout_val = 0.0
    else:
        timeout_val = float(timeout_raw)

    mem_raw = sb.get("memory_mb")
    if not _is_strict_int(mem_raw) or not (_MIN_MEMORY_MB <= mem_raw <= _MAX_MEMORY_MB):
        add(
            "SPEC-SANDBOX-MEMORY",
            "sandbox.memory_mb",
            "HIGH",
            f"sandbox.memory_mb must be an integer in [{_MIN_MEMORY_MB}, {_MAX_MEMORY_MB}], got {mem_raw!r}.",
        )
        mem_val = 0
    else:
        mem_val = mem_raw

    ipc = sb.get("ipc")
    if not isinstance(ipc, str) or ipc not in _ALLOWED_IPC_MODES:
        add(
            "SPEC-C02-UNSAFE-IPC",
            "sandbox.ipc",
            "CRITICAL",
            f"sandbox.ipc must be one of {sorted(_ALLOWED_IPC_MODES)} (pickle/dill/marshal forbidden), got {ipc!r}.",
        )
        ipc = ""

    # [certification] (optional unless geometry.* domain; strict when present)
    cert_required = False
    exact_tol = 0.0
    certifiers_tuple: tuple[str, ...] = ()
    auto_repair_ulps = 0
    if "certification" in data:
        cert = data["certification"]
        if not isinstance(cert, dict):
            add("SPEC-CERT-TYPE", "certification", "HIGH", "[certification] must be a table.")
        else:
            for extra in sorted(k for k in cert if k not in _ALLOWED_SECTION_KEYS["certification"]):
                add(
                    "SPEC-UNKNOWN-KEY",
                    f"certification.{extra}",
                    "HIGH",
                    f"Unknown key {extra!r} in [certification] (fail-closed against typos).",
                )
            req_val = cert.get("required", False)
            if not isinstance(req_val, bool):
                add(
                    "SPEC-CERT-REQUIRED",
                    "certification.required",
                    "HIGH",
                    "certification.required must be boolean.",
                )
            else:
                cert_required = req_val

            if "certifiers" in cert:
                raw_certs = cert["certifiers"]
                if not isinstance(raw_certs, list) or not all(_is_clean_token(c) for c in raw_certs):
                    add(
                        "SPEC-CERT-CERTIFIERS",
                        "certification.certifiers",
                        "HIGH",
                        "certification.certifiers must be a list of clean non-empty identifier strings.",
                    )
                else:
                    certifiers_tuple = tuple(raw_certs)

            if cert_required and not certifiers_tuple:
                add(
                    "SPEC-CERT-CERTIFIERS",
                    "certification.certifiers",
                    "HIGH",
                    "certification.certifiers must be non-empty when certification.required is true.",
                )

            tol_raw = cert.get("exact_tolerance", 0.0)
            if not _is_finite_number(tol_raw) or float(tol_raw) < 0.0:
                add(
                    "SPEC-C08-LOOSE-TOL",
                    "certification.exact_tolerance",
                    "HIGH",
                    f"certification.exact_tolerance must be finite >= 0.0, got {tol_raw!r}.",
                )
            elif float(tol_raw) > _MAX_EXACT_TOLERANCE:
                add(
                    "SPEC-C08-LOOSE-TOL",
                    "certification.exact_tolerance",
                    "HIGH",
                    f"certification.exact_tolerance {float(tol_raw):g} exceeds strict limit {_MAX_EXACT_TOLERANCE:g}.",
                )
            else:
                exact_tol = float(tol_raw)

            if "auto_repair_ulps" in cert:
                ulps = cert["auto_repair_ulps"]
                if not _is_strict_int(ulps) or ulps < 0:
                    add(
                        "SPEC-CERT-ULPS",
                        "certification.auto_repair_ulps",
                        "MEDIUM",
                        "certification.auto_repair_ulps must be a non-negative integer.",
                    )
                else:
                    auto_repair_ulps = ulps

    domain_low = domain.lower()
    if (domain_low == "geometry" or domain_low.startswith("geometry.")) and not cert_required:
        add(
            "SPEC-C08-CERT-REQUIRED",
            "certification.required",
            "CRITICAL",
            f"Domain {domain!r} requires [certification] with required = true (C08 exact certification).",
        )

    # [budget] (optional)
    max_cost: float | None = None
    max_iter: int | None = None
    seeds_tuple: tuple[int, ...] = ()
    if "budget" in data:
        bud = data["budget"]
        if not isinstance(bud, dict):
            add("SPEC-BUDGET-TYPE", "budget", "HIGH", "[budget] must be a table.")
        else:
            for extra in sorted(k for k in bud if k not in _ALLOWED_SECTION_KEYS["budget"]):
                add(
                    "SPEC-UNKNOWN-KEY",
                    f"budget.{extra}",
                    "HIGH",
                    f"Unknown key {extra!r} in [budget] (fail-closed against typos).",
                )
            if "max_llm_cost_usd" in bud:
                cost_raw = bud["max_llm_cost_usd"]
                if not _is_finite_number(cost_raw) or float(cost_raw) < 0.0:
                    add(
                        "SPEC-BUDGET-COST",
                        "budget.max_llm_cost_usd",
                        "HIGH",
                        f"budget.max_llm_cost_usd must be finite >= 0.0, got {cost_raw!r}.",
                    )
                else:
                    max_cost = float(cost_raw)
            if "max_iterations" in bud:
                it_raw = bud["max_iterations"]
                if not _is_strict_int(it_raw) or it_raw < 1:
                    add(
                        "SPEC-BUDGET-ITER",
                        "budget.max_iterations",
                        "HIGH",
                        f"budget.max_iterations must be an integer >= 1, got {it_raw!r}.",
                    )
                else:
                    max_iter = it_raw
            if "seeds" in bud:
                seeds_raw = bud["seeds"]
                if (
                    not isinstance(seeds_raw, list)
                    or not seeds_raw
                    or not all(_is_strict_int(s) for s in seeds_raw)
                ):
                    add(
                        "SPEC-BUDGET-SEEDS",
                        "budget.seeds",
                        "MEDIUM",
                        "budget.seeds must be a non-empty list of integers.",
                    )
                elif len(set(seeds_raw)) != len(seeds_raw):
                    add(
                        "SPEC-BUDGET-SEEDS",
                        "budget.seeds",
                        "MEDIUM",
                        "budget.seeds must not contain duplicate seed values.",
                    )
                else:
                    seeds_tuple = tuple(seeds_raw)
            if "track_tokens_by_role" in bud and not isinstance(bud["track_tokens_by_role"], bool):
                add(
                    "SPEC-BUDGET-TOKENS",
                    "budget.track_tokens_by_role",
                    "MEDIUM",
                    "budget.track_tokens_by_role must be boolean.",
                )

    # [adapters] (optional)
    adapter_pairs: list[tuple[str, str]] = []
    if "adapters" in data:
        ad = data["adapters"]
        if not isinstance(ad, dict):
            add("SPEC-ADAPTERS-TYPE", "adapters", "MEDIUM", "[adapters] must be a table.")
        else:
            for k in sorted(ad):
                v = ad[k]
                if not _is_clean_token(k):
                    add(
                        "SPEC-ADAPTERS-KEY",
                        f"adapters.{k}",
                        "MEDIUM",
                        f"Adapter name {k!r} must be a clean non-empty identifier without whitespace.",
                    )
                elif not _is_safe_relative_path(v):
                    add(
                        "SPEC-PATH-UNSAFE",
                        f"adapters.{k}",
                        "HIGH",
                        f"adapters.{k} must be a safe relative path without traversal.",
                    )
                else:
                    adapter_pairs.append((str(k), v))

    if issues:
        return SpecValidationReport(valid=False, path=source_path, spec=None, issues=tuple(issues))

    assert isinstance(schema_version, str)
    spec = ProblemSpec(
        schema_version=schema_version,
        problem_id=problem_id,
        domain=domain,
        summary=summary,
        language=language,
        entrypoint=entrypoint,
        objective=objective,
        primary_metric=primary_metric,
        sandbox_mode=sb_mode,
        network="deny",
        env_allowlist=tuple(clean_env_list),
        timeout_seconds=timeout_val,
        memory_mb=mem_val,
        ipc=ipc,
        certification_required=cert_required,
        exact_tolerance=exact_tol,
        max_llm_cost_usd=max_cost,
        max_iterations=max_iter,
        seeds=seeds_tuple,
        seed_file=seed_file,
        output_schema=output_schema,
        host_module=host_module,
        filesystem=filesystem,
        certifiers=certifiers_tuple,
        auto_repair_ulps=auto_repair_ulps,
        adapters=tuple(adapter_pairs),
    )
    return SpecValidationReport(valid=True, path=source_path, spec=spec, issues=())


def load_and_validate_spec(path: str | Path) -> SpecValidationReport:
    """Load a ``problem.toml`` file safely (bounded size, no symlink/FIFO) and validate it."""
    raw_path = os.fspath(path)
    p_str = str(raw_path)
    if "\x00" in p_str:
        return SpecValidationReport(
            valid=False,
            path=repr(p_str),
            spec=None,
            issues=(
                SpecIssue("SPEC-IO-ERROR", "<file>", "CRITICAL", "Spec path contains embedded NUL byte."),
            ),
        )

    try:
        p = Path(p_str)
        if p.is_symlink():
            return SpecValidationReport(
                valid=False,
                path=p_str,
                spec=None,
                issues=(
                    SpecIssue("SPEC-SYMLINK", "<file>", "HIGH", "Refusing to load symlinked spec file."),
                ),
            )
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(p_str, flags)
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
            return SpecValidationReport(
                valid=False,
                path=p_str,
                spec=None,
                issues=(
                    SpecIssue("SPEC-SYMLINK", "<file>", "HIGH", "Refusing to load symlinked spec file."),
                ),
            )
        return SpecValidationReport(
            valid=False,
            path=p_str,
            spec=None,
            issues=(SpecIssue("SPEC-IO-ERROR", "<file>", "CRITICAL", f"Cannot read spec file: {exc}"),),
        )

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return SpecValidationReport(
                valid=False,
                path=p_str,
                spec=None,
                issues=(SpecIssue("SPEC-IO-ERROR", "<file>", "HIGH", "Spec path is not a regular file."),),
            )
        if st.st_size > _MAX_SPEC_BYTES:
            return SpecValidationReport(
                valid=False,
                path=p_str,
                spec=None,
                issues=(
                    SpecIssue(
                        "SPEC-TOO-LARGE",
                        "<file>",
                        "HIGH",
                        f"Spec file size ({st.st_size} bytes) exceeds limit ({_MAX_SPEC_BYTES} bytes).",
                    ),
                ),
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_SPEC_BYTES + 1)
    except OSError as exc:
        return SpecValidationReport(
            valid=False,
            path=p_str,
            spec=None,
            issues=(SpecIssue("SPEC-IO-ERROR", "<file>", "CRITICAL", f"Failed reading spec file: {exc}"),),
        )
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    if len(raw) > _MAX_SPEC_BYTES:
        return SpecValidationReport(
            valid=False,
            path=p_str,
            spec=None,
            issues=(SpecIssue("SPEC-TOO-LARGE", "<file>", "HIGH", f"Spec exceeds {_MAX_SPEC_BYTES} bytes."),),
        )

    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError, ValueError) as exc:
        return SpecValidationReport(
            valid=False,
            path=p_str,
            spec=None,
            issues=(SpecIssue("SPEC-PARSE-ERROR", "<file>", "CRITICAL", f"Invalid TOML syntax: {exc}"),),
        )

    return validate_spec_dict(parsed, source_path=p_str)
