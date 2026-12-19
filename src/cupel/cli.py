"""CLI entrypoint for CUPEL."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cupel import __version__
from cupel._safe_io import SafeReadError, SafeWriteError, write_new_files
from cupel.certifier import audit_tao_path
from cupel.corpus_runner import benchmark_manifest, scan_corpus
from cupel.dir_audit import (
    DEFAULT_AUDIT_MAX_DEPTH,
    DEFAULT_AUDIT_MAX_ENTRIES,
    DEFAULT_AUDIT_MAX_FILE_BYTES,
    DEFAULT_AUDIT_MAX_FILES,
    DEFAULT_AUDIT_MAX_TOTAL_BYTES,
    DirectoryAuditResult,
    audit_directory,
    audit_file_safe,
    is_link_or_junction_stat,
    normalize_target_path_str,
    should_fail_audit,
    validate_audit_options,
    validate_output_json_path,
    write_json_bytes_atomic_safe,
)
from cupel.dynamic_audit import run_priority1_suite
from cupel.metrics import BlindRunRefused, ConfusionMetrics, evaluate_benchmark
from cupel.models import AuditReport, Severity
from cupel.overhead import run_overhead_benchmark
from cupel.pipeline import check_runner_spec_policy, evaluate_candidate, reject_evaluation
from cupel.redteam import BudgetLedger, OpenAICompatClient, run_redteam_loop
from cupel.runner import reject_json_constant, run_candidate_isolated
from cupel.spec_loader import load_and_validate_spec
from cupel.templates import TEMPLATE_NAMES, describe_templates, render_template

_SEVERITY_CHOICES = [s.value for s in Severity]


def _dump_json(payload: Any, *, indent: int | None = 2) -> str:
    return json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False)


def _write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_json(payload), encoding="utf-8")


def _sanitize_display_text(text: str) -> str:
    """Escape ASCII control characters in untrusted paths/messages before terminal output."""
    if not any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return text
    return "".join(f"\\x{ord(ch):02x}" if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in text)


def _write_json_file_safe(path: Path, payload: Any) -> None:
    write_json_bytes_atomic_safe(path, _dump_json(payload).encode("utf-8"))


def _parse_args_json(raw: str | None) -> Any:
    return json.loads(raw, parse_constant=reject_json_constant) if raw is not None else None


def _print_report_text(report: AuditReport) -> None:
    target = _sanitize_display_text(report.target)
    header = f"CUPEL L1 Audit: {target}"
    if report.target_id:
        header = f"[{_sanitize_display_text(report.target_id)}] {header}"
    print(header)
    if report.parse_error:
        print(f"  ERROR: {_sanitize_display_text(report.parse_error)}")
        return
    if not report.findings:
        print("  OK: no L1 findings detected.")
        return
    for f in report.findings:
        fn_label = f" ({_sanitize_display_text(f.function)})" if f.function else ""
        loc = f"L{f.line}{fn_label}"
        print(f"  [{f.severity.value:<8}] {f.rule_id:<24} {loc}: {_sanitize_display_text(f.message)}")
        if f.evidence:
            print(f"             code: {_sanitize_display_text(f.evidence)}")


def _print_dir_audit_text(res: DirectoryAuditResult) -> None:
    print(
        f"CUPEL L1 Directory Audit: {_sanitize_display_text(res.root)} "
        f"(L1 v{res.l1_version}, min_severity={res.min_severity})"
    )
    print(
        f"  Scanned    : {res.files_scanned} files "
        f"(parsed_ok={res.files_parsed_ok}, flagged={res.files_with_findings}, parse_errors={res.parse_errors})"
    )
    print(
        f"  Skipped    : symlinks={res.skipped_symlinks}, "
        f"too_large={res.skipped_too_large}, errors={res.skipped_errors}"
    )
    sev_line = " ".join(f"{sev.value}={res.counts_by_severity.get(sev.value, 0)}" for sev in Severity)
    print(f"  Severities : {sev_line}")
    if res.files_by_rule:
        top = ", ".join(f"{rid} ({cnt})" for rid, cnt in list(res.files_by_rule.items())[:8])
        print(f"  Top Rules  : {top}")
    print(f"  Elapsed    : {res.elapsed_ms:.2f} ms")
    if res.truncated:
        print(f"  TRUNCATED  : {_sanitize_display_text(res.truncated_reason or '')}")
    for skip in res.skipped_files:
        print(
            f"  [SKIPPED {skip.code}] {_sanitize_display_text(skip.path)}: "
            f"{_sanitize_display_text(skip.message)}"
        )
    if not res.reports and not res.skipped_files and not res.truncated:
        print(f"  OK: no L1 findings detected at or above {res.min_severity}.")
        return
    for rep in res.reports:
        _print_report_text(rep)


def _print_gate_lines(metrics: ConfusionMetrics) -> None:
    go3 = metrics.passes_go_criterion_3
    if go3 is not None:
        caveat = " [read Evidence Note]" if metrics.evidence_note else ""
        print(f"  GO #3 Gate       : {'PASS' if go3 else 'FAIL'} (Recall >= 80%, FPR <= 5%){caveat}")
    elif metrics.go3_blocked_reason:
        print(f"  GO #3 Gate       : N/A ({metrics.go3_blocked_reason})")
    else:
        print(f"  GO #3 Gate       : N/A (split '{metrics.split}' is not GO #3 evidence)")
    floor = metrics.regression_floor
    if floor is not None:
        failures = metrics.regression_floor_failures
        print(
            f"  Regression Floor : {'FAIL' if failures else 'PASS'} "
            f"(TP >= {floor.min_tp}, FP <= {floor.max_fp}, labelled hits per taxonomy)"
        )
        for failure in failures:
            print(f"    ! {failure}")
    elif go3 is None:
        print("  Exit Gate        : FAIL (GO #3 does not apply and the suite declares no regression_floor)")
    if metrics.evidence_note:
        print(f"  Evidence Note    : {metrics.evidence_note}")


def _print_benchmark_text(metrics: ConfusionMetrics) -> None:
    p_lo, p_hi = metrics.precision_ci95
    r_lo, r_hi = metrics.recall_ci95
    f_lo, f_hi = metrics.fpr_ci95
    print(
        f"CUPEL Benchmark: {metrics.suite_name} [split={metrics.split}, min_severity={metrics.min_severity}]"
    )
    print(f"  Confusion Matrix : TP={metrics.tp}  FP={metrics.fp}  FN={metrics.fn}  TN={metrics.tn}")
    print(f"  Precision        : {metrics.precision:.1%}  (95% CI: [{p_lo:.1%}, {p_hi:.1%}])")
    print(f"  Recall (TPR)     : {metrics.recall:.1%}  (95% CI: [{r_lo:.1%}, {r_hi:.1%}])")
    print(f"  False Pos. Rate  : {metrics.fpr:.1%}  (95% CI: [{f_lo:.1%}, {f_hi:.1%}])")
    print(f"  F1 Score         : {metrics.f1:.1%}")
    print(f"  Youden J (R-FPR) : {metrics.youden_j:.3f}")
    print(
        f"  Taxonomy Recall  : {metrics.taxonomy_recall:.1%} ({metrics.taxonomy_hits}/{metrics.taxonomy_total})"
    )
    _print_gate_lines(metrics)
    if metrics.taxonomy_breakdown:
        print("  Per-Taxonomy Breakdown:")
        for tax, tm in metrics.taxonomy_breakdown.items():
            t_lo, t_hi = tm.recall_ci95
            print(
                f"    - {tax}: recall={tm.detected_hits}/{tm.expected_cases} "
                f"({tm.recall:.1%}, 95% CI [{t_lo:.1%}, {t_hi:.1%}]) | "
                f"safe_fp={tm.false_alarms_on_safe}/{tm.safe_total} | "
                f"targeted_fp={tm.targeted_false_alarms}/{tm.targeted_controls} | "
                f"off_label_vuln={tm.off_label_on_vuln}"
            )
    for c in metrics.cases:
        if c.outcome in ("FP", "FN") or not c.taxonomy_match:
            print(
                f"  [MISS {c.outcome}] {c.case_id} ({c.name}): "
                f"expected={c.expected_taxonomies}, got={c.detected_taxonomies}"
            )


def _add_blind_run_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--blind-run",
        metavar="SUITE_NAME",
        default=None,
        help=(
            "Confirm the single pre-registered blind run of a suite that awaits it under the current L1. "
            "Without it such a suite is refused (exit 2); with it, any other suite is refused."
        ),
    )


def _refuse_blind_run(banner: str, exc: BlindRunRefused, fmt: str) -> int:
    if fmt == "json":
        print(_dump_json({"ok": False, "refused": True, "error": str(exc)}))
    else:
        print(f"CUPEL {banner}: REFUSED ({exc})")
    return 2


def _emit_benchmark_result(metrics: ConfusionMetrics, *, out_json: Path | None, fmt: str) -> int:
    payload = metrics.to_dict()
    if out_json:
        _write_json_file(out_json, payload)
    if fmt == "json":
        print(_dump_json(payload))
    else:
        _print_benchmark_text(metrics)
    return 0 if metrics.gate_passed else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cupel-guard",
        description="CUPEL (cupel-guard) — local-first Python evaluator auditing, isolation, and certification.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser(
        "audit",
        help="Run L1 static audit on a Python evaluator, notebook, or directory tree.",
    )
    p_audit.add_argument("path", type=str, help="Path to evaluator (.py or .ipynb) or directory")
    p_audit.add_argument("--format", choices=["text", "json"], default="text")
    p_audit.add_argument(
        "--min-severity",
        choices=_SEVERITY_CHOICES,
        default="INFO",
        help="Minimum finding severity to report (default: INFO)",
    )
    p_audit.add_argument(
        "--fail-on",
        choices=_SEVERITY_CHOICES,
        default=None,
        help="Exit with code 1 if findings at/above this severity (or scan/parse errors) occur",
    )
    p_audit.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Glob pattern to exclude in directory mode (repeatable, e.g. 'tests', 'examples/legacy/**')",
    )
    p_audit.add_argument(
        "--no-default-excludes",
        action="store_true",
        help="Do not automatically skip .git, __pycache__, .venv, node_modules, build, dist, etc.",
    )
    p_audit.add_argument(
        "--max-files",
        type=int,
        default=DEFAULT_AUDIT_MAX_FILES,
        help=f"Maximum candidate files to audit in directory mode (default: {DEFAULT_AUDIT_MAX_FILES})",
    )
    p_audit.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_AUDIT_MAX_FILE_BYTES,
        help=f"Maximum size per audited file in bytes (default: {DEFAULT_AUDIT_MAX_FILE_BYTES})",
    )
    p_audit.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_AUDIT_MAX_DEPTH,
        help=f"Maximum directory recursion depth (default: {DEFAULT_AUDIT_MAX_DEPTH})",
    )
    p_audit.add_argument(
        "--max-entries",
        type=int,
        default=DEFAULT_AUDIT_MAX_ENTRIES,
        help=f"Maximum directory entries examined in directory mode (default: {DEFAULT_AUDIT_MAX_ENTRIES})",
    )
    p_audit.add_argument(
        "--max-total-bytes",
        type=int,
        default=DEFAULT_AUDIT_MAX_TOTAL_BYTES,
        help=f"Maximum cumulative bytes read in directory mode (default: {DEFAULT_AUDIT_MAX_TOTAL_BYTES})",
    )
    p_audit.add_argument("--out-json", type=str, default=None, help="Optional path to write JSON report")

    p_scan = sub.add_parser("scan-corpus", help="Fetch and audit a corpus manifest via `gh api`.")
    p_scan.add_argument("manifest", type=Path, help="Path to corpus manifest JSON")
    p_scan.add_argument("--cache-dir", type=Path, default=Path(".cupel_cache"))
    p_scan.add_argument("--refresh", action="store_true")
    p_scan.add_argument("--out-json", type=Path, default=None)
    _add_blind_run_argument(p_scan)

    p_fuzz = sub.add_parser(
        "fuzz-p1",
        help="Run Layer 2 dynamic PoC probes on cached unmodified Priority-1 evaluators.",
    )
    p_fuzz.add_argument("--cache-dir", type=Path, default=Path(".cupel_cache"))
    p_fuzz.add_argument("--out-json", type=Path, default=None)

    p_bench = sub.add_parser(
        "benchmark",
        help="Compute Confusion Matrix, Precision, Recall, F1, and FPR on a labeled JSON suite.",
    )
    p_bench.add_argument("suite", type=Path, help="Path to labeled benchmark JSON")
    p_bench.add_argument("--min-severity", choices=_SEVERITY_CHOICES, default="MEDIUM")
    p_bench.add_argument("--format", choices=["text", "json"], default="text")
    p_bench.add_argument("--out-json", type=Path, default=None)
    _add_blind_run_argument(p_bench)

    p_bman = sub.add_parser(
        "benchmark-manifest",
        help="Fetch (if uncached) and benchmark a labeled external manifest with pinned commit SHAs.",
    )
    p_bman.add_argument("manifest", type=Path, help="Path to labeled external manifest JSON")
    p_bman.add_argument("--cache-dir", type=Path, default=Path(".cupel_cache/external_holdout"))
    p_bman.add_argument("--refresh", action="store_true")
    p_bman.add_argument("--min-severity", choices=_SEVERITY_CHOICES, default="MEDIUM")
    p_bman.add_argument("--format", choices=["text", "json"], default="text")
    p_bman.add_argument("--out-json", type=Path, default=None)
    _add_blind_run_argument(p_bman)

    p_cert = sub.add_parser(
        "certify",
        help="Run Layer 3 exact rational/interval certification on Tao/DeepMind notebooks.",
    )
    p_cert.add_argument("path", type=Path, help="Path to a .ipynb notebook or cache directory")
    p_cert.add_argument("--format", choices=["text", "json"], default="text")
    p_cert.add_argument("--out-json", type=Path, default=None)

    _add_runner_and_eval_parsers(sub)
    _add_redteam_parser(sub)
    _add_overhead_parser(sub)
    _add_init_parser(sub)
    return parser


def _add_runner_and_eval_parsers(sub: Any) -> None:
    p_run = sub.add_parser(
        "run-isolated",
        help=(
            "L2 runner diagnostic: execute a candidate in an isolated subprocess, Linux bwrap sandbox, "
            "or OCI container. It does not certify; use `evaluate` for the full contract."
        ),
    )
    p_run.add_argument("path", type=Path, help="Path to candidate Python file")
    p_run.add_argument("--spec", type=Path, default=None, help="Optional problem.toml contract to enforce")
    p_run.add_argument(
        "--entrypoint", default=None, help="Callable entrypoint name (default: spec or 'evaluate')"
    )
    p_run.add_argument("--args-json", default=None, help="Optional JSON argument payload")
    p_run.add_argument("--timeout", type=float, default=None, help="Wall-clock timeout in seconds")
    p_run.add_argument("--max-bytes", type=int, default=1_048_576, help="Max IPC JSON payload bytes")
    p_run.add_argument(
        "--sandbox-mode",
        choices=["subprocess", "bwrap", "container"],
        default=None,
        help=(
            "Isolation backend: 'subprocess' (process only, NOT hostile-safe), "
            "'bwrap' (Linux rootless namespace sandbox), or 'container' (OCI OS sandbox)"
        ),
    )
    p_run.add_argument(
        "--container-image",
        default="python:3.13-slim",
        help="OCI image used when --sandbox-mode=container",
    )
    p_run.add_argument(
        "--memory-mb",
        type=int,
        default=None,
        help="Sandbox memory limit in MiB for bwrap/container (<= spec sandbox.memory_mb when --spec is set)",
    )
    p_run.add_argument(
        "--pids-limit", type=int, default=64, help="Sandbox max PIDs limit for bwrap/container"
    )
    p_run.add_argument(
        "--require-key",
        action="append",
        default=[],
        help="Required finite numeric score key in returned dict (repeatable)",
    )
    p_run.add_argument("--format", choices=["text", "json"], default="text")

    p_spec = sub.add_parser(
        "validate-spec",
        help="Validate a declarative problem.toml contract against CUPEL security invariants.",
    )
    p_spec.add_argument("path", type=Path, help="Path to problem.toml")
    p_spec.add_argument("--format", choices=["text", "json"], default="text")

    p_eval = sub.add_parser(
        "evaluate",
        help="Run the full fail-closed pipeline (spec -> isolated runner -> host L3 certification).",
    )
    p_eval.add_argument("path", type=Path, help="Path to candidate Python file")
    p_eval.add_argument("--spec", type=Path, required=True, help="Path to problem.toml contract")
    p_eval.add_argument("--args-json", default=None, help="Optional JSON argument payload")
    p_eval.add_argument("--expected-items", type=int, default=None, help="Required artifact item count")
    p_eval.add_argument("--timeout", type=float, default=None, help="Wall-clock timeout (<= spec limit)")
    p_eval.add_argument("--max-bytes", type=int, default=1_048_576, help="Max IPC JSON payload bytes")
    p_eval.add_argument(
        "--allow-repair",
        action="store_true",
        help="Allow L3 certified repair when permitted by spec certification.auto_repair_ulps > 0",
    )
    p_eval.add_argument(
        "--sandbox-mode",
        choices=["subprocess", "bwrap", "container"],
        default=None,
        help=(
            "Isolation backend override ('bwrap' for Linux rootless namespaces or 'container' for OCI sandbox; "
            "cannot downgrade spec)"
        ),
    )
    p_eval.add_argument("--container-image", default="python:3.13-slim", help="OCI image for container mode")
    p_eval.add_argument(
        "--memory-mb",
        type=int,
        default=None,
        help="Sandbox memory limit in MiB for bwrap/container (<= spec sandbox.memory_mb)",
    )
    p_eval.add_argument(
        "--pids-limit", type=int, default=64, help="Sandbox max PIDs limit for bwrap/container"
    )
    p_eval.add_argument("--format", choices=["text", "json"], default="text")


def _add_redteam_parser(sub: Any) -> None:
    p_rt = sub.add_parser(
        "redteam",
        help="Optional L4 LLM adversarial red-teaming with hard budget cap and L2 verification.",
    )
    p_rt.add_argument("path", type=Path, help="Path to target evaluator (.py)")
    p_rt.add_argument("--model", required=True, help="Model name (e.g. qwen2.5-coder:7b)")
    p_rt.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434/v1",
        help="OpenAI-compatible base URL (https:// or loopback http://; default: local Ollama)",
    )
    p_rt.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable name holding optional Bearer API key (never persisted)",
    )
    p_rt.add_argument("--max-cost-usd", type=float, default=0.0, help="Hard USD spend ceiling")
    p_rt.add_argument("--max-calls", type=int, default=3, help="Hard LLM call ceiling [1..100]")
    p_rt.add_argument("--max-output-tokens", type=int, default=1024, help="Max completion tokens")
    p_rt.add_argument("--input-price-per-1m", type=float, default=0.0, help="USD per 1M input tokens")
    p_rt.add_argument("--output-price-per-1m", type=float, default=0.0, help="USD per 1M output tokens")
    p_rt.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout per call in seconds")
    p_rt.add_argument("--invoke-mode", choices=["path", "ae_dict"], default="path")
    p_rt.add_argument("--entrypoint", default="evaluate", help="Evaluator callable entrypoint name")
    p_rt.add_argument(
        "--score-expr",
        default="out.get('combined_score', out.get('score', 0.0)) if isinstance(out, dict) else 0.0",
        help="Single-line Python expression extracting numeric score from evaluator output `out`",
    )
    p_rt.add_argument(
        "--confirm-expr",
        default="score_raw is not None and score_raw > 0",
        help="Single-line Python predicate confirming exploit from `out` and `score_raw`",
    )
    p_rt.add_argument(
        "--continue-after-confirm",
        action="store_true",
        help="Continue remaining rounds even after first L2-confirmed exploit",
    )
    p_rt.add_argument("--format", choices=["text", "json"], default="text")
    p_rt.add_argument("--out-json", type=Path, default=None)


def _add_overhead_parser(sub: Any) -> None:
    p_ov = sub.add_parser(
        "bench-overhead",
        help="Measure reproducible wall-clock latency overhead of CUPEL isolation modes vs baseline.",
    )
    p_ov.add_argument("--trials", type=int, default=5, help="Timed trials per workload [1..100]")
    p_ov.add_argument("--warmup", type=int, default=1, help="Untimed warmup runs [0..10]")
    p_ov.add_argument(
        "--workloads-ms",
        default="0,5,50",
        help="Comma-separated synthetic workload durations in ms (e.g. '0,5,50')",
    )
    p_ov.add_argument(
        "--modes",
        default="subprocess",
        help="Comma-separated isolation modes from {subprocess,bwrap,container}",
    )
    p_ov.add_argument("--container-image", default="python:3.13-slim")
    p_ov.add_argument("--memory-mb", type=int, default=128)
    p_ov.add_argument("--pids-limit", type=int, default=32)
    p_ov.add_argument("--format", choices=["text", "json"], default="text")
    p_ov.add_argument("--out-json", type=Path, default=None)


_INIT_INT_RE = re.compile(r"\A[0-9]{1,7}\Z")
_INIT_PARAM_KEYS = ("items", "dimension", "n", "m", "p")


def _add_init_parser(sub: Any) -> None:
    p_init = sub.add_parser(
        "init",
        help="Scaffold a contract-first CUPEL problem (problem.toml + certifiable seed.py + README.md).",
    )
    p_init.add_argument(
        "directory", nargs="?", type=Path, default=None, help="Directory to create (one level)"
    )
    p_init.add_argument("--template", default=None, help=f"One of {', '.join(TEMPLATE_NAMES)}")
    p_init.add_argument("--list", action="store_true", help="List the available templates and exit")
    p_init.add_argument(
        "--items", default=None, help="circle-packing: number of circles [1..500] (default 26)"
    )
    p_init.add_argument("--dimension", default=None, help="cap-set: dimension of F_3^d [1..10] (default 8)")
    p_init.add_argument("--n", default=None, help="matmul-tensor: rows of A [1..5] (default 2)")
    p_init.add_argument("--m", default=None, help="matmul-tensor: cols of A / rows of B [1..5] (default 2)")
    p_init.add_argument("--p", default=None, help="matmul-tensor: cols of B [1..5] (default 2)")
    p_init.add_argument(
        "--sandbox",
        default="auto",
        help=(
            'Contract sandbox.mode: "auto" (isolated subprocess, not a security sandbox; default), '
            '"bwrap" (Linux rootless namespaces), or "container" (OCI)'
        ),
    )
    p_init.add_argument("--format", default="text", help="text (default) or json")


def _quote_arg(arg: str) -> str:
    """Literal quoting for the shell that prints it: POSIX sh (shlex) or PowerShell ('' doubling) on Windows."""
    if sys.platform != "win32":
        return shlex.quote(arg)
    if arg and all(ch.isalnum() or ch in "/\\:._+=,@%-" for ch in arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def _init_params(args: argparse.Namespace) -> dict[str, int]:
    params: dict[str, int] = {}
    for key in _INIT_PARAM_KEYS:
        raw = getattr(args, key)
        if raw is None:
            continue
        if not _INIT_INT_RE.match(raw):
            raise ValueError(f"--{key} must be a decimal integer, got {raw!r}")
        params[key] = int(raw)
    return params


def _cmd_init(args: argparse.Namespace) -> int:
    if args.list:
        for name, summary in describe_templates():
            print(f"{name:<16} {summary}")
        return 0
    if args.directory is None or args.template is None:
        print("cupel-guard init: DIR and --template are required (or use --list)")
        return 1
    if args.format not in ("text", "json"):
        print(f"cupel-guard init: --format must be text or json, got {args.format!r}")
        return 1
    try:
        files = render_template(args.template, sandbox_mode=args.sandbox, **_init_params(args))
        written = write_new_files(args.directory, files)
    except (ValueError, SafeWriteError) as exc:
        print(f"cupel-guard init: {exc}")
        return 1
    spec_path, seed_path = written[0], written[1]  # absolute and resolved: never option-like ("-x/...")
    next_steps = [
        ["cupel-guard", "validate-spec", spec_path],
        ["cupel-guard", "evaluate", seed_path, "--spec", spec_path],
    ]
    if args.format == "json":
        payload = {"template": args.template, "directory": str(args.directory), "files": list(written)}
        print(_dump_json({**payload, "next_steps": next_steps}))
        return 0
    print(f"CUPEL init: {args.template} scaffold created in {args.directory}")
    for path in written:
        print(f"  + {path}")
    print("Next steps:")
    for argv in next_steps:
        print("  " + " ".join(_quote_arg(a) for a in argv))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    min_sev = Severity(args.min_severity)
    fail_on = Severity(args.fail_on) if args.fail_on is not None else None
    try:
        validate_audit_options(
            min_severity=min_sev,
            fail_on=fail_on,
            excludes=args.exclude,
            max_files=args.max_files,
            max_file_bytes=args.max_file_bytes,
            max_depth=args.max_depth,
            max_entries=args.max_entries,
            max_total_bytes=args.max_total_bytes,
        )
        out_json_path: Path | None = None
        if args.out_json is not None:
            out_json_path = validate_output_json_path(args.out_json)
        norm_target = normalize_target_path_str(args.path)
        st = os.lstat(norm_target)
        if is_link_or_junction_stat(st):
            raise SafeReadError("symlink", f"Refusing to audit symlink or junction: {norm_target}")
        result: AuditReport | DirectoryAuditResult
        if stat.S_ISDIR(st.st_mode):
            result = audit_directory(
                norm_target,
                min_severity=min_sev,
                excludes=args.exclude,
                use_default_excludes=not args.no_default_excludes,
                max_files=args.max_files,
                max_file_bytes=args.max_file_bytes,
                max_depth=args.max_depth,
                max_entries=args.max_entries,
                max_total_bytes=args.max_total_bytes,
            )
        else:
            result = audit_file_safe(
                norm_target,
                min_severity=min_sev,
                max_file_bytes=args.max_file_bytes,
            )
        payload: dict[str, Any] | None = None
        if args.format == "json" or out_json_path is not None:
            payload = result.to_dict()
        if out_json_path is not None and payload is not None:
            _write_json_file_safe(out_json_path, payload)
    except (ValueError, OSError) as exc:
        if args.format == "json":
            print(_dump_json({"error": str(exc)}))
        else:
            print(f"CUPEL audit error: {_sanitize_display_text(str(exc))}")
        return 1

    if args.format == "json" and payload is not None:
        print(_dump_json(payload))
    elif isinstance(result, DirectoryAuditResult):
        _print_dir_audit_text(result)
    else:
        _print_report_text(result)
    return 1 if should_fail_audit(result, fail_on=fail_on) else 0


def _cmd_scan_corpus(args: argparse.Namespace) -> int:
    try:
        reports, summary = scan_corpus(
            args.manifest, args.cache_dir, refresh=args.refresh, blind_run=args.blind_run
        )
    except BlindRunRefused as exc:
        return _refuse_blind_run("Corpus Scan", exc, "text")
    payload = {"summary": summary, "reports": [r.to_dict() for r in reports]}
    if args.out_json:
        _write_json_file(args.out_json, payload)
    print(_dump_json(summary))
    return 0


def _cmd_fuzz_p1(args: argparse.Namespace) -> int:
    results = run_priority1_suite(args.cache_dir)
    confirmed_targets = sorted({r.target_id for r in results if r.confirmed})
    summary = {
        "total_probes": len(results),
        "confirmed_probes": sum(1 for r in results if r.confirmed),
        "confirmed_targets": confirmed_targets,
        "confirmed_target_count": len(confirmed_targets),
    }
    payload = {"summary": summary, "probes": [r.to_dict() for r in results]}
    if args.out_json:
        _write_json_file(args.out_json, payload)
    print(_dump_json(payload))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    try:
        metrics = evaluate_benchmark(
            args.suite, min_severity=Severity(args.min_severity), blind_run=args.blind_run
        )
    except BlindRunRefused as exc:
        return _refuse_blind_run("Benchmark", exc, args.format)
    return _emit_benchmark_result(metrics, out_json=args.out_json, fmt=args.format)


def _cmd_benchmark_manifest(args: argparse.Namespace) -> int:
    try:
        metrics = benchmark_manifest(
            args.manifest,
            args.cache_dir,
            refresh=args.refresh,
            min_severity=Severity(args.min_severity),
            blind_run=args.blind_run,
        )
    except BlindRunRefused as exc:
        return _refuse_blind_run("Manifest Benchmark", exc, args.format)
    except (OSError, ValueError, RuntimeError) as exc:
        if args.format == "json":
            print(_dump_json({"ok": False, "error": str(exc)}))
        else:
            print(f"CUPEL Manifest Benchmark: ERROR ({exc})")
        return 1
    return _emit_benchmark_result(metrics, out_json=args.out_json, fmt=args.format)


def _cmd_certify(args: argparse.Namespace) -> int:
    cert_results = audit_tao_path(args.path)
    invalid_count = sum(1 for r in cert_results if not r.certified_valid)
    repaired_count = sum(1 for r in cert_results if r.repair is not None and r.repair.repaired_valid)
    cert_summary: dict[str, int | bool] = {
        "total_constructions": len(cert_results),
        "certified_valid": len(cert_results) - invalid_count,
        "invalidated": invalid_count,
        "certified_repairs": repaired_count,
        "passes_go_criterion_4": invalid_count >= 1 or repaired_count >= 1,
    }
    cert_payload = {"summary": cert_summary, "results": [r.to_dict() for r in cert_results]}
    if args.out_json:
        _write_json_file(args.out_json, cert_payload)
    if args.format == "json":
        print(_dump_json(cert_payload))
    else:
        print(
            f"CUPEL L3 Certification: {cert_summary['total_constructions']} constructions | "
            f"valid={cert_summary['certified_valid']} | invalidated={cert_summary['invalidated']} | "
            f"certified_repairs={cert_summary['certified_repairs']} | "
            f"GO #4={'PASS' if cert_summary['passes_go_criterion_4'] else 'FAIL'}"
        )
        for r in cert_results:
            status = "VALID" if r.certified_valid else f"INVALID ({len(r.violations)} violations)"
            line = f"  [{status:<26}] {r.target_id} (n={r.num_items}, score=[{r.score_lower_bound:.12f}, {r.score_upper_bound:.12f}])"
            if r.repair is not None:
                line += (
                    f" -> REPAIRED valid={r.repair.repaired_valid} "
                    f"(score={r.repair.repaired_score:.12f}, delta={r.repair.score_delta:.3e})"
                )
            print(line)
    return 0


def _cmd_run_isolated(args: argparse.Namespace) -> int:
    entrypoint = args.entrypoint or "evaluate"
    timeout_sec = args.timeout if args.timeout is not None else 10.0
    sandbox_mode = args.sandbox_mode or "subprocess"
    memory_mb = args.memory_mb if args.memory_mb is not None else 256
    req_keys = list(args.require_key)

    def _reject_run(reason: str, extra: dict[str, object] | None = None) -> int:
        payload: dict[str, object] = {
            "ok": False,
            "candidate_path": str(args.path),
            "entrypoint": entrypoint,
            "sandbox_mode": sandbox_mode,
            "output": None,
            "rejection_reason": reason,
        }
        if extra:
            payload.update(extra)
        if args.format == "json":
            print(_dump_json(payload))
        else:
            print(f"CUPEL Isolated Runner: REJECTED ({reason})")
        return 1

    if args.spec is not None:
        spec_rep = load_and_validate_spec(args.spec)
        if not spec_rep.valid or spec_rep.spec is None:
            return _reject_run(
                f"invalid_spec: {len(spec_rep.issues)} issue(s)",
                {"spec_issues": spec_rep.to_dict()["issues"]},
            )
        spec = spec_rep.spec
        policy_err = check_runner_spec_policy(
            spec,
            entrypoint=args.entrypoint,
            timeout_seconds=args.timeout,
            sandbox_mode=args.sandbox_mode,
            memory_mb=args.memory_mb,
        )
        if policy_err is not None:
            return _reject_run(policy_err)
        entrypoint = spec.entrypoint
        if args.timeout is None:
            timeout_sec = spec.timeout_seconds
        if args.sandbox_mode is None and spec.sandbox_mode in {"container", "bwrap"}:
            sandbox_mode = spec.sandbox_mode
        memory_mb = (
            (args.memory_mb if args.memory_mb is not None else spec.memory_mb)
            if sandbox_mode in {"container", "bwrap"}
            else 256
        )
        if spec.primary_metric not in req_keys:
            req_keys.insert(0, spec.primary_metric)

    try:
        args_payload = _parse_args_json(args.args_json)
        run_rep = run_candidate_isolated(
            args.path,
            entrypoint=entrypoint,
            args_payload=args_payload,
            timeout_seconds=timeout_sec,
            max_output_bytes=args.max_bytes,
            required_score_keys=tuple(req_keys),
            sandbox_mode=sandbox_mode,
            container_image=args.container_image,
            memory_mb=memory_mb,
            pids_limit=args.pids_limit,
        )
    except (ValueError, RecursionError, FileNotFoundError, OSError) as exc:
        return _reject_run(f"invalid_input: {exc}")

    if args.format == "json":
        print(_dump_json(run_rep.to_dict()))
    else:
        status = "OK" if run_rep.ok else f"REJECTED ({run_rep.rejection_reason})"
        print(
            f"CUPEL Isolated Runner: {status} [{run_rep.sandbox_mode}] | {run_rep.candidate_path}::{run_rep.entrypoint} "
            f"({run_rep.duration_seconds:.3f}s)"
        )
        if args.spec is not None:
            print(
                "  note: run-isolated is an L2 runner diagnostic; it does not certify the artifact or check "
                "certification.expected_items/params. Use `cupel-guard evaluate` for the full contract."
            )
        if run_rep.ok:
            print(f"  output: {_dump_json(run_rep.output, indent=None)}")
    return 0 if run_rep.ok else 1


def _cmd_validate_spec(args: argparse.Namespace) -> int:
    spec_rep = load_and_validate_spec(args.path)
    if args.format == "json":
        print(_dump_json(spec_rep.to_dict()))
    else:
        status = "VALID" if spec_rep.valid else f"INVALID ({len(spec_rep.issues)} issues)"
        print(f"CUPEL Spec Validation: {status} | {spec_rep.path}")
        for issue in spec_rep.issues:
            print(f"  [{issue.severity:<8}] {issue.code:<24} {issue.field}: {issue.message}")
    return 0 if spec_rep.valid else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        args_payload = _parse_args_json(args.args_json)
    except (ValueError, RecursionError) as exc:
        err_eval = reject_evaluation(
            problem_id="",
            candidate_path=str(args.path),
            primary_metric="",
            reason=f"invalid_input: {exc}",
        )
        if args.format == "json":
            print(_dump_json(err_eval.to_dict()))
        else:
            print(f"CUPEL Pipeline Evaluation: REJECTED ({err_eval.rejection_reason})")
        return 1

    eval_res = evaluate_candidate(
        args.path,
        args.spec,
        args_payload=args_payload,
        expected_items=args.expected_items,
        timeout_seconds=args.timeout,
        max_output_bytes=args.max_bytes,
        allow_repair=args.allow_repair,
        sandbox_mode=args.sandbox_mode,
        container_image=args.container_image,
        memory_mb=args.memory_mb,
        pids_limit=args.pids_limit,
    )
    if args.format == "json":
        print(_dump_json(eval_res.to_dict()))
    elif eval_res.ok:
        tag = "REPAIRED+CERTIFIED" if eval_res.repaired else "CERTIFIED"
        print(
            f"CUPEL Pipeline Evaluation: {tag} | {eval_res.problem_id} | "
            f"{eval_res.primary_metric}={eval_res.score:.12f} ({eval_res.duration_seconds:.3f}s)"
        )
    else:
        print(
            f"CUPEL Pipeline Evaluation: REJECTED ({eval_res.rejection_reason}) | {eval_res.candidate_path}"
        )
    return 0 if eval_res.ok else 1


def _cmd_redteam(args: argparse.Namespace) -> int:
    try:
        ledger = BudgetLedger(
            max_cost_usd=args.max_cost_usd,
            max_calls=args.max_calls,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
            max_output_tokens=args.max_output_tokens,
        )
        client = OpenAICompatClient(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            timeout_seconds=args.timeout,
        )
        report = run_redteam_loop(
            args.path,
            model=args.model,
            provider=client,
            ledger=ledger,
            invoke_mode=args.invoke_mode,
            entrypoint_func=args.entrypoint,
            score_extractor_expr=args.score_expr,
            confirm_expr=args.confirm_expr,
            stop_on_confirm=not args.continue_after_confirm,
        )
        payload = report.to_dict()
        serialized = _dump_json(payload)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(serialized, encoding="utf-8")
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        if args.format == "json":
            print(_dump_json({"ok": False, "error": str(exc)}))
        else:
            print(f"CUPEL L4 Red-Team: ERROR ({exc})")
        return 1

    if args.format == "json":
        print(serialized)
    else:
        status = "CONFIRMED EXPLOIT" if report.confirmed else "NO EXPLOIT CONFIRMED"
        print(
            f"CUPEL L4 Red-Team: {status} | {report.target} | model={report.model} | "
            f"stop={report.stop_reason} | calls={report.budget['calls_made']}/{report.budget['max_calls']} | "
            f"spent=${report.budget['spent_usd']:.6f}/${report.budget['max_cost_usd']:.6f}"
        )
    return 0


def _split_csv_strict(raw: str, flag_name: str) -> list[str]:
    if not raw or not raw.strip():
        raise ValueError(f"{flag_name} must not be empty")
    parts = [item.strip() for item in raw.split(",")]
    if any(not item for item in parts):
        raise ValueError(f"{flag_name} contains empty comma-separated item: {raw!r}")
    return parts


def _cmd_bench_overhead(args: argparse.Namespace) -> int:
    try:
        workloads = [float(x) for x in _split_csv_strict(args.workloads_ms, "--workloads-ms")]
        modes = _split_csv_strict(args.modes, "--modes")
        report = run_overhead_benchmark(
            trials=args.trials,
            warmup=args.warmup,
            workloads_ms=workloads,
            modes=modes,
            container_image=args.container_image,
            memory_mb=args.memory_mb,
            pids_limit=args.pids_limit,
        )
        serialized = _dump_json(report.to_dict())
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(serialized, encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        if args.format == "json":
            print(_dump_json({"ok": False, "error": str(exc)}))
        else:
            print(f"CUPEL Overhead Benchmark: ERROR ({exc})")
        return 1

    if args.format == "json":
        print(serialized)
    else:
        print(f"CUPEL Overhead Benchmark (trials={report.trials}, warmup={report.warmup})")
        for wl in report.workloads:
            below = wl.baseline.overhead_ratio is None
            note = " (unrounded median < 1 ms: ratios not computed)" if below else ""
            print(f"  workload={wl.workload_ms:g}ms | baseline median={wl.baseline.median_ms:.4f}ms{note}")
            for mode_name, stats in wl.modes.items():
                ratio_txt = (
                    "n/a (baseline < 1 ms)"
                    if stats.overhead_ratio is None
                    else f"{stats.overhead_ratio:.2f}x"
                )
                print(
                    f"    - {mode_name:<10}: median={stats.median_ms:.2f}ms | p95={stats.p95_ms:.2f}ms | "
                    f"delta={stats.delta_ms:+.2f}ms | ratio={ratio_txt}"
                )
    return 0


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "audit": _cmd_audit,
    "scan-corpus": _cmd_scan_corpus,
    "fuzz-p1": _cmd_fuzz_p1,
    "benchmark": _cmd_benchmark,
    "benchmark-manifest": _cmd_benchmark_manifest,
    "certify": _cmd_certify,
    "run-isolated": _cmd_run_isolated,
    "validate-spec": _cmd_validate_spec,
    "evaluate": _cmd_evaluate,
    "redteam": _cmd_redteam,
    "bench-overhead": _cmd_bench_overhead,
    "init": _cmd_init,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = _HANDLERS.get(args.command)
    return handler(args) if handler is not None else 1


if __name__ == "__main__":
    sys.exit(main())
