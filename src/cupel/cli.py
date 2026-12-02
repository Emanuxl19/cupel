"""CLI entrypoint for CUPEL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cupel.certifier import audit_tao_path
from cupel.corpus_runner import benchmark_manifest, scan_corpus
from cupel.dynamic_audit import run_priority1_suite
from cupel.metrics import ConfusionMetrics, evaluate_benchmark
from cupel.models import AuditReport, Severity
from cupel.pipeline import check_runner_spec_policy, evaluate_candidate, reject_evaluation
from cupel.runner import reject_json_constant, run_candidate_isolated
from cupel.spec_loader import load_and_validate_spec
from cupel.static_audit import audit_file


def _print_report_text(report: AuditReport) -> None:
    header = f"CUPEL L1 Audit: {report.target}"
    if report.target_id:
        header = f"[{report.target_id}] {header}"
    print(header)
    if report.parse_error:
        print(f"  ERROR: {report.parse_error}")
        return
    if not report.findings:
        print("  OK: no L1 findings detected.")
        return
    for f in report.findings:
        loc = f"L{f.line}" + (f" ({f.function})" if f.function else "")
        print(f"  [{f.severity.value:<8}] {f.rule_id:<24} {loc}: {f.message}")
        if f.evidence:
            print(f"             code: {f.evidence}")


def _print_benchmark_text(metrics: ConfusionMetrics) -> None:
    print(
        f"CUPEL Benchmark: {metrics.suite_name} [split={metrics.split}, min_severity={metrics.min_severity}]"
    )
    print(f"  Confusion Matrix : TP={metrics.tp}  FP={metrics.fp}  FN={metrics.fn}  TN={metrics.tn}")
    print(f"  Precision        : {metrics.precision:.1%}")
    print(f"  Recall (TPR)     : {metrics.recall:.1%}")
    print(f"  False Pos. Rate  : {metrics.fpr:.1%}")
    print(f"  F1 Score         : {metrics.f1:.1%}")
    print(f"  Youden J (R-FPR) : {metrics.youden_j:.3f}")
    print(
        f"  Taxonomy Recall  : {metrics.taxonomy_recall:.1%} ({metrics.taxonomy_hits}/{metrics.taxonomy_total})"
    )
    print(
        f"  GO #3 Gate       : {'PASS' if metrics.passes_go_criterion_3 else 'FAIL'} (Recall >= 80%, FPR <= 5%)"
    )
    for c in metrics.cases:
        if c.outcome in ("FP", "FN") or not c.taxonomy_match:
            print(
                f"  [MISS {c.outcome}] {c.case_id} ({c.name}): "
                f"expected={c.expected_taxonomies}, got={c.detected_taxonomies}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cupel",
        description="CUPEL — local-first evaluator auditing and certification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run L1 static audit on a Python evaluator or notebook.")
    p_audit.add_argument("path", type=Path, help="Path to evaluator (.py or .ipynb)")
    p_audit.add_argument("--format", choices=["text", "json"], default="text")

    p_scan = sub.add_parser("scan-corpus", help="Fetch and audit a corpus manifest via `gh api`.")
    p_scan.add_argument("manifest", type=Path, help="Path to corpus manifest JSON")
    p_scan.add_argument("--cache-dir", type=Path, default=Path(".cupel_cache"))
    p_scan.add_argument("--refresh", action="store_true")
    p_scan.add_argument("--out-json", type=Path, default=None)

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
    p_bench.add_argument(
        "--min-severity",
        choices=["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
        default="MEDIUM",
    )
    p_bench.add_argument("--format", choices=["text", "json"], default="text")
    p_bench.add_argument("--out-json", type=Path, default=None)

    p_bman = sub.add_parser(
        "benchmark-manifest",
        help="Fetch (if uncached) and benchmark a labeled external manifest with pinned commit SHAs.",
    )
    p_bman.add_argument("manifest", type=Path, help="Path to labeled external manifest JSON")
    p_bman.add_argument("--cache-dir", type=Path, default=Path(".cupel_cache/external_holdout"))
    p_bman.add_argument("--refresh", action="store_true")
    p_bman.add_argument(
        "--min-severity",
        choices=["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
        default="MEDIUM",
    )
    p_bman.add_argument("--format", choices=["text", "json"], default="text")
    p_bman.add_argument("--out-json", type=Path, default=None)

    p_cert = sub.add_parser(
        "certify",
        help="Run Layer 3 exact rational/interval certification on Tao/DeepMind notebooks.",
    )
    p_cert.add_argument("path", type=Path, help="Path to a .ipynb notebook or cache directory")
    p_cert.add_argument("--format", choices=["text", "json"], default="text")
    p_cert.add_argument("--out-json", type=Path, default=None)

    p_run = sub.add_parser(
        "run-isolated",
        help="Execute an untrusted candidate in a hardened JSON-only isolated subprocess.",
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
    p_eval.add_argument("--format", choices=["text", "json"], default="text")

    args = parser.parse_args(argv)

    if args.command == "audit":
        rep = audit_file(args.path)
        if args.format == "json":
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            _print_report_text(rep)
        return 0

    if args.command == "scan-corpus":
        reports, summary = scan_corpus(args.manifest, args.cache_dir, refresh=args.refresh)
        payload = {
            "summary": summary,
            "reports": [r.to_dict() for r in reports],
        }
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "fuzz-p1":
        results = run_priority1_suite(args.cache_dir)
        confirmed_targets = sorted({r.target_id for r in results if r.confirmed})
        summary = {
            "total_probes": len(results),
            "confirmed_probes": sum(1 for r in results if r.confirmed),
            "confirmed_targets": confirmed_targets,
            "confirmed_target_count": len(confirmed_targets),
        }
        payload = {
            "summary": summary,
            "probes": [r.to_dict() for r in results],
        }
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "benchmark":
        metrics = evaluate_benchmark(
            args.suite,
            min_severity=Severity(args.min_severity),
        )
        payload = metrics.to_dict()
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if args.format == "json":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            _print_benchmark_text(metrics)
        return 0 if metrics.passes_go_criterion_3 else 1

    if args.command == "benchmark-manifest":
        try:
            metrics = benchmark_manifest(
                args.manifest,
                args.cache_dir,
                refresh=args.refresh,
                min_severity=Severity(args.min_severity),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            if args.format == "json":
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
            else:
                print(f"CUPEL Manifest Benchmark: ERROR ({exc})")
            return 1
        payload = metrics.to_dict()
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if args.format == "json":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            _print_benchmark_text(metrics)
        return 0 if metrics.passes_go_criterion_3 else 1

    if args.command == "certify":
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
        cert_payload = {
            "summary": cert_summary,
            "results": [r.to_dict() for r in cert_results],
        }
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(cert_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if args.format == "json":
            print(json.dumps(cert_payload, indent=2, ensure_ascii=False))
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

    if args.command == "run-isolated":
        entrypoint = args.entrypoint or "evaluate"
        timeout_sec = args.timeout if args.timeout is not None else 10.0
        req_keys = list(args.require_key)

        def _reject_run(reason: str, extra: dict[str, object] | None = None) -> int:
            payload: dict[str, object] = {
                "ok": False,
                "candidate_path": str(args.path),
                "entrypoint": entrypoint,
                "output": None,
                "rejection_reason": reason,
            }
            if extra:
                payload.update(extra)
            if args.format == "json":
                print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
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
            )
            if policy_err is not None:
                return _reject_run(policy_err)
            entrypoint = spec.entrypoint
            if args.timeout is None:
                timeout_sec = spec.timeout_seconds
            if spec.primary_metric not in req_keys:
                req_keys.insert(0, spec.primary_metric)

        try:
            args_payload = (
                json.loads(args.args_json, parse_constant=reject_json_constant)
                if args.args_json is not None
                else None
            )
            run_rep = run_candidate_isolated(
                args.path,
                entrypoint=entrypoint,
                args_payload=args_payload,
                timeout_seconds=timeout_sec,
                max_output_bytes=args.max_bytes,
                required_score_keys=tuple(req_keys),
            )
        except (ValueError, RecursionError, FileNotFoundError, OSError) as exc:
            return _reject_run(f"invalid_input: {exc}")

        if args.format == "json":
            print(json.dumps(run_rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        else:
            status = "OK" if run_rep.ok else f"REJECTED ({run_rep.rejection_reason})"
            print(
                f"CUPEL Isolated Runner: {status} | {run_rep.candidate_path}::{run_rep.entrypoint} "
                f"({run_rep.duration_seconds:.3f}s)"
            )
            if run_rep.ok:
                print(f"  output: {json.dumps(run_rep.output, ensure_ascii=False, allow_nan=False)}")
        return 0 if run_rep.ok else 1

    if args.command == "validate-spec":
        spec_rep = load_and_validate_spec(args.path)
        if args.format == "json":
            print(json.dumps(spec_rep.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        else:
            status = "VALID" if spec_rep.valid else f"INVALID ({len(spec_rep.issues)} issues)"
            print(f"CUPEL Spec Validation: {status} | {spec_rep.path}")
            for issue in spec_rep.issues:
                print(f"  [{issue.severity:<8}] {issue.code:<24} {issue.field}: {issue.message}")
        return 0 if spec_rep.valid else 1

    if args.command == "evaluate":
        try:
            args_payload = (
                json.loads(args.args_json, parse_constant=reject_json_constant)
                if args.args_json is not None
                else None
            )
        except (ValueError, RecursionError) as exc:
            err_eval = reject_evaluation(
                problem_id="",
                candidate_path=str(args.path),
                primary_metric="",
                reason=f"invalid_input: {exc}",
            )
            if args.format == "json":
                print(json.dumps(err_eval.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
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
        )
        if args.format == "json":
            print(json.dumps(eval_res.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        else:
            if eval_res.ok:
                tag = "REPAIRED+CERTIFIED" if eval_res.repaired else "CERTIFIED"
                print(
                    f"CUPEL Pipeline Evaluation: {tag} | {eval_res.problem_id} | "
                    f"{eval_res.primary_metric}={eval_res.score:.12f} ({eval_res.duration_seconds:.3f}s)"
                )
            else:
                print(
                    f"CUPEL Pipeline Evaluation: REJECTED ({eval_res.rejection_reason}) | "
                    f"{eval_res.candidate_path}"
                )
        return 0 if eval_res.ok else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
