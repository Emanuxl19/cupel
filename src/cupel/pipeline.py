"""End-to-end hardened evaluation pipeline and engine adapter for CUPEL.

Composes:
1. Declarative contract validation (``cupel.spec_loader``)
2. Hardened JSON-only isolated execution (``cupel.runner``)
3. Strict artifact validation & host-side score recomputation (C06/C07)
4. Exact rational / interval-arithmetic certification & ULP-bounded repair (L3/C08)

Pure Python 3.11+ stdlib + CUPEL internal modules only. Zero ``exec``/``eval``,
zero ``pickle``, zero trust in candidate self-reported scores.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cupel._primitives import is_strict_finite_number, is_strict_int
from cupel.certifier import (
    BUILTIN_CERTIFICATE_BACKENDS,
    CertificationResult,
    certify_circle_packing,
    certify_squares_in_square,
    certify_tammes_sphere,
    get_certificate_backend,
)
from cupel.runner import run_candidate_isolated, validate_container_options
from cupel.spec_loader import ProblemSpec, load_and_validate_spec

SUPPORTED_CERTIFIERS = frozenset(BUILTIN_CERTIFICATE_BACKENDS)
_MAX_CERT_ITEMS = 500
_MIN_OUTPUT_BYTES = 16
_MAX_OUTPUT_BYTES_CAP = 16 * 1024 * 1024
_MAX_REPORTED_VIOLATIONS = 256
_MAX_DIM_BITS = 1024


@dataclass(frozen=True)
class EvaluationResult:
    """Immutable, JSON-safe outcome of an end-to-end hardened candidate evaluation."""

    ok: bool
    problem_id: str
    candidate_path: str
    primary_metric: str
    score: float
    score_lower_bound: float
    score_upper_bound: float
    certified_valid: bool
    repaired: bool
    rejection_reason: str | None
    duration_seconds: float
    spec_issues: tuple[dict[str, Any], ...] = ()
    violations: tuple[dict[str, Any], ...] = ()

    def to_openevolve_metrics(self) -> dict[str, float]:
        """Return OpenEvolve / ShinkaEvolve-compatible finite float metrics."""
        safe_score = self.score if (self.ok and math.isfinite(self.score)) else 0.0
        metric_name = self.primary_metric or "primary_metric"
        out: dict[str, float] = {
            "combined_score": safe_score,
            "certified": 1.0 if (self.ok and self.certified_valid) else 0.0,
        }
        if metric_name not in out:
            out[metric_name] = safe_score
        return out

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["spec_issues"] = list(payload["spec_issues"])
        payload["violations"] = list(payload["violations"])
        payload["openevolve_metrics"] = self.to_openevolve_metrics()
        return payload


@dataclass(frozen=True, slots=True)
class _ValidatedPipelineConfig:
    spec: ProblemSpec
    certifier_name: str | None
    effective_timeout: float
    effective_sandbox_mode: str
    effective_memory_mb: int
    container_image: str
    pids_limit: int
    expected_items: int | None
    max_output_bytes: int
    allow_repair: bool
    host_scorer: Callable[[Any], float] | None
    cw: Fraction
    ch: Fraction
    cs: Fraction


def reject_evaluation(
    *,
    problem_id: str,
    candidate_path: str,
    primary_metric: str,
    reason: str,
    duration_seconds: float = 0.0,
    spec_issues: tuple[dict[str, Any], ...] = (),
    violations: tuple[dict[str, Any], ...] = (),
) -> EvaluationResult:
    """Construct a uniform fail-closed ``EvaluationResult``."""
    return EvaluationResult(
        ok=False,
        problem_id=problem_id,
        candidate_path=candidate_path,
        primary_metric=primary_metric,
        score=0.0,
        score_lower_bound=0.0,
        score_upper_bound=0.0,
        certified_valid=False,
        repaired=False,
        rejection_reason=reason,
        duration_seconds=duration_seconds,
        spec_issues=spec_issues,
        violations=violations,
    )


def _validate_positive_dim(val: Any, name: str) -> tuple[Fraction | None, str | None]:
    if isinstance(val, bool) or not isinstance(val, (Fraction, int, float)):
        return None, f"invalid_input: {name} must be a finite positive Fraction/int/float"
    if isinstance(val, Fraction):
        frac = val
    else:
        if not is_strict_finite_number(val) or float(val) <= 0.0:
            return None, f"invalid_input: {name} must be a finite positive number"
        frac = Fraction(str(val)) if isinstance(val, float) else Fraction(val)
    if (
        frac <= 0
        or frac.numerator.bit_length() > _MAX_DIM_BITS
        or frac.denominator.bit_length() > _MAX_DIM_BITS
    ):
        return None, f"invalid_input: {name} must be positive and within rational bit limits"
    try:
        float(frac)
    except OverflowError:
        return None, f"invalid_input: {name} overflows float64 bounds"
    return frac, None


def _check_spec_memory_policy(
    spec: ProblemSpec,
    effective_mode: str,
    memory_mb: int | None,
) -> str | None:
    if memory_mb is not None:
        if not is_strict_int(memory_mb) or memory_mb <= 0:
            return f"spec_policy_violation: --memory-mb must be a positive int, got {memory_mb!r}"
        if memory_mb > spec.memory_mb:
            return (
                f"spec_policy_violation: --memory-mb ({memory_mb}) exceeds "
                f"spec sandbox.memory_mb ({spec.memory_mb})"
            )
    if effective_mode == "container":
        eff_mem = memory_mb if memory_mb is not None else spec.memory_mb
        if not (32 <= eff_mem <= 65_536):
            kind = "unsupported_spec_policy" if memory_mb is None else "spec_policy_violation"
            return (
                f"{kind}: container backend requires memory_mb in [32, 65536] "
                f"without silent clamping, got {eff_mem}"
            )
    return None


def check_runner_spec_policy(
    spec: ProblemSpec,
    *,
    entrypoint: str | None = None,
    timeout_seconds: float | None = None,
    sandbox_mode: str | None = None,
    memory_mb: int | None = None,
) -> str | None:
    """Verify that the CUPEL runner can strictly honor ``spec`` without silent downgrade."""
    if spec.language.lower() != "python":
        return (
            f"unsupported_spec_policy: isolated runner only supports python candidates, got {spec.language!r}"
        )
    if spec.ipc not in {"json", "json_or_npz_no_pickle"}:
        return f"unsupported_spec_policy: isolated runner requires JSON-compatible IPC, got {spec.ipc!r}"
    if spec.sandbox_mode not in {"auto", "subprocess", "container"}:
        return (
            f"unsupported_spec_policy: isolated runner cannot satisfy "
            f"sandbox.mode={spec.sandbox_mode!r} without silent downgrade"
        )
    if sandbox_mode is not None:
        if sandbox_mode not in {"subprocess", "container"}:
            return f"spec_policy_violation: unsupported sandbox_mode override {sandbox_mode!r}"
        if spec.sandbox_mode == "container" and sandbox_mode == "subprocess":
            return "spec_policy_violation: cannot downgrade spec sandbox.mode='container' to 'subprocess'"
    if spec.env_allowlist:
        return (
            "unsupported_spec_policy: isolated runner strips environment unconditionally "
            "and cannot honor non-empty sandbox.env_allowlist"
        )
    if spec.primary_metric in {"certified", "repaired"}:
        return f"unsupported_spec_policy: evaluator.primary_metric cannot use reserved name {spec.primary_metric!r}"
    if entrypoint is not None and entrypoint != spec.entrypoint:
        return (
            f"spec_policy_violation: --entrypoint {entrypoint!r} conflicts with "
            f"spec candidate.entrypoint {spec.entrypoint!r}"
        )
    if timeout_seconds is not None:
        if not is_strict_finite_number(timeout_seconds) or float(timeout_seconds) <= 0.0:
            return f"spec_policy_violation: timeout must be finite > 0, got {timeout_seconds!r}"
        if float(timeout_seconds) > spec.timeout_seconds:
            return (
                f"spec_policy_violation: --timeout ({float(timeout_seconds)}s) exceeds "
                f"spec sandbox.timeout_seconds ({spec.timeout_seconds}s)"
            )
    effective_mode = sandbox_mode or ("container" if spec.sandbox_mode == "container" else "subprocess")
    return _check_spec_memory_policy(spec, effective_mode, memory_mb)


def _validate_certifiers_policy(spec: ProblemSpec) -> tuple[str | None, str | None]:
    if not spec.certification_required:
        return None, None
    if not spec.certifiers:
        return None, "unsupported_certifier: certification is required but certifiers list is empty"
    for name in spec.certifiers:
        if name not in SUPPORTED_CERTIFIERS:
            return None, f"unsupported_certifier: {name!r} is not registered in CUPEL pipeline"
    if len(set(spec.certifiers)) > 1:
        return (
            None,
            f"unsupported_certifier: multiple distinct certifiers {list(spec.certifiers)!r} are not supported in one pass",
        )
    chosen = spec.certifiers[0]
    backend = get_certificate_backend(chosen)
    if backend is not None and backend.requires_zero_tolerance and spec.exact_tolerance > 0.0:
        return (
            None,
            f"unsupported_spec_policy: exact certifier {chosen!r} requires certification.exact_tolerance == 0.0, got {spec.exact_tolerance:g}",
        )
    return chosen, None


def _validate_common_options(
    *,
    expected_items: int | None,
    max_output_bytes: int,
    allow_repair: bool,
    host_scorer: Any,
    container_width: Any,
    container_height: Any,
    container_side: Any,
    certifier_name: str | None = None,
) -> tuple[tuple[Fraction, Fraction, Fraction] | None, str | None]:
    if not isinstance(allow_repair, bool):
        return None, "invalid_input: allow_repair must be boolean"
    if not is_strict_int(max_output_bytes) or not (
        _MIN_OUTPUT_BYTES <= max_output_bytes <= _MAX_OUTPUT_BYTES_CAP
    ):
        return (
            None,
            f"invalid_input: max_output_bytes must be an int in [{_MIN_OUTPUT_BYTES}, {_MAX_OUTPUT_BYTES_CAP}]",
        )
    backend = get_certificate_backend(certifier_name) if certifier_name is not None else None
    min_items = backend.min_items if backend is not None else 1
    if expected_items is not None and (
        not is_strict_int(expected_items) or not (min_items <= expected_items <= _MAX_CERT_ITEMS)
    ):
        return (
            None,
            f"invalid_input: expected_items must be an int in [{min_items}, {_MAX_CERT_ITEMS}]",
        )
    if host_scorer is not None and not callable(host_scorer):
        return None, "invalid_input: host_scorer must be callable when provided"

    cw, err_w = _validate_positive_dim(container_width, "container_width")
    if err_w is not None or cw is None:
        return None, err_w or "invalid_input: invalid container_width"
    ch, err_h = _validate_positive_dim(container_height, "container_height")
    if err_h is not None or ch is None:
        return None, err_h or "invalid_input: invalid container_height"
    cs, err_s = _validate_positive_dim(container_side, "container_side")
    if err_s is not None or cs is None:
        return None, err_s or "invalid_input: invalid container_side"
    return (cw, ch, cs), None


def _validate_pipeline_config(
    spec: ProblemSpec,
    *,
    expected_items: int | None,
    timeout_seconds: float | None,
    max_output_bytes: int,
    allow_repair: bool,
    host_scorer: Callable[[Any], float] | None,
    container_width: Any,
    container_height: Any,
    container_side: Any,
    sandbox_mode: str | None = None,
    container_image: str = "python:3.13-slim",
    memory_mb: int | None = None,
    pids_limit: int = 64,
) -> tuple[_ValidatedPipelineConfig | None, str | None]:
    policy_err = check_runner_spec_policy(
        spec, timeout_seconds=timeout_seconds, sandbox_mode=sandbox_mode, memory_mb=memory_mb
    )
    if policy_err is not None:
        return None, policy_err
    certifier_name, cert_err = _validate_certifiers_policy(spec)
    if cert_err is not None:
        return None, cert_err
    dims, opt_err = _validate_common_options(
        expected_items=expected_items,
        max_output_bytes=max_output_bytes,
        allow_repair=allow_repair,
        host_scorer=host_scorer,
        container_width=container_width,
        container_height=container_height,
        container_side=container_side,
        certifier_name=certifier_name,
    )
    if opt_err is not None or dims is None:
        return None, opt_err or "invalid_input: invalid evaluation options"
    if not spec.certification_required and host_scorer is None:
        return (
            None,
            "missing_host_scorer: spec requires host score recomputation (C06) without an L3 certifier",
        )
    effective_mode = sandbox_mode or ("container" if spec.sandbox_mode == "container" else "subprocess")
    effective_mem = (
        (memory_mb if memory_mb is not None else spec.memory_mb) if effective_mode == "container" else 256
    )
    try:
        validate_container_options(
            image=container_image,
            memory_mb=effective_mem,
            pids_limit=pids_limit,
        )
    except ValueError as exc:
        return None, f"invalid_input: {exc}"
    cw, ch, cs = dims
    effective_timeout = float(timeout_seconds) if timeout_seconds is not None else spec.timeout_seconds
    return (
        _ValidatedPipelineConfig(
            spec=spec,
            certifier_name=certifier_name,
            effective_timeout=effective_timeout,
            effective_sandbox_mode=effective_mode,
            effective_memory_mb=effective_mem,
            container_image=container_image,
            pids_limit=pids_limit,
            expected_items=expected_items,
            max_output_bytes=max_output_bytes,
            allow_repair=allow_repair,
            host_scorer=host_scorer,
            cw=cw,
            ch=ch,
            cs=cs,
        ),
        None,
    )


def _cap_violations(cert_res: CertificationResult) -> tuple[dict[str, Any], ...]:
    total = len(cert_res.violations)
    if total <= _MAX_REPORTED_VIOLATIONS:
        return tuple(asdict(v) for v in cert_res.violations)
    kept = [asdict(v) for v in cert_res.violations[:_MAX_REPORTED_VIOLATIONS]]
    kept.append(
        {
            "kind": "violations_truncated",
            "indices": (),
            "magnitude_approx": 0.0,
            "exact_excess": str(total - _MAX_REPORTED_VIOLATIONS),
            "detail": f"Truncated {total - _MAX_REPORTED_VIOLATIONS} additional violations (total={total}).",
        }
    )
    return tuple(kept)


def _extract_2d_and_scalar(
    output: Any,
    scalar_key: str,
    *,
    expected_items: int | None,
) -> tuple[list[list[int | float]], list[int | float], str | None]:
    if not isinstance(output, dict):
        return [], [], "invalid_candidate_artifact: candidate output must be a JSON object"
    centers_raw = output.get("centers")
    scalars_raw = output.get(scalar_key)
    if not isinstance(centers_raw, list) or not isinstance(scalars_raw, list):
        return (
            [],
            [],
            f"invalid_candidate_artifact: 'centers' and {scalar_key!r} must be JSON arrays",
        )
    if len(centers_raw) != len(scalars_raw):
        return (
            [],
            [],
            f"invalid_candidate_artifact: mismatched lengths ({len(centers_raw)} centers vs {len(scalars_raw)} {scalar_key})",
        )
    n = len(centers_raw)
    if n < 1:
        return [], [], "invalid_candidate_artifact: artifact must contain at least 1 item"
    if n > _MAX_CERT_ITEMS:
        return [], [], f"artifact_too_large: item count {n} exceeds safety cap {_MAX_CERT_ITEMS}"
    if expected_items is not None and n != expected_items:
        return [], [], f"cardinality_mismatch: expected {expected_items} items, got {n}"

    clean_centers: list[list[int | float]] = []
    clean_scalars: list[int | float] = []
    for i, (pt, sc) in enumerate(zip(centers_raw, scalars_raw, strict=True)):
        if not isinstance(pt, list) or len(pt) != 2:
            return [], [], f"invalid_candidate_artifact: centers[{i}] must be a 2-element list"
        if not (is_strict_finite_number(pt[0]) and is_strict_finite_number(pt[1])):
            return (
                [],
                [],
                f"invalid_candidate_artifact: centers[{i}] contains non-finite or non-numeric coordinate",
            )
        if not is_strict_finite_number(sc):
            return [], [], f"invalid_candidate_artifact: {scalar_key}[{i}] must be a finite number"
        clean_centers.append([pt[0], pt[1]])
        clean_scalars.append(sc)
    return clean_centers, clean_scalars, None


def _extract_3d_points(
    output: Any,
    *,
    expected_items: int | None,
) -> tuple[list[list[int | float]], str | None]:
    if not isinstance(output, dict):
        return [], "invalid_candidate_artifact: candidate output must be a JSON object"
    points_raw = output.get("points")
    if not isinstance(points_raw, list):
        return [], "invalid_candidate_artifact: 'points' must be a JSON array"
    n = len(points_raw)
    if n < 2:
        return [], "invalid_candidate_artifact: Tammes certification requires at least 2 points"
    if n > _MAX_CERT_ITEMS:
        return [], f"artifact_too_large: point count {n} exceeds safety cap {_MAX_CERT_ITEMS}"
    if expected_items is not None and n != expected_items:
        return [], f"cardinality_mismatch: expected {expected_items} points, got {n}"

    clean_pts: list[list[int | float]] = []
    for i, pt in enumerate(points_raw):
        if not isinstance(pt, list) or len(pt) != 3:
            return [], f"invalid_candidate_artifact: points[{i}] must be a 3-element list"
        if not all(is_strict_finite_number(coord) for coord in pt):
            return (
                [],
                f"invalid_candidate_artifact: points[{i}] contains non-finite or non-numeric coordinate",
            )
        clean_pts.append([pt[0], pt[1], pt[2]])
    return clean_pts, None


def _run_host_scorer(
    spec: ProblemSpec,
    cand_str: str,
    host_scorer: Callable[[Any], float],
    output: Any,
    *,
    duration_seconds: float,
) -> EvaluationResult:
    try:
        raw_score = host_scorer(output)
    except Exception as exc:  # noqa: BLE001 — isolate arbitrary user-supplied host_scorer callback
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=f"host_scorer_error: {exc}",
            duration_seconds=duration_seconds,
        )
    if not is_strict_finite_number(raw_score):
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=f"invalid_host_score: host_scorer returned non-finite or non-numeric value {raw_score!r}",
            duration_seconds=duration_seconds,
        )
    val = float(raw_score)
    return EvaluationResult(
        ok=True,
        problem_id=spec.problem_id,
        candidate_path=cand_str,
        primary_metric=spec.primary_metric,
        score=val,
        score_lower_bound=val,
        score_upper_bound=val,
        certified_valid=True,
        repaired=False,
        rejection_reason=None,
        duration_seconds=duration_seconds,
    )


def _dispatch_l3_certifier(
    cfg: _ValidatedPipelineConfig,
    output: Any,
    *,
    can_repair: bool,
) -> tuple[CertificationResult | None, str | None]:
    spec = cfg.spec
    try:
        if cfg.certifier_name == "interval_packing_v1":
            centers, radii, art_err = _extract_2d_and_scalar(
                output, "radii", expected_items=cfg.expected_items
            )
            if art_err is not None:
                return None, art_err
            return (
                certify_circle_packing(
                    spec.problem_id,
                    centers,
                    radii,
                    width=cfg.cw,
                    height=cfg.ch,
                    repair=can_repair,
                ),
                None,
            )
        if cfg.certifier_name == "interval_squares_v1":
            centers, sides, art_err = _extract_2d_and_scalar(
                output, "sides", expected_items=cfg.expected_items
            )
            if art_err is not None:
                return None, art_err
            return (
                certify_squares_in_square(
                    spec.problem_id,
                    centers,
                    sides,
                    container_side=cfg.cs,
                ),
                None,
            )
        assert cfg.certifier_name == "interval_tammes_v1"
        points, art_err = _extract_3d_points(output, expected_items=cfg.expected_items)
        if art_err is not None:
            return None, art_err
        return (
            certify_tammes_sphere(
                spec.problem_id,
                points,
                norm_tolerance=Fraction(str(spec.exact_tolerance)),
            ),
            None,
        )
    except (OverflowError, ValueError, ArithmeticError) as exc:
        return None, f"certifier_error: {exc}"


def _finalize_cert_result(
    spec: ProblemSpec,
    cand_str: str,
    cert_res: CertificationResult,
    *,
    can_repair: bool,
    duration_seconds: float,
) -> EvaluationResult:
    violations_dicts = _cap_violations(cert_res)

    if cert_res.certified_valid:
        if not (math.isfinite(cert_res.score_lower_bound) and math.isfinite(cert_res.score_upper_bound)):
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason="invalid_certified_score: non-finite certified score bound",
                duration_seconds=duration_seconds,
                violations=violations_dicts,
            )
        sound_score = (
            cert_res.score_lower_bound if spec.objective == "maximize" else cert_res.score_upper_bound
        )
        return EvaluationResult(
            ok=True,
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            score=sound_score,
            score_lower_bound=cert_res.score_lower_bound,
            score_upper_bound=cert_res.score_upper_bound,
            certified_valid=True,
            repaired=False,
            rejection_reason=None,
            duration_seconds=duration_seconds,
        )

    if can_repair and cert_res.repair is not None and cert_res.repair.repaired_valid:
        has_negative_radius = any(v.kind == "negative_radius" for v in cert_res.violations)
        if has_negative_radius or cert_res.repair.max_adjustment_ulps > spec.auto_repair_ulps:
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason=(
                    f"repair_exceeds_ulp_budget: max_adjustment_ulps={cert_res.repair.max_adjustment_ulps} "
                    f"exceeds spec certification.auto_repair_ulps={spec.auto_repair_ulps}"
                ),
                duration_seconds=duration_seconds,
                violations=violations_dicts,
            )
        rep_score = cert_res.repair.repaired_score
        if math.isfinite(rep_score):
            return EvaluationResult(
                ok=True,
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                score=rep_score,
                score_lower_bound=rep_score,
                score_upper_bound=rep_score,
                certified_valid=True,
                repaired=True,
                rejection_reason=None,
                duration_seconds=duration_seconds,
                violations=violations_dicts,
            )

    return reject_evaluation(
        problem_id=spec.problem_id,
        candidate_path=cand_str,
        primary_metric=spec.primary_metric,
        reason="certification_failed",
        duration_seconds=duration_seconds,
        violations=violations_dicts,
    )


def _run_validated_pipeline(
    candidate_path: str | Path,
    cfg: _ValidatedPipelineConfig,
    *,
    args_payload: Any = None,
) -> EvaluationResult:
    spec = cfg.spec
    cand_str = str(candidate_path)

    try:
        run_rep = run_candidate_isolated(
            candidate_path,
            entrypoint=spec.entrypoint,
            args_payload=args_payload,
            timeout_seconds=cfg.effective_timeout,
            max_output_bytes=cfg.max_output_bytes,
            required_score_keys=(),  # C06: never trust or require candidate self-reported score!
            sandbox_mode=cfg.effective_sandbox_mode,
            container_image=cfg.container_image,
            memory_mb=cfg.effective_memory_mb,
            pids_limit=cfg.pids_limit,
        )
    except (TypeError, ValueError, RecursionError, FileNotFoundError, OSError) as exc:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=f"runner_input_error: {exc}",
        )

    if not run_rep.ok:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=f"runner_rejected: {run_rep.rejection_reason}",
            duration_seconds=run_rep.duration_seconds,
        )

    if not spec.certification_required:
        assert cfg.host_scorer is not None
        return _run_host_scorer(
            spec,
            cand_str,
            cfg.host_scorer,
            run_rep.output,
            duration_seconds=run_rep.duration_seconds,
        )

    backend = get_certificate_backend(cfg.certifier_name) if cfg.certifier_name is not None else None
    can_repair = (
        cfg.allow_repair
        and spec.auto_repair_ulps > 0
        and spec.objective == "maximize"
        and bool(backend and backend.supports_repair)
    )
    cert_res, cert_err = _dispatch_l3_certifier(cfg, run_rep.output, can_repair=can_repair)
    if cert_err is not None or cert_res is None:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=cert_err or "certifier_error: empty certification result",
            duration_seconds=run_rep.duration_seconds,
        )
    return _finalize_cert_result(
        spec,
        cand_str,
        cert_res,
        can_repair=can_repair,
        duration_seconds=run_rep.duration_seconds,
    )


def _evaluate_with_spec(
    candidate_path: str | Path,
    spec: ProblemSpec,
    *,
    args_payload: Any = None,
    expected_items: int | None = None,
    timeout_seconds: float | None = None,
    max_output_bytes: int = 1_048_576,
    allow_repair: bool = False,
    host_scorer: Callable[[Any], float] | None = None,
    container_width: Fraction = Fraction(1),
    container_height: Fraction = Fraction(1),
    container_side: Fraction = Fraction(1),
    sandbox_mode: str | None = None,
    container_image: str = "python:3.13-slim",
    memory_mb: int | None = None,
    pids_limit: int = 64,
) -> EvaluationResult:
    cfg, cfg_err = _validate_pipeline_config(
        spec,
        expected_items=expected_items,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        allow_repair=allow_repair,
        host_scorer=host_scorer,
        container_width=container_width,
        container_height=container_height,
        container_side=container_side,
        sandbox_mode=sandbox_mode,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
    )
    if cfg_err is not None or cfg is None:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=str(candidate_path),
            primary_metric=spec.primary_metric,
            reason=cfg_err or "invalid_input: invalid evaluation configuration",
        )
    return _run_validated_pipeline(candidate_path, cfg, args_payload=args_payload)


def evaluate_candidate(
    candidate_path: str | Path,
    spec_path: str | Path,
    *,
    args_payload: Any = None,
    expected_items: int | None = None,
    timeout_seconds: float | None = None,
    max_output_bytes: int = 1_048_576,
    allow_repair: bool = False,
    host_scorer: Callable[[Any], float] | None = None,
    container_width: Fraction = Fraction(1),
    container_height: Fraction = Fraction(1),
    container_side: Fraction = Fraction(1),
    sandbox_mode: str | None = None,
    container_image: str = "python:3.13-slim",
    memory_mb: int | None = None,
    pids_limit: int = 64,
) -> EvaluationResult:
    """Run the full fail-closed CUPEL evaluation pipeline for one candidate file."""
    spec_rep = load_and_validate_spec(spec_path)
    if not spec_rep.valid or spec_rep.spec is None:
        return reject_evaluation(
            problem_id="",
            candidate_path=str(candidate_path),
            primary_metric="",
            reason=f"invalid_spec: {len(spec_rep.issues)} issue(s)",
            spec_issues=tuple(spec_rep.to_dict()["issues"]),
        )
    return _evaluate_with_spec(
        candidate_path,
        spec_rep.spec,
        args_payload=args_payload,
        expected_items=expected_items,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        allow_repair=allow_repair,
        host_scorer=host_scorer,
        container_width=container_width,
        container_height=container_height,
        container_side=container_side,
        sandbox_mode=sandbox_mode,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
    )


def compile_pipeline_config(
    spec_path: str | Path,
    *,
    expected_items: int | None = None,
    timeout_seconds: float | None = None,
    max_output_bytes: int = 1_048_576,
    allow_repair: bool = False,
    host_scorer: Callable[[Any], float] | None = None,
    container_width: Fraction = Fraction(1),
    container_height: Fraction = Fraction(1),
    container_side: Fraction = Fraction(1),
    sandbox_mode: str | None = None,
    container_image: str = "python:3.13-slim",
    memory_mb: int | None = None,
    pids_limit: int = 64,
) -> _ValidatedPipelineConfig:
    """Eagerly validate ``spec_path`` and pipeline options into an immutable config snapshot."""
    spec_rep = load_and_validate_spec(spec_path)
    if not spec_rep.valid or spec_rep.spec is None:
        raise ValueError(f"Invalid problem spec {spec_path}: {spec_rep.issues}")
    cfg, cfg_err = _validate_pipeline_config(
        spec_rep.spec,
        expected_items=expected_items,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        allow_repair=allow_repair,
        host_scorer=host_scorer,
        container_width=container_width,
        container_height=container_height,
        container_side=container_side,
        sandbox_mode=sandbox_mode,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
    )
    if cfg_err is not None or cfg is None:
        raise ValueError(cfg_err or "Invalid evaluator options")
    return cfg


def run_compiled_pipeline(
    candidate_path: str | Path,
    cfg: _ValidatedPipelineConfig,
    *,
    args_payload: Any = None,
) -> EvaluationResult:
    """Execute a pre-validated immutable pipeline config against one candidate file."""
    return _run_validated_pipeline(candidate_path, cfg, args_payload=args_payload)


def make_openevolve_evaluator(
    spec_path: str | Path,
    *,
    expected_items: int | None = None,
    timeout_seconds: float | None = None,
    max_output_bytes: int = 1_048_576,
    allow_repair: bool = False,
    host_scorer: Callable[[Any], float] | None = None,
    container_width: Fraction = Fraction(1),
    container_height: Fraction = Fraction(1),
    container_side: Fraction = Fraction(1),
    sandbox_mode: str | None = None,
    container_image: str = "python:3.13-slim",
    memory_mb: int | None = None,
    pids_limit: int = 64,
) -> Callable[[str | Path], dict[str, float]]:
    """Build a drop-in OpenEvolve / ShinkaEvolve ``evaluate(program_path)`` function.

    Eagerly validates ``spec_path``, policy, certifiers, and all options (fail-fast
    ``ValueError`` on misconfiguration), and pins the validated immutable
    ``_ValidatedPipelineConfig`` snapshot in the closure to eliminate disk TOCTOU,
    cwd drift, and redundant per-call policy re-validation.
    """
    cfg = compile_pipeline_config(
        spec_path,
        expected_items=expected_items,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        allow_repair=allow_repair,
        host_scorer=host_scorer,
        container_width=container_width,
        container_height=container_height,
        container_side=container_side,
        sandbox_mode=sandbox_mode,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
    )

    def _evaluate(program_path: str | Path) -> dict[str, float]:
        return _run_validated_pipeline(program_path, cfg).to_openevolve_metrics()

    return _evaluate
