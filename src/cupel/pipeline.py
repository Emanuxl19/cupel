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

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cupel.certifier import (
    CertificationResult,
    certify_circle_packing,
    certify_squares_in_square,
    certify_tammes_sphere,
)
from cupel.runner import run_candidate_isolated
from cupel.spec_loader import ProblemSpec, load_and_validate_spec

SUPPORTED_CERTIFIERS = frozenset(
    {
        "interval_packing_v1",
        "interval_squares_v1",
        "interval_tammes_v1",
    }
)
_EXACT_ZERO_CERTIFIERS = frozenset({"interval_packing_v1", "interval_squares_v1"})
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


def _is_strict_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _validate_positive_dim(val: Any, name: str) -> tuple[Fraction | None, str | None]:
    if isinstance(val, bool) or not isinstance(val, (Fraction, int, float)):
        return None, f"invalid_input: {name} must be a finite positive Fraction/int/float"
    if isinstance(val, Fraction):
        if (
            val <= 0
            or val.numerator.bit_length() > _MAX_DIM_BITS
            or val.denominator.bit_length() > _MAX_DIM_BITS
        ):
            return None, f"invalid_input: {name} must be positive and within rational bit limits"
        try:
            if not math.isfinite(float(val)):
                return None, f"invalid_input: {name} overflows float64 bounds"
        except OverflowError:
            return None, f"invalid_input: {name} overflows float64 bounds"
        return val, None
    if not _is_strict_finite_number(val) or float(val) <= 0.0:
        return None, f"invalid_input: {name} must be a finite positive number"
    frac = Fraction(str(val)) if isinstance(val, float) else Fraction(val)
    if (
        frac <= 0
        or frac.numerator.bit_length() > _MAX_DIM_BITS
        or frac.denominator.bit_length() > _MAX_DIM_BITS
    ):
        return None, f"invalid_input: {name} exceeds rational bit limits"
    return frac, None


def check_runner_spec_policy(
    spec: ProblemSpec,
    *,
    entrypoint: str | None = None,
    timeout_seconds: float | None = None,
) -> str | None:
    """Verify that the local JSON-only isolated runner can strictly honor ``spec``.

    Returns ``None`` when compliant, or a structured rejection reason string.
    """
    if spec.language.lower() != "python":
        return (
            f"unsupported_spec_policy: isolated runner only supports python candidates, got {spec.language!r}"
        )
    if spec.ipc not in {"json", "json_or_npz_no_pickle"}:
        return f"unsupported_spec_policy: isolated runner requires JSON-compatible IPC, got {spec.ipc!r}"
    if spec.sandbox_mode not in {"auto", "subprocess"}:
        return (
            f"unsupported_spec_policy: isolated runner cannot satisfy "
            f"sandbox.mode={spec.sandbox_mode!r} without silent downgrade"
        )
    if spec.env_allowlist:
        return (
            "unsupported_spec_policy: isolated runner strips environment unconditionally "
            "and cannot honor non-empty sandbox.env_allowlist"
        )
    if spec.primary_metric == "certified":
        return "unsupported_spec_policy: evaluator.primary_metric cannot use reserved name 'certified'"
    if entrypoint is not None and entrypoint != spec.entrypoint:
        return (
            f"spec_policy_violation: --entrypoint {entrypoint!r} conflicts with "
            f"spec candidate.entrypoint {spec.entrypoint!r}"
        )
    if timeout_seconds is not None:
        if not _is_strict_finite_number(timeout_seconds) or float(timeout_seconds) <= 0.0:
            return f"spec_policy_violation: timeout must be finite > 0, got {timeout_seconds!r}"
        if float(timeout_seconds) > spec.timeout_seconds:
            return (
                f"spec_policy_violation: --timeout ({float(timeout_seconds)}s) exceeds "
                f"spec sandbox.timeout_seconds ({spec.timeout_seconds}s)"
            )
    return None


def _validate_certifiers_policy(spec: ProblemSpec) -> tuple[str | None, str | None]:
    if not spec.certification_required:
        return None, None
    if not spec.certifiers:
        return None, "unsupported_certifier: certification is required but certifiers list is empty"
    for name in spec.certifiers:
        if name not in SUPPORTED_CERTIFIERS:
            return None, f"unsupported_certifier: {name!r} is not registered in CUPEL pipeline"
    unique = set(spec.certifiers)
    if len(unique) > 1:
        return (
            None,
            f"unsupported_certifier: multiple distinct certifiers {list(spec.certifiers)!r} are not supported in one pass",
        )
    chosen = spec.certifiers[0]
    if chosen in _EXACT_ZERO_CERTIFIERS and spec.exact_tolerance > 0.0:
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
    if (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or not (_MIN_OUTPUT_BYTES <= max_output_bytes <= _MAX_OUTPUT_BYTES_CAP)
    ):
        return (
            None,
            f"invalid_input: max_output_bytes must be an int in [{_MIN_OUTPUT_BYTES}, {_MAX_OUTPUT_BYTES_CAP}]",
        )
    min_items = 2 if certifier_name == "interval_tammes_v1" else 1
    if expected_items is not None and (
        isinstance(expected_items, bool)
        or not isinstance(expected_items, int)
        or not (min_items <= expected_items <= _MAX_CERT_ITEMS)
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
        return (
            [],
            [],
            f"artifact_too_large: item count {n} exceeds safety cap {_MAX_CERT_ITEMS}",
        )
    if expected_items is not None and n != expected_items:
        return (
            [],
            [],
            f"cardinality_mismatch: expected {expected_items} items, got {n}",
        )

    clean_centers: list[list[int | float]] = []
    clean_scalars: list[int | float] = []
    for i, (pt, sc) in enumerate(zip(centers_raw, scalars_raw, strict=True)):
        if not isinstance(pt, list) or len(pt) != 2:
            return [], [], f"invalid_candidate_artifact: centers[{i}] must be a 2-element list"
        if not (_is_strict_finite_number(pt[0]) and _is_strict_finite_number(pt[1])):
            return (
                [],
                [],
                f"invalid_candidate_artifact: centers[{i}] contains non-finite or non-numeric coordinate",
            )
        if not _is_strict_finite_number(sc):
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
        if not all(_is_strict_finite_number(coord) for coord in pt):
            return (
                [],
                f"invalid_candidate_artifact: points[{i}] contains non-finite or non-numeric coordinate",
            )
        clean_pts.append([pt[0], pt[1], pt[2]])
    return clean_pts, None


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
) -> EvaluationResult:
    cand_str = str(candidate_path)

    # Validate spec policy & certifiers before executing any untrusted code
    policy_err = check_runner_spec_policy(spec, timeout_seconds=timeout_seconds)
    if policy_err is not None:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=policy_err,
        )

    certifier_name, cert_err = _validate_certifiers_policy(spec)
    if cert_err is not None:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=cert_err,
        )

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
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=opt_err or "invalid_input: invalid evaluation options",
        )
    cw, ch, cs = dims

    if args_payload is not None:
        try:
            json.dumps(args_payload, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason=f"invalid_input: args_payload is not finite JSON: {exc}",
            )

    if not spec.certification_required and host_scorer is None:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason="missing_host_scorer: spec requires host score recomputation (C06) without an L3 certifier",
        )

    effective_timeout = timeout_seconds if timeout_seconds is not None else spec.timeout_seconds

    # Stage 3: Execute candidate in hardened JSON-only isolated subprocess
    try:
        run_rep = run_candidate_isolated(
            candidate_path,
            entrypoint=spec.entrypoint,
            args_payload=args_payload,
            timeout_seconds=effective_timeout,
            max_output_bytes=max_output_bytes,
            required_score_keys=(),  # C06: never trust or require candidate self-reported score!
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

    # Stage 4a: Non-geometry host-side scorer (C06 recomputation)
    if not spec.certification_required:
        assert host_scorer is not None
        try:
            raw_score = host_scorer(run_rep.output)
        except Exception as exc:
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason=f"host_scorer_error: {exc}",
                duration_seconds=run_rep.duration_seconds,
            )
        if not _is_strict_finite_number(raw_score):
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason=f"invalid_host_score: host_scorer returned non-finite or non-numeric value {raw_score!r}",
                duration_seconds=run_rep.duration_seconds,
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
            duration_seconds=run_rep.duration_seconds,
        )

    # Stage 4b: Exact L3 geometric certification & host score recomputation (C06 + C08)
    cert_res: CertificationResult
    can_repair = allow_repair and spec.auto_repair_ulps > 0 and spec.objective == "maximize"

    try:
        if certifier_name == "interval_packing_v1":
            centers, radii, art_err = _extract_2d_and_scalar(
                run_rep.output,
                "radii",
                expected_items=expected_items,
            )
            if art_err is not None:
                return reject_evaluation(
                    problem_id=spec.problem_id,
                    candidate_path=cand_str,
                    primary_metric=spec.primary_metric,
                    reason=art_err,
                    duration_seconds=run_rep.duration_seconds,
                )
            cert_res = certify_circle_packing(
                spec.problem_id,
                centers,
                radii,
                width=cw,
                height=ch,
                repair=can_repair,
            )
        elif certifier_name == "interval_squares_v1":
            centers, sides, art_err = _extract_2d_and_scalar(
                run_rep.output,
                "sides",
                expected_items=expected_items,
            )
            if art_err is not None:
                return reject_evaluation(
                    problem_id=spec.problem_id,
                    candidate_path=cand_str,
                    primary_metric=spec.primary_metric,
                    reason=art_err,
                    duration_seconds=run_rep.duration_seconds,
                )
            cert_res = certify_squares_in_square(
                spec.problem_id,
                centers,
                sides,
                container_side=cs,
            )
        else:
            assert certifier_name == "interval_tammes_v1"
            points, art_err = _extract_3d_points(run_rep.output, expected_items=expected_items)
            if art_err is not None:
                return reject_evaluation(
                    problem_id=spec.problem_id,
                    candidate_path=cand_str,
                    primary_metric=spec.primary_metric,
                    reason=art_err,
                    duration_seconds=run_rep.duration_seconds,
                )
            cert_res = certify_tammes_sphere(
                spec.problem_id,
                points,
                norm_tolerance=Fraction(str(spec.exact_tolerance)),
            )
    except (OverflowError, ValueError, ArithmeticError) as exc:
        return reject_evaluation(
            problem_id=spec.problem_id,
            candidate_path=cand_str,
            primary_metric=spec.primary_metric,
            reason=f"certifier_error: {exc}",
            duration_seconds=run_rep.duration_seconds,
        )

    violations_dicts = _cap_violations(cert_res)

    if cert_res.certified_valid:
        if not (math.isfinite(cert_res.score_lower_bound) and math.isfinite(cert_res.score_upper_bound)):
            return reject_evaluation(
                problem_id=spec.problem_id,
                candidate_path=cand_str,
                primary_metric=spec.primary_metric,
                reason="invalid_certified_score: non-finite certified score bound",
                duration_seconds=run_rep.duration_seconds,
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
            duration_seconds=run_rep.duration_seconds,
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
                duration_seconds=run_rep.duration_seconds,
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
                duration_seconds=run_rep.duration_seconds,
                violations=violations_dicts,
            )

    return reject_evaluation(
        problem_id=spec.problem_id,
        candidate_path=cand_str,
        primary_metric=spec.primary_metric,
        reason="certification_failed",
        duration_seconds=run_rep.duration_seconds,
        violations=violations_dicts,
    )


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
) -> EvaluationResult:
    """Run the full fail-closed CUPEL evaluation pipeline for one candidate file."""
    cand_str = str(candidate_path)

    spec_rep = load_and_validate_spec(spec_path)
    if not spec_rep.valid or spec_rep.spec is None:
        return reject_evaluation(
            problem_id="",
            candidate_path=cand_str,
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
    )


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
) -> Callable[[str | Path], dict[str, float]]:
    """Build a drop-in OpenEvolve / ShinkaEvolve ``evaluate(program_path)`` function.

    Eagerly validates ``spec_path``, policy, certifiers, and all options (fail-fast
    ``ValueError`` on misconfiguration), and pins the validated immutable
    ``ProblemSpec`` snapshot in the closure to eliminate disk TOCTOU and cwd drift.
    """
    spec_rep = load_and_validate_spec(spec_path)
    if not spec_rep.valid or spec_rep.spec is None:
        raise ValueError(f"Invalid problem spec {spec_path}: {spec_rep.issues}")
    pinned_spec = spec_rep.spec

    policy_err = check_runner_spec_policy(pinned_spec, timeout_seconds=timeout_seconds)
    if policy_err is not None:
        raise ValueError(policy_err)
    certifier_name, cert_err = _validate_certifiers_policy(pinned_spec)
    if cert_err is not None:
        raise ValueError(cert_err)
    if not pinned_spec.certification_required and host_scorer is None:
        raise ValueError("host_scorer is required when spec.certification_required is False")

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
        raise ValueError(opt_err or "Invalid evaluator options")
    cw, ch, cs = dims

    def _evaluate(program_path: str | Path) -> dict[str, float]:
        res = _evaluate_with_spec(
            program_path,
            pinned_spec,
            expected_items=expected_items,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            allow_repair=allow_repair,
            host_scorer=host_scorer,
            container_width=cw,
            container_height=ch,
            container_side=cs,
        )
        return res.to_openevolve_metrics()

    return _evaluate
