"""First-class drop-in engine adapters for OpenEvolve and ShinkaEvolve.

Both adapters eagerly compile and pin an immutable CUPEL pipeline configuration
(immune to disk TOCTOU and ``os.chdir()`` drift) and return strictly finite,
JSON-safe metrics without trusting candidate self-reported scores (C06).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cupel._primitives import is_strict_finite_number
from cupel.pipeline import (
    EvaluationResult,
    _ValidatedPipelineConfig,
    compile_pipeline_config,
    run_compiled_pipeline,
)

_MAX_FEEDBACK_CHARS = 512
_SUPPORTED_ENGINES = frozenset({"openevolve", "shinkaevolve"})


def _safe_finite_float(val: Any) -> float:
    return float(val) if is_strict_finite_number(val) else 0.0


def _format_shinka_result(res: EvaluationResult) -> tuple[dict[str, Any], bool]:
    """Convert an ``EvaluationResult`` into ShinkaEvolve's ``(metrics, correct)`` tuple."""
    is_valid = bool(res.ok and res.certified_valid)
    score = _safe_finite_float(res.score) if res.ok else 0.0
    metric_name = res.primary_metric or "primary_metric"

    public: dict[str, Any] = {
        "certified": bool(res.ok and res.certified_valid),
        "repaired": bool(res.ok and res.repaired),
    }
    if metric_name not in public:
        public[metric_name] = score
    private: dict[str, Any] = {
        "rejection_reason": res.rejection_reason,
        "violation_count": len(res.violations),
        "score_lower_bound": _safe_finite_float(res.score_lower_bound),
        "score_upper_bound": _safe_finite_float(res.score_upper_bound),
        "duration_seconds": _safe_finite_float(res.duration_seconds),
    }
    if res.ok:
        feedback = f"CUPEL verified ({metric_name}={score:.12g}, certified={res.certified_valid}, repaired={res.repaired})."
    else:
        reason = res.rejection_reason or "rejected"
        feedback = f"CUPEL rejected candidate: {reason} (violations={len(res.violations)})."

    metrics: dict[str, Any] = {
        "combined_score": res.engine_fitness(),
        "public": public,
        "private": private,
        "text_feedback": feedback[:_MAX_FEEDBACK_CHARS],
    }
    return metrics, is_valid


@dataclass(frozen=True, slots=True)
class OpenEvolveAdapter:
    """Drop-in ``EvaluatorAdapter`` for OpenEvolve returning finite float metric dicts."""

    _cfg: _ValidatedPipelineConfig
    engine_name: str = "openevolve"

    def evaluate_result(self, program_path: str | Path) -> EvaluationResult:
        return run_compiled_pipeline(program_path, self._cfg)

    def __call__(self, program_path: str | Path) -> dict[str, float]:
        return self.evaluate_result(program_path).to_openevolve_metrics()


@dataclass(frozen=True, slots=True)
class ShinkaEvolveAdapter:
    """Drop-in adapter for ShinkaEvolve supporting both ``EvaluatorAdapter`` and ``(metrics, correct)``."""

    _cfg: _ValidatedPipelineConfig
    engine_name: str = "shinkaevolve"

    def evaluate_result(self, program_path: str | Path) -> EvaluationResult:
        return run_compiled_pipeline(program_path, self._cfg)

    def evaluate_shinka(self, program_path: str | Path) -> tuple[dict[str, Any], bool]:
        """Return ShinkaEvolve's native ``(metrics_dict, correct_bool)`` tuple."""
        return _format_shinka_result(self.evaluate_result(program_path))

    def __call__(self, program_path: str | Path) -> dict[str, float]:
        return self.evaluate_result(program_path).to_openevolve_metrics()


def make_shinkaevolve_evaluator(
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
) -> Callable[[str | Path], tuple[dict[str, Any], bool]]:
    """Build a drop-in ShinkaEvolve ``evaluate(program_path) -> (metrics, correct)`` function."""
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
    adapter = ShinkaEvolveAdapter(_cfg=cfg)
    return adapter.evaluate_shinka


def hardened_evaluator(
    spec_path: str | Path,
    *,
    engine: str = "openevolve",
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
) -> OpenEvolveAdapter | ShinkaEvolveAdapter:
    """Eagerly construct a hardened ``EvaluatorAdapter`` for the chosen discovery engine."""
    if not isinstance(engine, str) or engine.lower() not in _SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; supported: {sorted(_SUPPORTED_ENGINES)}")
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
    if engine.lower() == "shinkaevolve":
        return ShinkaEvolveAdapter(_cfg=cfg)
    return OpenEvolveAdapter(_cfg=cfg)


__all__ = [
    "OpenEvolveAdapter",
    "ShinkaEvolveAdapter",
    "hardened_evaluator",
    "make_shinkaevolve_evaluator",
]
