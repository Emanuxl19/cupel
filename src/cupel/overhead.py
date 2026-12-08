"""Reproducible wall-clock overhead benchmark comparing baseline vs CUPEL isolation modes.

Measures ``delta_ms = T_cupel - T_baseline`` and ``overhead_ratio = delta_ms / T_baseline`` across
configurable synthetic workload durations for ``subprocess``, ``bwrap``, and ``container`` modes
using 100% Python 3.11+ stdlib. The ratio is ``None`` (for the baseline row and every mode)
when the *unrounded* baseline median is below 1 ms: dividing by a near-zero, timer-noise
baseline yields meaningless numbers, so only ``delta_ms`` is reported for those workloads.
When the baseline is at least 1 ms, the baseline row carries the self-comparison value 0.0.
"""

from __future__ import annotations

import math
import statistics
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cupel._primitives import is_strict_finite_number, is_strict_int
from cupel.runner import run_candidate_isolated, validate_container_options

_OVERHEAD_MAX_TRIALS = 100
_OVERHEAD_MAX_WARMUP = 10
_OVERHEAD_MAX_WORKLOADS = 10
_OVERHEAD_MAX_WORKLOAD_MS = 5000.0
_OVERHEAD_MAX_TIMEOUT_SEC = 3600.0
_OVERHEAD_ALLOWED_MODES = frozenset({"subprocess", "bwrap", "container"})
_OVERHEAD_MIN_RATIO_BASELINE_MS = 1.0

_SYNTHETIC_CANDIDATE_SOURCE = (
    "import time\n"
    "def evaluate(args):\n"
    "    ms = float(args['sleep_ms'])\n"
    "    if ms > 0.0:\n"
    "        time.sleep(ms / 1000.0)\n"
    "    return {'score': 1.0}\n"
)


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary latency statistics (in milliseconds) for one benchmark mode."""

    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    delta_ms: float = 0.0
    overhead_ratio: float | None = 0.0

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WorkloadOverhead:
    """Baseline vs isolation mode latency measurements for a single workload duration."""

    workload_ms: float
    baseline: LatencyStats
    modes: dict[str, LatencyStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_ms": self.workload_ms,
            "baseline": self.baseline.to_dict(),
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
        }


@dataclass(frozen=True, slots=True)
class OverheadReport:
    """Complete reproducible overhead benchmark report."""

    trials: int
    warmup: int
    workloads: tuple[WorkloadOverhead, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "warmup": self.warmup,
            "workloads": [w.to_dict() for w in self.workloads],
        }


def _summarize_samples(
    samples_ms: list[float], *, baseline_median_ms: float | None = None
) -> tuple[LatencyStats, float]:
    ordered = sorted(samples_ms)
    med = float(statistics.median(ordered))
    mean = float(statistics.fmean(ordered))
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    p95 = float(ordered[p95_idx])
    ratio: float | None
    if baseline_median_ms is None:
        # Baseline row: 0.0 is the self-comparison value, defined only when the baseline itself is >= 1 ms.
        delta = 0.0
        ratio = 0.0 if med >= _OVERHEAD_MIN_RATIO_BASELINE_MS else None
    else:
        delta = med - baseline_median_ms
        ratio = (
            round(delta / baseline_median_ms, 4)
            if baseline_median_ms >= _OVERHEAD_MIN_RATIO_BASELINE_MS
            else None
        )
    stats = LatencyStats(
        median_ms=round(med, 4),
        mean_ms=round(mean, 4),
        p95_ms=round(p95, 4),
        min_ms=round(float(ordered[0]), 4),
        max_ms=round(float(ordered[-1]), 4),
        delta_ms=round(delta, 4),
        overhead_ratio=ratio,
    )
    return stats, med


def _validate_overhead_inputs(
    trials: int,
    warmup: int,
    workloads_ms: Sequence[float],
    modes: Sequence[str],
    *,
    container_image: str,
    memory_mb: int,
    pids_limit: int,
    timeout_seconds: float,
) -> tuple[list[float], list[str]]:
    if not is_strict_int(trials) or not (1 <= trials <= _OVERHEAD_MAX_TRIALS):
        raise ValueError(f"trials must be an int in [1, {_OVERHEAD_MAX_TRIALS}]")
    if not is_strict_int(warmup) or not (0 <= warmup <= _OVERHEAD_MAX_WARMUP):
        raise ValueError(f"warmup must be an int in [0, {_OVERHEAD_MAX_WARMUP}]")
    if not is_strict_finite_number(timeout_seconds) or not (
        0.0 < float(timeout_seconds) <= _OVERHEAD_MAX_TIMEOUT_SEC
    ):
        raise ValueError(
            f"timeout_seconds must be finite in (0.0, {_OVERHEAD_MAX_TIMEOUT_SEC}], got {timeout_seconds!r}"
        )
    validate_container_options(image=container_image, memory_mb=memory_mb, pids_limit=pids_limit)
    if isinstance(workloads_ms, (str, bytes)) or not isinstance(workloads_ms, Sequence):
        raise ValueError("workloads_ms must be a non-empty sequence of numbers")
    if not (1 <= len(workloads_ms) <= _OVERHEAD_MAX_WORKLOADS):
        raise ValueError(f"workloads_ms must contain between 1 and {_OVERHEAD_MAX_WORKLOADS} values")
    clean_workloads: list[float] = []
    for w in workloads_ms:
        if not is_strict_finite_number(w) or not (0.0 <= float(w) <= _OVERHEAD_MAX_WORKLOAD_MS):
            raise ValueError(
                f"Each workload_ms must be finite in [0.0, {_OVERHEAD_MAX_WORKLOAD_MS}], got {w!r}"
            )
        clean_workloads.append(float(w))

    if isinstance(modes, (str, bytes)) or not isinstance(modes, Sequence) or not modes:
        raise ValueError("modes must be a non-empty sequence of isolation mode names")
    clean_modes: list[str] = []
    for mode in modes:
        if not isinstance(mode, str) or mode not in _OVERHEAD_ALLOWED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; allowed: {sorted(_OVERHEAD_ALLOWED_MODES)}")
        if mode not in clean_modes:
            clean_modes.append(mode)
    return clean_workloads, clean_modes


def _measure_baseline_ms(workload_ms: float, *, trials: int, warmup: int) -> tuple[LatencyStats, float]:
    sleep_sec = workload_ms / 1000.0
    for _ in range(warmup):
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
    samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return _summarize_samples(samples)


def _measure_mode_ms(
    cand_path: Path,
    workload_ms: float,
    *,
    mode: str,
    trials: int,
    warmup: int,
    baseline_median_ms: float,
    container_image: str,
    memory_mb: int,
    pids_limit: int,
    timeout_seconds: float,
) -> LatencyStats:
    payload = {"sleep_ms": workload_ms}
    for _ in range(warmup):
        rep = run_candidate_isolated(
            cand_path,
            entrypoint="evaluate",
            args_payload=payload,
            timeout_seconds=timeout_seconds,
            sandbox_mode=mode,
            container_image=container_image,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
        )
        if not rep.ok:
            raise RuntimeError(f"Overhead warmup failed in mode={mode!r}: {rep.rejection_reason}")

    samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        rep = run_candidate_isolated(
            cand_path,
            entrypoint="evaluate",
            args_payload=payload,
            timeout_seconds=timeout_seconds,
            sandbox_mode=mode,
            container_image=container_image,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not rep.ok:
            raise RuntimeError(f"Overhead trial failed in mode={mode!r}: {rep.rejection_reason}")
        samples.append(elapsed_ms)
    stats, _ = _summarize_samples(samples, baseline_median_ms=baseline_median_ms)
    return stats


def run_overhead_benchmark(
    *,
    trials: int = 5,
    warmup: int = 1,
    workloads_ms: Sequence[float] = (0.0, 5.0, 50.0),
    modes: Sequence[str] = ("subprocess",),
    container_image: str = "python:3.13-slim",
    memory_mb: int = 128,
    pids_limit: int = 32,
    timeout_seconds: float = 20.0,
) -> OverheadReport:
    """Measure end-to-end wall-clock overhead of CUPEL isolation modes vs in-process baseline."""
    clean_workloads, clean_modes = _validate_overhead_inputs(
        trials,
        warmup,
        workloads_ms,
        modes,
        container_image=container_image,
        memory_mb=memory_mb,
        pids_limit=pids_limit,
        timeout_seconds=timeout_seconds,
    )
    results: list[WorkloadOverhead] = []

    with tempfile.TemporaryDirectory(prefix="cupel_overhead_", ignore_cleanup_errors=True) as tmp:
        cand_path = Path(tmp) / "synthetic_workload.py"
        cand_path.write_text(_SYNTHETIC_CANDIDATE_SOURCE, encoding="utf-8")

        for wl_ms in clean_workloads:
            baseline, raw_baseline_med = _measure_baseline_ms(wl_ms, trials=trials, warmup=warmup)
            mode_stats: dict[str, LatencyStats] = {}
            for mode in clean_modes:
                mode_stats[mode] = _measure_mode_ms(
                    cand_path,
                    wl_ms,
                    mode=mode,
                    trials=trials,
                    warmup=warmup,
                    baseline_median_ms=raw_baseline_med,
                    container_image=container_image,
                    memory_mb=memory_mb,
                    pids_limit=pids_limit,
                    timeout_seconds=timeout_seconds,
                )
            results.append(WorkloadOverhead(workload_ms=wl_ms, baseline=baseline, modes=mode_stats))

    return OverheadReport(trials=trials, warmup=warmup, workloads=tuple(results))


__all__ = ["LatencyStats", "OverheadReport", "WorkloadOverhead", "run_overhead_benchmark"]
