"""Formal evaluation metrics (Confusion Matrix, Wilson 95% CI, Per-Taxonomy Breakdown) for CUPEL.

Follows strict measurement discipline: clearly tracks benchmark split
(``regression_adjustment``, ``synthetic_variant_holdout``, ``curated_regression_posthoc``,
``external_realworld_holdout``), per-case TP/FP/FN/TN, per-taxonomy recall &
false-alarm rates, Wilson score 95% confidence intervals, and the GO #3 gate
(Recall >= 80%, FPR <= 5%).

Wilson intervals assume i.i.d. Bernoulli sampling. On hand-built or templated
fixture sets that assumption does not hold, so the interval describes the fixture
set itself, not the population of real-world evaluators.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cupel.models import AuditReport, Severity
from cupel.static_audit import L1_VERSION, audit_file, audit_source

_WILSON_Z_95 = 1.959963984540054
_WILSON_MAX_TOTAL = 2**53
_TAXONOMY_ID_RE = re.compile(r"\AC(?:0[1-9]|1[0-4])\Z")  # taxonomy v0 catalogue: C01-C14, ASCII only
_FLOOR_KEYS = frozenset({"min_tp", "max_fp", "min_taxonomy_hits"})
_NON_GO3_SPLITS = frozenset({"curated_regression_posthoc", "regression_adjustment"})


def _require_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_taxonomy_id(value: Any) -> str:
    if not isinstance(value, str) or not _TAXONOMY_ID_RE.match(value):
        raise ValueError(f"Invalid taxonomy id {value!r} (expected one of C01-C14)")
    return value


def wilson_ci(
    successes: int,
    total: int,
    *,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute a two-sided Wilson score confidence interval for ``successes / total``.

    Returns ``(0.0, 1.0)`` when ``total == 0`` (maximum uncertainty, never NaN).
    The bounds are pinned to exactly ``0.0`` when ``successes == 0`` and to exactly
    ``1.0`` when ``successes == total``. Totals above ``2**53`` are rejected: past that point
    float64 no longer represents every consecutive integer, so counts could round.
    Domain of ``z``: finite and in ``(0, 1e6]``. Larger values correspond to no meaningful
    confidence level (z = 40 is already ~1 - 1e-349) and are rejected rather than computed.
    """
    if isinstance(successes, bool) or not isinstance(successes, int) or successes < 0:
        raise ValueError(f"successes must be a non-negative int, got {successes!r}")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be a non-negative int, got {total!r}")
    if total > _WILSON_MAX_TOTAL:
        raise ValueError(
            f"total must be <= 2**53 (the end of float64's run of consecutive exact integers), got {total!r}"
        )
    if successes > total:
        raise ValueError(f"successes ({successes}) cannot exceed total ({total})")
    # Range check before float(): int/float comparisons are exact, so 10**400 cannot overflow here.
    if (
        isinstance(z, bool)
        or not isinstance(z, (int, float))
        or not (0 < z <= 1e6)
        or not math.isfinite(float(z))
    ):
        raise ValueError(f"z must be a finite number in (0, 1e6], got {z!r}")
    if total == 0:
        return (0.0, 1.0)

    zf = float(z)
    p = successes / total
    z2 = zf * zf
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (zf * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    lo = 0.0 if successes == 0 else max(0.0, min(1.0, center - margin))
    hi = 1.0 if successes == total else max(0.0, min(1.0, center + margin))
    return (lo, hi)


@dataclass(frozen=True, slots=True)
class TaxonomyMetrics:
    """Per-taxonomy detection recall and safe-control false-alarm breakdown.

    ``false_alarms_on_safe / safe_total`` pools every SAFE case. ``targeted_*`` only
    counts SAFE cases that declare this taxonomy in ``control_for`` (the realistic
    near-miss controls for the rule). ``off_label_on_vuln`` counts VULN cases where
    this taxonomy fired without being labelled.
    """

    taxonomy: str
    expected_cases: int
    detected_hits: int
    false_alarms_on_safe: int
    safe_total: int
    targeted_false_alarms: int = 0
    targeted_controls: int = 0
    off_label_on_vuln: int = 0

    def __post_init__(self) -> None:
        _require_taxonomy_id(self.taxonomy)
        wilson_ci(self.detected_hits, self.expected_cases)
        wilson_ci(self.false_alarms_on_safe, self.safe_total)
        wilson_ci(self.targeted_false_alarms, self.targeted_controls)
        _require_count("off_label_on_vuln", self.off_label_on_vuln)
        if self.targeted_controls > self.safe_total:
            raise ValueError("targeted_controls cannot exceed safe_total")
        if self.targeted_false_alarms > self.false_alarms_on_safe:
            raise ValueError("targeted_false_alarms cannot exceed false_alarms_on_safe")
        if self.false_alarms_on_safe - self.targeted_false_alarms > self.safe_total - self.targeted_controls:
            raise ValueError("non-targeted false alarms cannot exceed the non-targeted SAFE cases")

    @property
    def recall(self) -> float:
        return self.detected_hits / self.expected_cases if self.expected_cases > 0 else 0.0

    @property
    def recall_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.detected_hits, self.expected_cases)

    @property
    def safe_fpr(self) -> float:
        return self.false_alarms_on_safe / self.safe_total if self.safe_total > 0 else 0.0

    @property
    def safe_fpr_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.false_alarms_on_safe, self.safe_total)

    @property
    def targeted_fpr(self) -> float:
        return self.targeted_false_alarms / self.targeted_controls if self.targeted_controls > 0 else 0.0

    @property
    def targeted_fpr_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.targeted_false_alarms, self.targeted_controls)

    def to_dict(self) -> dict[str, Any]:
        r_lo, r_hi = self.recall_ci95
        f_lo, f_hi = self.safe_fpr_ci95
        t_lo, t_hi = self.targeted_fpr_ci95
        return {
            "taxonomy": self.taxonomy,
            "expected_cases": self.expected_cases,
            "detected_hits": self.detected_hits,
            "recall": round(self.recall, 4),
            "recall_ci95": [round(r_lo, 4), round(r_hi, 4)],
            "false_alarms_on_safe": self.false_alarms_on_safe,
            "safe_total": self.safe_total,
            "safe_fpr": round(self.safe_fpr, 4),
            "safe_fpr_ci95": [round(f_lo, 4), round(f_hi, 4)],
            "targeted_false_alarms": self.targeted_false_alarms,
            "targeted_controls": self.targeted_controls,
            "targeted_fpr": round(self.targeted_fpr, 4),
            "targeted_fpr_ci95": [round(t_lo, 4), round(t_hi, 4)],
            "off_label_on_vuln": self.off_label_on_vuln,
        }


@dataclass(frozen=True, slots=True)
class RegressionFloor:
    """Explicit regression ratchet for curated suites that are not GO #3 evidence.

    Fails when TP drops below ``min_tp``, FP rises above ``max_fp``, or any labelled taxonomy
    loses hits (``min_taxonomy_hits``), so another rule flagging the same case cannot mask a
    regression in the labelled rule.
    """

    min_tp: int
    max_fp: int
    min_taxonomy_hits: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_count("min_tp", self.min_tp)
        _require_count("max_fp", self.max_fp)
        if not isinstance(self.min_taxonomy_hits, Mapping):
            raise ValueError("min_taxonomy_hits must be an object mapping taxonomy ids to counts")
        snapshot = dict(self.min_taxonomy_hits)
        for tax, hits in snapshot.items():
            _require_taxonomy_id(tax)
            _require_count(f"min_taxonomy_hits[{tax}]", hits)
        # Immutable snapshot: mutating the caller's dict later cannot change the gate result.
        object.__setattr__(self, "min_taxonomy_hits", MappingProxyType(snapshot))

    @classmethod
    def from_json(cls, raw: Any) -> RegressionFloor:
        if not isinstance(raw, dict) or set(raw) != _FLOOR_KEYS:
            raise ValueError(
                "regression_floor must be an object with exactly: max_fp, min_taxonomy_hits, min_tp"
            )
        return cls(raw["min_tp"], raw["max_fp"], raw["min_taxonomy_hits"])

    def failures(self, tp: int, fp: int, breakdown: dict[str, TaxonomyMetrics]) -> list[str]:
        out: list[str] = []
        if tp < self.min_tp:
            out.append(f"TP {tp} < floor {self.min_tp}")
        if fp > self.max_fp:
            out.append(f"FP {fp} > ceiling {self.max_fp}")
        for tax, need in sorted(self.min_taxonomy_hits.items()):
            got = breakdown[tax].detected_hits if tax in breakdown else 0
            if got < need:
                out.append(f"{tax} labelled hits {got} < floor {need}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_tp": self.min_tp,
            "max_fp": self.max_fp,
            "min_taxonomy_hits": dict(sorted(self.min_taxonomy_hits.items())),
        }


def _check_scoring_options(
    split: Any,
    evidence_note: Any,
    go3_applicable: Any,
    regression_floor: Any,
    go3_blocked_reason: Any = "",
) -> None:
    if not isinstance(go3_blocked_reason, str):
        raise ValueError("go3_blocked_reason must be a string.")
    if not isinstance(split, str):
        raise ValueError(f"Benchmark suite field 'split' must be a string, got {split!r}")
    if split in _NON_GO3_SPLITS and go3_applicable is not False:
        raise ValueError(f"Split {split!r} is never GO #3 evidence; declare go3_applicable=false.")
    if not isinstance(evidence_note, str):
        raise ValueError("Benchmark suite field 'evidence_note' must be a string.")
    if not isinstance(go3_applicable, bool):
        raise ValueError("Benchmark suite field 'go3_applicable' must be a boolean.")
    if regression_floor is not None and not isinstance(regression_floor, RegressionFloor):
        raise ValueError("regression_floor must be a RegressionFloor or None.")
    if not go3_applicable and regression_floor is None:
        raise ValueError("Suites with go3_applicable=false must declare a regression_floor.")


def suite_scoring_options(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the suite-level gate fields shared by local suites and external manifests.

    ``go3_applicable`` defaults to true. A suite that sets it to false (curated, post-hoc) must declare
    a ``regression_floor``; its CLI exit status then follows the floor instead of GO #3.

    ``blind_for_l1_versions`` (optional) lists the L1 versions for which the suite is still blind evidence.
    When the running ``L1_VERSION`` is not listed, GO #3 is blocked (N/A) because the suite was used to
    develop a later auditor; the exit status then follows the floor if one is declared, otherwise it fails.
    """
    raw_floor = data.get("regression_floor")
    options = {
        "evidence_note": data.get("evidence_note", ""),
        "go3_applicable": data.get("go3_applicable", True),
        "regression_floor": None if raw_floor is None else RegressionFloor.from_json(raw_floor),
        "go3_blocked_reason": _version_block_reason(data.get("blind_for_l1_versions")),
    }
    _check_scoring_options(data.get("split", "unknown"), **options)
    return options


def _blind_for_versions(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or not all(isinstance(v, str) and v.strip() for v in raw):
        raise ValueError("Benchmark suite field 'blind_for_l1_versions' must be a non-empty list of strings.")
    return raw


class BlindRunRefused(ValueError):
    """L1 was not run: the suite awaits its single pre-registered blind run (SPEC-026)."""


def _records_current_run(data: dict[str, Any]) -> bool:
    record = data.get("recorded_first_run")
    auditor = data.get("static_auditor")
    run_at = record.get("run_at") if isinstance(record, dict) else None
    return (
        isinstance(run_at, str)
        and bool(run_at.strip())
        and isinstance(auditor, dict)
        and auditor.get("version") == f"v{L1_VERSION}"
    )


def awaits_blind_run(data: dict[str, Any]) -> bool:
    """Whether ``data`` is blind evidence for the running L1 and records no run by it yet.

    A run is recorded when ``recorded_first_run`` is an object with a non-blank ``run_at`` and
    ``static_auditor.version`` names the running L1. The pre-registration protocol writes ``recorded_first_run`` only
    after the single run, so a suite frozen with its auditor but not yet run still awaits it. Anything else counts as
    not recorded.
    """
    versions = _blind_for_versions(data.get("blind_for_l1_versions"))
    if versions is None or L1_VERSION not in versions:
        return False
    return not _records_current_run(data)


AUTOMATION_ENV_VARS = ("CUPEL_AUTOMATION", "CI")


def _automation_marker() -> str | None:
    """The first automation variable set to any non-blank value, ``"0"`` and ``"false"`` included (GitHub Actions
    always sets ``CI``)."""
    return next((name for name in AUTOMATION_ENV_VARS if os.environ.get(name, "").strip()), None)


def _original_stdin_is_a_terminal() -> bool:
    """Whether the standard input this process started with (``sys.__stdin__``) is a terminal.

    ``mock.patch("sys.stdin", ...)`` does not touch it. On Windows it must be a console (``_WindowsConsoleIO``):
    ``NUL`` reports ``isatty()`` too, and with ``PYTHONLEGACYWINDOWSSTDIO`` a console is opened as a plain file. An
    unverifiable stream counts as no terminal.
    """
    stdin = sys.__stdin__
    if stdin is None:
        return False
    if os.name == "nt":
        console_io = getattr(io, "_WindowsConsoleIO", None)
        raw = getattr(getattr(stdin, "buffer", None), "raw", None)
        return console_io is not None and isinstance(raw, console_io)
    try:
        fd = stdin.fileno()
        return type(fd) is int and os.isatty(fd)
    except (OSError, ValueError, AttributeError, TypeError):
        return False


def _posix_terminal_answer(prompt: str) -> str | None:
    try:
        fd = os.open("/dev/tty", os.O_RDWR | getattr(os, "O_NOCTTY", 0))
    except OSError:  # no controlling terminal: CI, setsid children, daemons
        return None
    with io.TextIOWrapper(
        io.FileIO(fd, "r+"), encoding="utf-8", errors="replace", line_buffering=True
    ) as tty:
        tty.write(prompt)
        tty.flush()
        return tty.readline()


def _windows_terminal_answer(prompt: str) -> str | None:
    try:
        conin = open("CONIN$", encoding="utf-8", errors="replace")  # noqa: SIM115 - closed below
    except OSError:  # no console attached: detached children, services
        return None
    with conin:
        try:
            with open("CONOUT$", "w", encoding="utf-8", errors="replace") as conout:
                conout.write(prompt)
                conout.flush()
        except OSError:
            return None
        return conin.readline()


def _terminal_answer(prompt: str) -> str | None:
    """The line typed at this process's terminal after ``prompt``, or None when it has none.

    Two conditions, both on the process rather than on Python objects a test can replace: the standard input it
    started with is a terminal (so a run with stdin from a pipe, a file or ``DEVNULL`` is refused), and the answer is
    read from the terminal device itself (``/dev/tty`` on POSIX, ``CONIN$`` on Windows, as ``getpass`` does), never
    from ``sys.stdin``. Tests replace this function, and only ``tests/test_blind_run_guard.py`` may
    (``tests/suite_policy.py`` enforces it).
    """
    if not _original_stdin_is_a_terminal():
        return None
    return _windows_terminal_answer(prompt) if os.name == "nt" else _posix_terminal_answer(prompt)


def _confirm_by_hand(suite_name: str) -> None:
    """Require the suite name typed at this process's terminal.

    An environment can lose a marker (a child started with a clean environment has no ``CI``), so the absence of
    automation never authorizes a blind run; interactive input at the terminal is the positive condition. A process
    whose standard input is not a terminal, or that has none (CI, the guarded test runner's child, a child started
    with ``start_new_session=True`` or ``DETACHED_PROCESS``), is refused without a prompt. A child that shares a
    person's terminal and its standard input is asked there and waits for them. This shows interactive input, not who
    typed it: a program driving a pseudo-terminal or injecting console input can answer, which is deliberate evasion
    (out of scope).
    """
    prompt = f"Type the suite name to spend the single blind run of {suite_name!r} under L1 {L1_VERSION}: "
    typed = _terminal_answer(prompt)
    if typed is None:
        raise BlindRunRefused(
            f"the blind run of suite {suite_name!r} needs a person at a terminal: this process's standard input is "
            f"not one, or the terminal cannot be opened (on Windows: a console, without PYTHONLEGACYWINDOWSSTDIO; "
            f"Git Bash's mintty is not a console); L1 was not run"
        )
    if typed.rstrip("\r\n") != suite_name:
        raise BlindRunRefused(f"the typed name does not match suite {suite_name!r}; L1 was not run")


def _announce_blind_run(suite_name: str) -> None:
    print(
        f"Blind run of suite {suite_name!r} under L1 {L1_VERSION}: explicitly confirmed with --blind-run and the "
        f"typed name; L1 runs now. From here the suite counts as measured even if this run fails or is interrupted: "
        f"do not retry it as untouched. CUPEL verifies neither the pre-registration nor that this is the only run: "
        f"check both, then record recorded_first_run and static_auditor in the suite and add it to recorded_in in "
        f"corpus/l1-versions.json.",
        file=sys.stderr,
        flush=True,
    )


def check_blind_run(data: dict[str, Any], *, suite_name: object, blind_run: str | None) -> None:
    """Refuse to run L1 on a suite that awaits its blind run, unless a person confirms that run.

    ``blind_run`` must name the suite, and then the name must be typed at the process's terminal (``_confirm_by_hand``).
    This is a confirmation for the one pre-registered run, not authentication. Passing ``blind_run`` for a suite
    that does not await a blind run is refused too, so scripts cannot pass it by habit. With any of
    ``AUTOMATION_ENV_VARS`` set (CI, the guarded test runner, the local quality gate) every confirmation is refused
    before any prompt. A suite that awaits its run must have a usable name (a non-blank string without surrounding
    spaces) to be confirmed at all. An accepted confirmation is announced on stderr before any side effect.
    """
    if blind_run is not None and not isinstance(blind_run, str):
        raise TypeError("blind_run must be the suite name (str) or None.")
    marker = _automation_marker()
    if blind_run is not None and marker is not None:
        raise BlindRunRefused(
            f"--blind-run is refused under automation ({marker} is set): a blind run is a deliberate, "
            f"pre-registered measurement run by hand, never by CI, the test runner or the quality gate"
        )
    if not awaits_blind_run(data):
        if blind_run is not None:
            raise BlindRunRefused(
                f"suite {suite_name!r} does not await a blind run under L1 {L1_VERSION}; drop --blind-run"
            )
        return
    if not isinstance(suite_name, str) or not suite_name or suite_name.strip() != suite_name:
        raise BlindRunRefused(
            f"suite awaits its single pre-registered blind run for L1 {L1_VERSION}, but its suite_name "
            f"{suite_name!r} is not a non-blank string without surrounding whitespace, so it cannot be confirmed; "
            f"L1 was not run"
        )
    if blind_run != suite_name:
        got = "" if blind_run is None else f" Got --blind-run {blind_run!r}."
        raise BlindRunRefused(
            f"suite {suite_name!r} awaits its single pre-registered blind run for L1 {L1_VERSION}, so L1 was not "
            f"run. Only that run may pass --blind-run {suite_name} (library: blind_run={suite_name!r}).{got}"
        )
    _confirm_by_hand(suite_name)
    _announce_blind_run(suite_name)


def _version_block_reason(raw: Any) -> str:
    versions = _blind_for_versions(raw)
    if versions is None or L1_VERSION in versions:
        return ""
    return (
        f"suite is blind evidence only for L1 {', '.join(versions)}; it was used to develop a later auditor, "
        f"so it is not evidence for L1 {L1_VERSION}"
    )


@dataclass(slots=True)
class CaseEvaluation:
    case_id: str
    name: str
    origin: str
    expected: str
    predicted: str
    outcome: str  # TP, FP, FN, TN
    expected_taxonomies: list[str]
    detected_taxonomies: list[str]
    detected_rules: list[str]
    taxonomy_match: bool
    control_for: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConfusionMetrics:
    suite_name: str
    split: str
    min_severity: str
    tp: int
    fp: int
    fn: int
    tn: int
    taxonomy_hits: int
    taxonomy_total: int
    cases: list[CaseEvaluation] = field(default_factory=list)
    taxonomy_breakdown: dict[str, TaxonomyMetrics] = field(default_factory=dict)
    evidence_note: str = ""
    go3_applicable: bool = True
    regression_floor: RegressionFloor | None = None
    go3_blocked_reason: str = ""

    def __post_init__(self) -> None:
        # Public result boundary: direct construction must honour the same gate invariants as scoring.
        _check_scoring_options(
            self.split,
            self.evidence_note,
            self.go3_applicable,
            self.regression_floor,
            self.go3_blocked_reason,
        )

    @property
    def regression_floor_failures(self) -> list[str]:
        if self.regression_floor is None:
            return []
        return self.regression_floor.failures(self.tp, self.fp, self.taxonomy_breakdown)

    @property
    def gate_passed(self) -> bool:
        """CLI exit gate: the regression floor (if any) AND GO #3 when it applies to this split."""
        if self.regression_floor_failures:
            return False
        go3 = self.passes_go_criterion_3
        if go3 is not None:
            return go3
        return self.regression_floor is not None

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def precision_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.tp, self.tp + self.fn)

    @property
    def fpr(self) -> float:
        denom = self.fp + self.tn
        return self.fp / denom if denom > 0 else 0.0

    @property
    def fpr_ci95(self) -> tuple[float, float]:
        return wilson_ci(self.fp, self.fp + self.tn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0

    @property
    def youden_j(self) -> float:
        """OWASP-style net score: Recall - FPR."""
        return self.recall - self.fpr

    @property
    def taxonomy_recall(self) -> float:
        return self.taxonomy_hits / self.taxonomy_total if self.taxonomy_total > 0 else 0.0

    @property
    def passes_go_criterion_3(self) -> bool | None:
        """GO #3 gate: Recall >= 80% and False Positive Rate <= 5%.

        ``None`` when GO #3 does not apply to this split (curated / post-hoc suites), so no public
        surface can report an affirmative GO #3 result for them.
        """
        if not self.go3_applicable or self.split in _NON_GO3_SPLITS or self.go3_blocked_reason:
            return None
        return self.recall >= 0.80 and self.fpr <= 0.05

    def to_dict(self) -> dict[str, Any]:
        p_lo, p_hi = self.precision_ci95
        r_lo, r_hi = self.recall_ci95
        f_lo, f_hi = self.fpr_ci95
        floor_failures = self.regression_floor_failures
        floor_payload = (
            None
            if self.regression_floor is None
            else {**self.regression_floor.to_dict(), "passed": not floor_failures, "failures": floor_failures}
        )
        return {
            "suite_name": self.suite_name,
            "split": self.split,
            "min_severity": self.min_severity,
            "evidence_note": self.evidence_note,
            "confusion_matrix": {
                "TP": self.tp,
                "FP": self.fp,
                "FN": self.fn,
                "TN": self.tn,
            },
            "metrics": {
                "precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "fpr": round(self.fpr, 4),
                "f1": round(self.f1, 4),
                "youden_j": round(self.youden_j, 4),
                "taxonomy_recall": round(self.taxonomy_recall, 4),
                "taxonomy_hits": f"{self.taxonomy_hits}/{self.taxonomy_total}",
                "go3_applicable": self.passes_go_criterion_3 is not None,
                "go3_blocked_reason": self.go3_blocked_reason,
                "l1_version": L1_VERSION,
                "passes_go_criterion_3": self.passes_go_criterion_3,
                "gate_passed": self.gate_passed,
            },
            "regression_floor": floor_payload,
            "confidence_intervals_95": {
                "precision": [round(p_lo, 4), round(p_hi, 4)],
                "recall": [round(r_lo, 4), round(r_hi, 4)],
                "fpr": [round(f_lo, 4), round(f_hi, 4)],
            },
            "taxonomy_breakdown": {k: v.to_dict() for k, v in self.taxonomy_breakdown.items()},
            "cases": [c.to_dict() for c in self.cases],
        }


def _taxonomy_metrics(tax: str, case_evals: list[CaseEvaluation], safe_total: int) -> TaxonomyMetrics:
    expected_cases = detected_hits = false_alarms = 0
    targeted_controls = targeted_false_alarms = off_label = 0
    for c in case_evals:
        detected = int(tax in c.detected_taxonomies)
        if tax in c.expected_taxonomies:
            expected_cases += 1
            detected_hits += detected
        elif c.expected == "VULN":
            off_label += detected
        else:
            false_alarms += detected
            if tax in c.control_for:
                targeted_controls += 1
                targeted_false_alarms += detected
    return TaxonomyMetrics(
        taxonomy=tax,
        expected_cases=expected_cases,
        detected_hits=detected_hits,
        false_alarms_on_safe=false_alarms,
        safe_total=safe_total,
        targeted_false_alarms=targeted_false_alarms,
        targeted_controls=targeted_controls,
        off_label_on_vuln=off_label,
    )


def _build_taxonomy_breakdown(
    case_evals: list[CaseEvaluation],
    safe_total: int,
) -> dict[str, TaxonomyMetrics]:
    all_tax: set[str] = set()
    for c in case_evals:
        all_tax.update(c.expected_taxonomies)
        all_tax.update(c.detected_taxonomies)
        all_tax.update(c.control_for)
    return {tax: _taxonomy_metrics(tax, case_evals, safe_total) for tax in sorted(all_tax)}


def _parse_taxonomy_list(item: dict[str, Any], key: str, cid: str) -> list[str]:
    raw = item.get(key, [])
    if not isinstance(raw, list):
        raise ValueError(f"Invalid {key!r} in case {cid!r}: must be a list")
    parsed: list[str] = []
    for t in raw:
        try:
            parsed.append(_require_taxonomy_id(t))
        except ValueError as exc:
            raise ValueError(f"{exc} in {key!r} of case {cid!r}") from None
    return list(dict.fromkeys(parsed))


def _parse_case_labels(item: dict[str, Any], cid: str, expected: str) -> tuple[list[str], list[str]]:
    """Validate and deduplicate ``expected_taxonomies`` and ``control_for`` for one case."""
    expected_tax = _parse_taxonomy_list(item, "expected_taxonomies", cid)
    control_for = _parse_taxonomy_list(item, "control_for", cid)
    if expected == "SAFE" and expected_tax:
        raise ValueError(f"SAFE case {cid!r} must not declare expected_taxonomies")
    if expected == "VULN" and control_for:
        raise ValueError(f"VULN case {cid!r} must not declare control_for")
    return expected_tax, control_for


def score_case_reports(
    suite_name: str,
    split: str,
    evaluated_items: list[tuple[dict[str, Any], AuditReport]],
    *,
    min_severity: Severity = Severity.MEDIUM,
    evidence_note: str = "",
    go3_applicable: bool = True,
    regression_floor: RegressionFloor | None = None,
    go3_blocked_reason: str = "",
) -> ConfusionMetrics:
    """Compute Confusion Matrix, Wilson 95% CIs, and per-taxonomy breakdown."""
    _check_scoring_options(split, evidence_note, go3_applicable, regression_floor, go3_blocked_reason)
    tp = fp = fn = tn = 0
    tax_hits = tax_total = 0
    case_evals: list[CaseEvaluation] = []

    for item, rep in evaluated_items:
        if not isinstance(item, dict):
            raise ValueError("Benchmark case entry must be a dict.")
        cid = item.get("id")
        name = item.get("name")
        expected_raw = item.get("expected")
        if not isinstance(cid, str) or not isinstance(name, str) or not isinstance(expected_raw, str):
            raise ValueError(
                f"Case entry missing required string fields ('id', 'name', 'expected'): {item!r}"
            )
        origin = item.get("origin") or (
            f"{item['repo']}:{item['path']}" if "repo" in item and "path" in item else ""
        )
        expected = expected_raw.upper()
        expected_tax, control_for = _parse_case_labels(item, cid, expected)

        if rep.parse_error:
            raise RuntimeError(f"Parse error while benchmarking case {cid}: {rep.parse_error}")

        triggered = [f for f in rep.findings if f.severity.rank >= min_severity.rank]
        predicted = "VULN" if triggered else "SAFE"
        det_tax_set = {f.taxonomy for f in triggered}
        det_tax = sorted(det_tax_set)
        det_rules = sorted({f.rule_id for f in triggered})

        if expected == "VULN" and predicted == "VULN":
            outcome = "TP"
            tp += 1
        elif expected == "SAFE" and predicted == "VULN":
            outcome = "FP"
            fp += 1
        elif expected == "VULN" and predicted == "SAFE":
            outcome = "FN"
            fn += 1
        elif expected == "SAFE" and predicted == "SAFE":
            outcome = "TN"
            tn += 1
        else:
            raise ValueError(f"Invalid expected label {expected!r} in case {cid}")

        if expected_tax:
            hits_here = sum(1 for t in expected_tax if t in det_tax_set)
            tax_hits += hits_here
            tax_total += len(expected_tax)
            tax_match = hits_here == len(expected_tax)
        else:
            tax_match = predicted == "SAFE"

        case_evals.append(
            CaseEvaluation(
                case_id=cid,
                name=name,
                origin=origin,
                expected=expected,
                predicted=predicted,
                outcome=outcome,
                expected_taxonomies=expected_tax,
                detected_taxonomies=det_tax,
                detected_rules=det_rules,
                taxonomy_match=tax_match,
                control_for=control_for,
            )
        )

    return ConfusionMetrics(
        suite_name=suite_name,
        split=split,
        min_severity=min_severity.value,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        taxonomy_hits=tax_hits,
        taxonomy_total=tax_total,
        cases=case_evals,
        taxonomy_breakdown=_build_taxonomy_breakdown(case_evals, safe_total=fp + tn),
        evidence_note=evidence_note,
        go3_applicable=go3_applicable,
        regression_floor=regression_floor,
        go3_blocked_reason=go3_blocked_reason,
    )


def evaluate_benchmark(
    suite_path: str | Path,
    *,
    min_severity: Severity = Severity.MEDIUM,
    blind_run: str | None = None,
) -> ConfusionMetrics:
    p = Path(suite_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark suite must be a JSON object with a 'cases' list.")
    suite_name = data.get("suite_name", p.stem)
    split = data.get("split", "unknown")
    options = suite_scoring_options(data)
    check_blind_run(data, suite_name=suite_name, blind_run=blind_run)
    base_dir = p.parent.resolve()

    evaluated: list[tuple[dict[str, Any], AuditReport]] = []
    for idx, item in enumerate(data["cases"]):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError(f"Benchmark case #{idx} must be a dict with string 'id'.")
        cid = item["id"]
        if "source" in item:
            if not isinstance(item["source"], str):
                raise ValueError(f"Case {cid} field 'source' must be a string.")
            rep = audit_source(item["source"], target=f"{cid}.py", target_id=cid)
        elif "file" in item:
            rel = item["file"]
            if not isinstance(rel, str) or not rel:
                raise ValueError(f"Case {cid} field 'file' must be a non-empty string.")
            target_file = (base_dir / rel).resolve()
            if not target_file.is_relative_to(base_dir) or target_file == base_dir:
                raise ValueError(f"Case {cid} file path escapes suite directory: {rel!r}")
            rep = audit_file(target_file, target_id=cid)
        else:
            raise ValueError(f"Case {cid} must define either 'source' or 'file'.")
        evaluated.append((item, rep))

    return score_case_reports(suite_name, split, evaluated, min_severity=min_severity, **options)
