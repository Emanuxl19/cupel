"""Data models for CUPEL audit findings and reports."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 4,
    Severity.HIGH: 3,
    Severity.MEDIUM: 2,
    Severity.LOW: 1,
    Severity.INFO: 0,
}


@dataclass(slots=True)
class Finding:
    rule_id: str
    taxonomy: str
    severity: Severity
    line: int
    function: str | None
    message: str
    evidence: str = ""
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass(slots=True)
class AuditReport:
    target: str
    target_id: str | None = None
    ecosystem: str | None = None
    language: str = "python"
    parse_error: str | None = None
    findings: list[Finding] = field(default_factory=list)

    @property
    def actionable_findings(self) -> list[Finding]:
        """Findings of severity MEDIUM or higher (excludes LOW/INFO)."""
        return [f for f in self.findings if f.severity.rank >= Severity.MEDIUM.rank]

    @property
    def high_or_critical(self) -> list[Finding]:
        return [f for f in self.findings if f.severity.rank >= Severity.HIGH.rank]

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: f.severity.rank).severity

    def to_dict(self) -> dict[str, Any]:
        counts_by_sev = Counter(f.severity for f in self.findings)
        return {
            "target": self.target,
            "target_id": self.target_id,
            "ecosystem": self.ecosystem,
            "language": self.language,
            "parse_error": self.parse_error,
            "max_severity": self.max_severity.value if self.max_severity else None,
            "counts": {sev.value: counts_by_sev.get(sev, 0) for sev in Severity},
            "findings": [f.to_dict() for f in self.findings],
        }
