"""Formal evaluation metrics (Confusion Matrix, Precision, Recall, F1, FPR) for CUPEL.

Follows strict measurement discipline: clearly tracks benchmark split
(`regression_adjustment` vs `independent_holdout`), per-case TP/FP/FN/TN,
taxonomy-level recall, and the GO Criterion #3 gate (Recall >= 80%, FPR <= 5%).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cupel.models import AuditReport, Severity
from cupel.static_audit import audit_file, audit_source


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

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def fpr(self) -> float:
        denom = self.fp + self.tn
        return self.fp / denom if denom > 0 else 0.0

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
    def passes_go_criterion_3(self) -> bool:
        """GO #3 gate: Recall >= 80% and False Positive Rate <= 5%."""
        return self.recall >= 0.80 and self.fpr <= 0.05

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "split": self.split,
            "min_severity": self.min_severity,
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
                "passes_go_criterion_3": self.passes_go_criterion_3,
            },
            "cases": [c.to_dict() for c in self.cases],
        }


def score_case_reports(
    suite_name: str,
    split: str,
    evaluated_items: list[tuple[dict[str, Any], AuditReport]],
    *,
    min_severity: Severity = Severity.MEDIUM,
) -> ConfusionMetrics:
    """Compute Confusion Matrix & GO #3 metrics from ``(case_meta, AuditReport)`` pairs."""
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
        raw_tax = item.get("expected_taxonomies", [])
        if not isinstance(raw_tax, list) or not all(isinstance(t, str) for t in raw_tax):
            raise ValueError(f"Invalid 'expected_taxonomies' in case {cid!r}")
        expected_tax = list(raw_tax)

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
    )


def evaluate_benchmark(
    suite_path: str | Path,
    *,
    min_severity: Severity = Severity.MEDIUM,
) -> ConfusionMetrics:
    p = Path(suite_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Benchmark suite must be a JSON object with a 'cases' list.")
    suite_name = data.get("suite_name", p.stem)
    split = data.get("split", "unknown")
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

    return score_case_reports(suite_name, split, evaluated, min_severity=min_severity)
