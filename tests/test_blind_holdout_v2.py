"""Tests for P1.4: independent blind holdout v2 (fixtures authored without detector access).

The holdout is not a quality gate: its single recorded run failed GO #3. These tests pin the frozen case list and the
published authoring artifacts, and replay the recorded first-run results only against the auditor revision they were
recorded on.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from cupel.metrics import evaluate_benchmark
from cupel.models import Severity
from cupel.static_audit import audit_source

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_V2_PATH = REPO_ROOT / "corpus" / "blind-holdout-v2.json"
AUTHORING_DIR = REPO_ROOT / "corpus" / "blind-holdout-v2-authoring"
STATIC_AUDIT_PATH = REPO_ROOT / "src" / "cupel" / "static_audit.py"

FROZEN_CASES_SHA256 = "cc19d1041a2bf4cc47c1b50929949f506d92a06d3b13e8c3562c974e5e37bfac"
STATIC_AUDIT_V03_SHA256_LF = "33a72a555b099efd03d229e316ca1647d77ed90d5033982e64161d0d7985e505"
RECORDED = {Severity.MEDIUM: (19, 0, 71, 54), Severity.HIGH: (16, 0, 74, 54)}
FAMILIES = ("C01", "C02", "C06", "C07", "C08", "C09", "C10", "C12", "C13")
A2_ORIGIN = "BH2/batch-A2"


def _load() -> dict:
    return json.loads(HOLDOUT_V2_PATH.read_text(encoding="utf-8"))


def _auditor_is_pinned_v03() -> bool:
    live = STATIC_AUDIT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
    return hashlib.sha256(live).hexdigest() == STATIC_AUDIT_V03_SHA256_LF


_SKIP_REASON = (
    "static_audit.py differs from v0.3 (git blob 03ac9c0), the auditor holdout v2 was recorded on; report live "
    "results with the CLI and measure any new auditor on a holdout newer than v2."
)


class TestBlindHoldoutV2Frozen(unittest.TestCase):
    def test_frozen_case_list_schema_and_provenance(self) -> None:
        data = _load()
        self.assertEqual(data["split"], "independent_blind_holdout_v2")
        self.assertIs(data["go3_applicable"], True)
        canonical = json.dumps(data["cases"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(canonical).hexdigest(), FROZEN_CASES_SHA256, "Frozen holdout v2 cases were edited"
        )
        self.assertEqual(data["frozen_cases_sha256"], FROZEN_CASES_SHA256)
        self.assertEqual(data["frozen_at_utc"], "2026-12-03T14:01:26Z")
        self.assertEqual(data["static_auditor"]["sha256_lf_normalised"], STATIC_AUDIT_V03_SHA256_LF)
        self.assertEqual(data["label_review"]["counts"], {"keep": 144, "relabel": 0, "exclude": 0})
        self.assertEqual(data["excluded_cases"], [])
        self.assertTrue(data["provenance"]["omissions"], "The author's initial refusal must stay disclosed")
        self.assertIn(
            "5/70", data["evidence_note"], "The brief-only sensitivity must travel with the CLI evidence note"
        )

        counts = Counter((c["family"], c["expected"]) for c in data["cases"])
        for fam in FAMILIES:
            self.assertEqual((counts[(fam, "VULN")], counts[(fam, "SAFE")]), (10, 6), fam)
        ids = [c["id"] for c in data["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        for c in data["cases"]:
            if c["expected"] == "SAFE":
                self.assertEqual(c["expected_taxonomies"], [])
                self.assertEqual(c["control_for"], [c["family"]])
            else:
                self.assertEqual(c["expected_taxonomies"][0], c["family"])
        a2 = {c["id"] for c in data["cases"] if c["origin"] == A2_ORIGIN}
        expected_a2 = {f"BH2-A-{fam}-V{i:02d}" for fam in ("C01", "C02") for i in range(1, 11)}
        self.assertEqual(a2, expected_a2, "Batch A2 must be exactly the re-prompted C01/C02 VULN fixtures")

    def test_published_authoring_artifacts_match_recorded_hashes(self) -> None:
        prov = _load()["provenance"]
        brief = (AUTHORING_DIR / "taxonomy_brief.md").read_bytes()
        self.assertEqual(hashlib.sha256(brief).hexdigest(), prov["taxonomy_brief_sha256"])
        self.assertEqual(set(prov["prompt_sha256"]), {"A", "A2", "B", "C"})
        for batch, digest in prov["prompt_sha256"].items():
            with self.subTest(batch=batch):
                data = (AUTHORING_DIR / f"prompt_{batch}.md").read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
        self.assertTrue((AUTHORING_DIR / "label_review_prompt.md").is_file())
        self.assertTrue((AUTHORING_DIR / "label_review_summary.md").is_file())

    def test_replay_against_the_pinned_auditor(self) -> None:
        if not _auditor_is_pinned_v03():
            self.skipTest(_SKIP_REASON)
        recorded = _load()["recorded_first_run"]
        for sev, matrix in RECORDED.items():
            with self.subTest(severity=sev.value):
                m = evaluate_benchmark(HOLDOUT_V2_PATH, min_severity=sev)
                self.assertEqual((m.tp, m.fp, m.fn, m.tn), matrix)
                rec = recorded[sev.value]
                self.assertEqual((rec["TP"], rec["FP"], rec["FN"], rec["TN"]), matrix)
                self.assertEqual(rec["recall"], round(m.recall, 4))
                self.assertIs(m.passes_go_criterion_3, False)
                self.assertIs(rec["passes_go_criterion_3"], False)
                self.assertFalse(m.gate_passed)
                if sev is Severity.MEDIUM:
                    per_tax = {
                        t: f"{tm.detected_hits}/{tm.expected_cases}" for t, tm in m.taxonomy_breakdown.items()
                    }
                    self.assertEqual(per_tax, recorded["per_taxonomy_recall_medium"])

    def test_replay_brief_only_versus_reprompted_batch(self) -> None:
        if not _auditor_is_pinned_v03():
            self.skipTest(_SKIP_REASON)
        data = _load()
        hits = Counter()
        totals = Counter()
        for c in data["cases"]:
            if c["expected"] != "VULN":
                continue
            group = "A2" if c["origin"] == A2_ORIGIN else "brief_only"
            rep = audit_source(c["source"], target=f"{c['id']}.py")
            totals[group] += 1
            hits[group] += any(f.severity.rank >= Severity.MEDIUM.rank for f in rep.findings)
        self.assertEqual((hits["A2"], totals["A2"]), (14, 20))
        self.assertEqual((hits["brief_only"], totals["brief_only"]), (5, 70))
        by_batch = data["recorded_first_run"]["medium_by_batch"]
        self.assertEqual(sorted(by_batch.values()), ["14/20", "5/70"])

    def test_replay_name_gate_counterfactual(self) -> None:
        if not _auditor_is_pinned_v03():
            self.skipTest(_SKIP_REASON)
        data = _load()
        recorded = data["recorded_first_run"]["name_gate_counterfactual_medium"]
        tp = fp = 0
        with patch("cupel.static_audit._has_name_hint", return_value=True):
            for c in data["cases"]:
                rep = audit_source(c["source"], target=f"{c['id']}.py")
                hit = any(f.severity.rank >= Severity.MEDIUM.rank for f in rep.findings)
                if c["expected"] == "VULN":
                    tp += hit
                else:
                    fp += hit
        self.assertEqual((tp, fp), (recorded["TP"], recorded["FP"]))
        self.assertEqual((tp, fp), (27, 3))


if __name__ == "__main__":
    unittest.main()
