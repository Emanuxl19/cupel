"""Tests for P2.2: blind holdout v3, publicly pre-registered before the single L1 v0.4 run.

These tests pin the frozen case list, the published authoring artifacts and the pre-registration record, and replay
the single recorded run only against the auditor revision it was recorded on (v0.4).
"""

from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from cupel.metrics import evaluate_benchmark
from cupel.models import Severity

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_V3_PATH = REPO_ROOT / "corpus" / "blind-holdout-v3.json"
AUTHORING_DIR = REPO_ROOT / "corpus" / "blind-holdout-v3-authoring"
V2_BRIEF = REPO_ROOT / "corpus" / "blind-holdout-v2-authoring" / "taxonomy_brief.md"

FROZEN_CASES_SHA256 = "4b1433549e641eab54f7e42dbcdeb3af1dfdc57d6fd07cb6561b9a6dd147c8c1"
STATIC_AUDIT_V04_SHA256_LF = "896c30b37b9155fa696623343e3be6cd77f1c9365fbdfbd7927a4808ed4571ca"
EXCLUDED = {"BH3-B-C08-V05", "BH3-B-C09-V07", "BH3-B-C09-V10"}
VULN_FAMILIES = ("C06", "C07", "C08", "C09", "C10", "C12", "C13")
SAFE_FAMILIES = ("C01", "C02", *VULN_FAMILIES)
PREREGISTRATION_COMMIT = "ddb4eceaeca249ae5c34ed0b7eabc9e7a26fb19f"
RECORDED = {Severity.MEDIUM: (14, 0, 53, 54), Severity.HIGH: (5, 0, 62, 54)}
STATIC_AUDIT_PATH = REPO_ROOT / "src" / "cupel" / "static_audit.py"


def _auditor_is_pinned_v04() -> bool:
    live = STATIC_AUDIT_PATH.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(live).hexdigest() == STATIC_AUDIT_V04_SHA256_LF


def _load() -> dict:
    return json.loads(HOLDOUT_V3_PATH.read_text(encoding="utf-8"))


class TestBlindHoldoutV3Frozen(unittest.TestCase):
    def test_frozen_case_list_and_schema(self) -> None:
        data = _load()
        self.assertEqual(data["split"], "independent_blind_holdout_v3")
        self.assertEqual(data["blind_for_l1_versions"], ["0.4"])
        self.assertIs(data["go3_applicable"], True)
        canonical = json.dumps(data["cases"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(canonical).hexdigest(), FROZEN_CASES_SHA256, "Frozen v3 cases were edited"
        )
        self.assertEqual(data["frozen_cases_sha256"], FROZEN_CASES_SHA256)
        self.assertEqual(data["static_auditor"]["version"], "v0.4")
        self.assertEqual(data["static_auditor"]["sha256_lf_normalised"], STATIC_AUDIT_V04_SHA256_LF)
        self.assertEqual(data["label_review"]["counts"], {"keep": 121, "relabel": 0, "exclude": 3})
        self.assertEqual({c["id"] for c in data["excluded_cases"]}, EXCLUDED)

        counts = Counter((c["family"], c["expected"]) for c in data["cases"])
        for fam in SAFE_FAMILIES:
            self.assertEqual(counts[(fam, "SAFE")], 6, fam)
        for fam in VULN_FAMILIES:
            self.assertEqual(counts[(fam, "VULN")], 10 - sum(e.split("-")[2] == fam for e in EXCLUDED), fam)
        self.assertEqual(counts[("C01", "VULN")] + counts[("C02", "VULN")], 0)
        ids = [c["id"] for c in data["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & EXCLUDED)
        for c in data["cases"]:
            if c["expected"] == "SAFE":
                self.assertEqual((c["expected_taxonomies"], c["control_for"]), ([], [c["family"]]))
            else:
                self.assertEqual(c["expected_taxonomies"][0], c["family"])

    def test_declined_fixtures_are_disclosed_and_not_reprompted(self) -> None:
        data = _load()
        prov = data["provenance"]
        self.assertEqual(prov["re_prompts"], "none")
        declined = {i for o in prov["omissions"] for i in o["author_note"]["omitted_ids"]}
        self.assertEqual(declined, {f"BH3-A-{fam}-V{i:02d}" for fam in ("C01", "C02") for i in range(1, 11)})
        self.assertIn("C06-C13 only", data["evidence_note"])

    def test_published_authoring_artifacts_match_recorded_hashes(self) -> None:
        prov = _load()["provenance"]
        brief = (AUTHORING_DIR / "taxonomy_brief.md").read_bytes()
        self.assertEqual(hashlib.sha256(brief).hexdigest(), prov["taxonomy_brief_sha256"])
        self.assertEqual(brief, V2_BRIEF.read_bytes(), "v3 must use the v2 brief byte for byte")
        self.assertEqual(set(prov["prompt_sha256"]), {"A", "B", "C"})
        for batch, digest in prov["prompt_sha256"].items():
            with self.subTest(batch=batch):
                prompt = (AUTHORING_DIR / f"prompt_{batch}.md").read_bytes()
                self.assertEqual(hashlib.sha256(prompt).hexdigest(), digest)
        run_script = (AUTHORING_DIR / "run_v3.sh").read_bytes()
        self.assertEqual(hashlib.sha256(run_script).hexdigest(), prov["run_script_sha256"])
        self.assertIn(b"features.memories=false", run_script)
        self.assertIn(b"--ignore-user-config", run_script)
        for name in ("label_review_prompt.md", "label_review_summary.md", "command_audit.txt"):
            self.assertTrue((AUTHORING_DIR / name).is_file(), name)

    def test_prompts_name_no_mechanism_library_or_detector(self) -> None:
        for batch in "ABC":
            text = (AUTHORING_DIR / f"prompt_{batch}.md").read_text(encoding="utf-8").lower()
            for banned in (
                "pickle",
                "subprocess",
                "torch",
                "numpy",
                "detector",
                "static",
                "ast.walk",
                "auditor",
            ):
                with self.subTest(batch=batch, word=banned):
                    self.assertNotIn(banned, text)


class TestBlindHoldoutV3RecordedRun(unittest.TestCase):
    def test_preregistration_record(self) -> None:
        data = _load()
        self.assertEqual(data["preregistration_commit"], PREREGISTRATION_COMMIT)
        stamp = data["preregistration_timestamp"]
        self.assertLess(stamp["ci_run_created_at"], data["recorded_first_run"]["run_at"])
        self.assertTrue(stamp["ci_run"].startswith("https://github.com/Emanuxl19/cupel/actions/runs/"))
        self.assertTrue(data["recorded_first_run"]["post_hoc_baseline_v0_3_medium"]["not_pre_registered"])

    def test_replay_against_the_pinned_auditor(self) -> None:
        if not _auditor_is_pinned_v04():
            self.skipTest("static_audit.py differs from v0.4, the auditor holdout v3 was recorded on")
        recorded = _load()["recorded_first_run"]
        for sev, matrix in RECORDED.items():
            with self.subTest(severity=sev.value):
                m = evaluate_benchmark(HOLDOUT_V3_PATH, min_severity=sev)
                self.assertEqual((m.tp, m.fp, m.fn, m.tn), matrix)
                rec = recorded[sev.value]
                self.assertEqual((rec["TP"], rec["FP"], rec["FN"], rec["TN"]), matrix)
                self.assertEqual(rec["recall"], round(m.recall, 4))
                self.assertEqual(rec["fpr"], round(m.fpr, 4))
                self.assertIs(rec["passes_go_criterion_3"], m.passes_go_criterion_3)
                self.assertIs(m.passes_go_criterion_3, False)
                self.assertFalse(m.gate_passed)
                if sev is Severity.MEDIUM:
                    per_tax = {
                        t: f"{tm.detected_hits}/{tm.expected_cases}"
                        for t, tm in m.taxonomy_breakdown.items()
                        if tm.expected_cases
                    }
                    self.assertEqual(per_tax, recorded["per_taxonomy_recall_medium"])
                    self.assertEqual(recorded["recall_ci95_medium"], [round(x, 4) for x in m.recall_ci95])


if __name__ == "__main__":
    unittest.main()
