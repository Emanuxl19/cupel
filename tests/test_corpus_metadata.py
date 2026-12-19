"""Metadata checks for corpus suites, including suites that await their blind run.

SPEC-026 R4: a test module that names a suite awaiting its blind run must not reference any L1 runner. These checks
read the JSON only, so they live here, apart from the modules that run L1 on other suites.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "corpus"
_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")


def _load(name: str) -> dict:
    return json.loads((CORPUS / name).read_text(encoding="utf-8"))


class TestSuiteVersionBinding(unittest.TestCase):
    def test_repo_suites_are_bound(self) -> None:
        expected = {
            "holdout-v0.json": ["0.2"],
            "exploit-corpus-v1-blind.json": ["0.3"],
            "blind-holdout-v2.json": ["0.3"],
            "blind-holdout-v3.json": ["0.4"],
            "external-holdout-manifest-v0.json": ["0.2"],
            "external-holdout-manifest-v1.json": ["0.3", "0.4"],
        }
        for name, versions in expected.items():
            with self.subTest(suite=name):
                self.assertEqual(_load(name)["blind_for_l1_versions"], versions)


class TestExternalHoldoutV1Integrity(unittest.TestCase):
    def test_external_holdout_manifest_v1_has_zero_overlap_with_v0_and_manifest_v0(self) -> None:
        m0 = _load("manifest-v0.json")
        ext0 = _load("external-holdout-manifest-v0.json")
        ext1 = _load("external-holdout-manifest-v1.json")

        self.assertEqual(ext1["split"], "external_realworld_holdout_v1")
        cases = ext1["cases"]
        self.assertEqual(len(cases), 20)

        prior_repos = {e["repo"].lower() for e in m0["evaluators"]} | {
            c["repo"].lower() for c in ext0["cases"]
        }
        ext1_repos = {c["repo"].lower() for c in cases}
        self.assertEqual(
            prior_repos & ext1_repos,
            set(),
            f"External holdout v1 MUST have zero repo overlap with prior manifests: {prior_repos & ext1_repos}",
        )
        self.assertGreaterEqual(len(ext1_repos), 6)

        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(1 for c in cases if c["expected"] == "VULN"), 10)
        self.assertEqual(sum(1 for c in cases if c["expected"] == "SAFE"), 10)

        seen_vuln_tax: set[str] = set()
        for c in cases:
            self.assertRegex(c["ref"], _HEX40_RE, f"Case {c['id']} must pin a 40-char commit SHA")
            self.assertTrue(c["path"].endswith(".py"))
            self.assertTrue(c["rationale"].strip())
            if c["expected"] == "VULN":
                self.assertGreaterEqual(len(c["expected_taxonomies"]), 1)
                seen_vuln_tax.update(c["expected_taxonomies"])
            else:
                self.assertEqual(c["expected_taxonomies"], [])
        self.assertTrue({"C01", "C02", "C07"}.issubset(seen_vuln_tax))


if __name__ == "__main__":
    unittest.main()
