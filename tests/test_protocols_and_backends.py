"""Tests for P1.1 plugin protocols (cupel.protocols) and modular L3 certifier backends."""

from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

from test_architecture import _parse_imports, _top_internal_deps

from cupel import certifier, pipeline
from cupel.certifiers import (
    BUILTIN_CERTIFICATE_BACKENDS,
    CirclePackingBackend,
    SquarePackingBackend,
    TammesSphereBackend,
    get_certificate_backend,
    list_certificate_backends,
)
from cupel.protocols import (
    CertificateBackend,
    EvaluatorAdapter,
    FindingRule,
    IsolationBackend,
)


class TestProtocolsAndCertificateBackends(unittest.TestCase):
    def test_builtin_registry_is_immutable_and_aligned_with_pipeline(self) -> None:
        ids = list_certificate_backends()
        self.assertEqual(
            ids,
            (
                "exact_cap_set_v1",
                "exact_matmul_tensor_v1",
                "interval_packing_v1",
                "interval_squares_v1",
                "interval_tammes_v1",
            ),
        )
        self.assertEqual(pipeline.SUPPORTED_CERTIFIERS, frozenset(ids))
        self.assertIsNone(get_certificate_backend("nonexistent_certifier_v99"))
        with self.assertRaises(TypeError):
            BUILTIN_CERTIFICATE_BACKENDS["evil"] = CirclePackingBackend()  # type: ignore[index]

    def test_builtin_backends_conform_to_certificate_backend_protocol(self) -> None:
        for backend_id in list_certificate_backends():
            backend = get_certificate_backend(backend_id)
            self.assertIsNotNone(backend)
            assert backend is not None
            self.assertIsInstance(backend, CertificateBackend)
            self.assertEqual(backend.backend_id, backend_id)

        cp = CirclePackingBackend()
        sq = SquarePackingBackend()
        tm = TammesSphereBackend()
        self.assertTrue(cp.requires_zero_tolerance)
        self.assertTrue(cp.supports_repair)
        self.assertEqual(cp.min_items, 1)
        self.assertTrue(sq.requires_zero_tolerance)
        self.assertFalse(sq.supports_repair)
        self.assertEqual(sq.min_items, 1)
        self.assertFalse(tm.requires_zero_tolerance)
        self.assertFalse(tm.supports_repair)
        self.assertEqual(tm.min_items, 2)

    def test_circle_packing_backend_certify_matches_direct_api(self) -> None:
        backend = get_certificate_backend("interval_packing_v1")
        assert backend is not None
        payload = {
            "centers": [[0.25, 0.5], [0.75, 0.5]],
            "radii": [0.25, 0.25000000000000001],
        }
        res = backend.certify(
            "t-cp",
            payload,
            width=Fraction(1),
            height=Fraction(1),
            repair=True,
        )
        direct = certifier.certify_circle_packing(
            "t-cp",
            payload["centers"],
            payload["radii"],
            width=Fraction(1),
            height=Fraction(1),
            repair=True,
        )
        self.assertEqual(res.to_dict(), direct.to_dict())
        with self.assertRaises(ValueError):
            backend.certify("bad", "not-a-dict")
        # Non-bool repair options (e.g. truthy "false") MUST fail closed
        for bad_repair in ("false", "0", 1, None):
            with self.subTest(repair=bad_repair), self.assertRaises(ValueError):
                backend.certify("bad-rep", payload, repair=bad_repair)

    def test_backends_reject_str_bytes_dict_none_and_invalid_norm_tolerance(self) -> None:
        cp = CirclePackingBackend()
        for bad_payload in (
            {"centers": ["00"], "radii": "0"},
            {"centers": [b"\x00\x00"], "radii": b"\x00"},
            {"centers": {"00": 999}, "radii": {"0": 999}},
            {"centers": None, "radii": None},
            {"centers": [123], "radii": [0.1]},
        ):
            with self.subTest(cp=bad_payload), self.assertRaises(ValueError):
                cp.certify("bad-cp", bad_payload)

        sq = SquarePackingBackend()
        for bad_payload in (
            {"centers": {"00": 999}, "sides": {"0": 999}},
            {"centers": ["00"], "sides": "1"},
            {"centers": [123], "sides": [0.1]},
            {"centers": None, "sides": [0.1]},
        ):
            with self.subTest(sq=bad_payload), self.assertRaises(ValueError):
                sq.certify("bad-sq", bad_payload)

        tm = TammesSphereBackend()
        for bad_payload in (
            {"points": ["100", "010"]},
            {"points": [b"\x01\x00\x00", b"\x00\x01\x00"]},
            {"points": 123},
            {"points": [123, 456]},
        ):
            with self.subTest(tm=bad_payload), self.assertRaises(ValueError):
                tm.certify("bad-tm", bad_payload)

        valid_pts = {"points": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]}
        for bad_tol in (float("nan"), float("inf"), 1e-6, Fraction(-1), "1e-6", True):
            with self.subTest(tol=bad_tol), self.assertRaises(ValueError):
                tm.certify("bad-tol", valid_pts, norm_tolerance=bad_tol)
            with self.subTest(direct_tol=bad_tol), self.assertRaises(ValueError):
                certifier.certify_tammes_sphere("bad-tol", valid_pts["points"], norm_tolerance=bad_tol)  # type: ignore[arg-type]

    def test_architecture_parse_imports_resolves_relative_and_nested_cli_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "interval.py"
            sample.write_text(
                "from . import circle_packing\n"
                "from .squares import SquarePackingBackend\n"
                "from .. import cli\n"
                "import cupel.cli.helpers\n",
                encoding="utf-8",
            )
            _, internal = _parse_imports(sample, pkg_parts=("certifiers",))
            self.assertIn("certifiers.circle_packing", internal)
            self.assertIn("certifiers.squares", internal)
            self.assertIn("cli", _top_internal_deps(internal))
            self.assertIn("cli.helpers", internal)

    def test_squares_and_tammes_backends_certify_match_direct_api(self) -> None:
        sq_backend = get_certificate_backend("interval_squares_v1")
        assert sq_backend is not None
        sq_payload = {"centers": [[0.25, 0.5], [0.75, 0.5]], "sides": [0.5, 0.5]}
        sq_res = sq_backend.certify("t-sq", sq_payload, container_side=Fraction(1))
        sq_direct = certifier.certify_squares_in_square(
            "t-sq", sq_payload["centers"], sq_payload["sides"], container_side=Fraction(1)
        )
        self.assertEqual(sq_res.to_dict(), sq_direct.to_dict())
        with self.assertRaises(ValueError):
            sq_backend.certify("bad", {"centers": [[0.5, 0.5]]})

        tm_backend = get_certificate_backend("interval_tammes_v1")
        assert tm_backend is not None
        tm_payload = {"points": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]}
        tm_res = tm_backend.certify("t-tm", tm_payload, norm_tolerance=Fraction(1, 10**12))
        tm_direct = certifier.certify_tammes_sphere(
            "t-tm", tm_payload["points"], norm_tolerance=Fraction(1, 10**12)
        )
        self.assertEqual(tm_res.to_dict(), tm_direct.to_dict())
        with self.assertRaises(ValueError):
            tm_backend.certify("bad", {})

    def test_runtime_checkable_protocols_for_isolation_adapter_and_rule(self) -> None:
        class _DummyIsolation:
            mode_name = "container"
            is_os_sandbox = True

            def run(self, candidate_path: str | Path, *, entrypoint: str, **kwargs: Any) -> Any:
                return {"ok": True}

        class _DummyAdapter:
            engine_name = "openevolve"

            def __call__(self, program_path: str | Path) -> dict[str, float]:
                return {"combined_score": 1.0}

        class _DummyRule:
            rule_id = "C99-CUSTOM"
            taxonomy = "C99"

            def check(self, source: str, *, target: str) -> list[Any]:
                return []

        self.assertIsInstance(_DummyIsolation(), IsolationBackend)
        self.assertIsInstance(_DummyAdapter(), EvaluatorAdapter)
        self.assertIsInstance(_DummyRule(), FindingRule)

    def test_certifier_facade_preserves_all_legacy_exports(self) -> None:
        for attr in (
            "Interval",
            "Violation",
            "RepairReport",
            "CertificationResult",
            "sqrt_interval",
            "fraction_to_float_lo",
            "fraction_to_float_hi",
            "certify_circle_packing",
            "certify_squares_in_square",
            "certify_tammes_sphere",
            "audit_tao_notebook",
            "audit_tao_path",
            "audit_tao_directory",
            "_count_elements",
            "_eval_safe_ast",
            "_extract_notebook_assignments",
            "_safe_fraction_from_str",
            "_to_exact_fraction",
        ):
            self.assertTrue(hasattr(certifier, attr), f"cupel.certifier missing legacy symbol {attr!r}")


if __name__ == "__main__":
    unittest.main()
