"""Modular Layer 3 (L3) domain-specific exact certificate backends and registry.

The pipeline dispatches through ``BUILTIN_CERTIFICATE_BACKENDS`` only (SPEC-019): a new backend
implements ``ArtifactCertificateBackend`` and is registered here, with no pipeline edit.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from cupel.certifiers.artifacts import CandidateArtifactError, CertificationContext
from cupel.certifiers.cap_set import CapSetBackend, certify_cap_set
from cupel.certifiers.circle_packing import CirclePackingBackend, certify_circle_packing
from cupel.certifiers.interval import (
    CertificationResult,
    Interval,
    NumericLike,
    RepairReport,
    Violation,
    fraction_to_float_hi,
    fraction_to_float_lo,
    sqrt_interval,
)
from cupel.certifiers.matmul_tensor import MatmulTensorBackend, certify_matmul_tensor
from cupel.certifiers.notebook_audit import (
    audit_tao_directory,
    audit_tao_notebook,
    audit_tao_path,
)
from cupel.certifiers.squares import SquarePackingBackend, certify_squares_in_square
from cupel.certifiers.tammes import TammesSphereBackend, certify_tammes_sphere
from cupel.protocols import ArtifactCertificateBackend

_CIRCLE_BACKEND = CirclePackingBackend()
_SQUARES_BACKEND = SquarePackingBackend()
_TAMMES_BACKEND = TammesSphereBackend()
_CAP_SET_BACKEND = CapSetBackend()
_MATMUL_BACKEND = MatmulTensorBackend()

BUILTIN_CERTIFICATE_BACKENDS: Mapping[str, ArtifactCertificateBackend] = MappingProxyType(
    {
        _CIRCLE_BACKEND.backend_id: _CIRCLE_BACKEND,
        _SQUARES_BACKEND.backend_id: _SQUARES_BACKEND,
        _TAMMES_BACKEND.backend_id: _TAMMES_BACKEND,
        _CAP_SET_BACKEND.backend_id: _CAP_SET_BACKEND,
        _MATMUL_BACKEND.backend_id: _MATMUL_BACKEND,
    }
)


def get_certificate_backend(backend_id: str) -> ArtifactCertificateBackend | None:
    """Return a registered builtin L3 ``CertificateBackend`` or ``None`` if unknown."""
    return BUILTIN_CERTIFICATE_BACKENDS.get(backend_id)


def list_certificate_backends() -> tuple[str, ...]:
    """Return sorted IDs of all registered builtin L3 certificate backends."""
    return tuple(sorted(BUILTIN_CERTIFICATE_BACKENDS))


__all__ = [
    "BUILTIN_CERTIFICATE_BACKENDS",
    "CandidateArtifactError",
    "CapSetBackend",
    "CertificationContext",
    "CertificationResult",
    "CirclePackingBackend",
    "Interval",
    "MatmulTensorBackend",
    "NumericLike",
    "RepairReport",
    "SquarePackingBackend",
    "TammesSphereBackend",
    "Violation",
    "audit_tao_directory",
    "audit_tao_notebook",
    "audit_tao_path",
    "certify_cap_set",
    "certify_circle_packing",
    "certify_matmul_tensor",
    "certify_squares_in_square",
    "certify_tammes_sphere",
    "fraction_to_float_hi",
    "fraction_to_float_lo",
    "get_certificate_backend",
    "list_certificate_backends",
    "sqrt_interval",
]
