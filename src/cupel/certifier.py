"""Backward-compatible public facade for Layer 3 (L3) exact certificate backends.

The modular implementation lives in ``cupel.certifiers`` (``interval``,
``circle_packing``, ``squares``, ``tammes``, ``cap_set``, ``matmul_tensor``, ``artifacts``,
and ``notebook_audit``).
"""

from __future__ import annotations

from cupel.certifiers import (
    BUILTIN_CERTIFICATE_BACKENDS,
    CandidateArtifactError,
    CapSetBackend,
    CertificationContext,
    CertificationResult,
    CirclePackingBackend,
    Interval,
    MatmulTensorBackend,
    NumericLike,
    RepairReport,
    SquarePackingBackend,
    TammesSphereBackend,
    Violation,
    audit_tao_directory,
    audit_tao_notebook,
    audit_tao_path,
    certify_cap_set,
    certify_circle_packing,
    certify_matmul_tensor,
    certify_squares_in_square,
    certify_tammes_sphere,
    fraction_to_float_hi,
    fraction_to_float_lo,
    get_certificate_backend,
    list_certificate_backends,
    sqrt_interval,
)
from cupel.certifiers.interval import _safe_fraction_from_str, _to_exact_fraction
from cupel.certifiers.notebook_audit import (
    _count_elements,
    _eval_safe_ast,
    _extract_notebook_assignments,
)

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
    "_count_elements",
    "_eval_safe_ast",
    "_extract_notebook_assignments",
    "_safe_fraction_from_str",
    "_to_exact_fraction",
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
