"""Pure zero-I/O plugin protocols for CUPEL extensibility.

Defines structural typing interfaces (``typing.Protocol``) for:
- ``CertificateBackend``: domain-specific exact/interval mathematical verifiers (L3)
- ``ArtifactCertificateBackend``: registry-dispatchable L3 backend (objectives, params, raw artifacts)
- ``IsolationBackend``: execution containment backends (L2: subprocess, container, ...)
- ``EvaluatorAdapter``: drop-in engine adapters (OpenEvolve, ShinkaEvolve, ...)
- ``FindingRule``: static audit rules (L1)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CertificateBackend(Protocol):
    """Domain-specific Layer 3 mathematical certification backend."""

    @property
    def backend_id(self) -> str: ...

    @property
    def problem_type(self) -> str: ...

    @property
    def requires_zero_tolerance(self) -> bool: ...

    @property
    def supports_repair(self) -> bool: ...

    @property
    def min_items(self) -> int: ...

    def certify(self, target_id: str, payload: Any, **options: Any) -> Any:
        """Certify ``payload`` and return a structured ``CertificationResult``."""
        ...


@runtime_checkable
class ArtifactCertificateBackend(CertificateBackend, Protocol):
    """L3 backend the pipeline can dispatch through the registry (SPEC-019).

    ``objectives`` lists the ``evaluator.objective`` values the backend's score is meaningful for;
    ``validate_params`` checks the host contract's ``certification.params`` (``None`` = valid);
    ``certify_artifact`` validates the raw candidate output itself and raises
    ``CandidateArtifactError`` (a ``ValueError``) whose message is the rejection reason.
    """

    @property
    def objectives(self) -> tuple[str, ...]: ...

    @property
    def max_items(self) -> int: ...

    def validate_params(self, params: Mapping[str, Any]) -> str | None:
        """Return ``None`` if ``params`` are valid for this backend, else an error message."""
        ...

    def certify_artifact(self, target_id: str, output: Any, ctx: Any) -> Any:
        """Validate raw candidate ``output`` and certify it under the host context ``ctx``."""
        ...


@runtime_checkable
class IsolationBackend(Protocol):
    """Layer 2 candidate execution containment backend."""

    @property
    def mode_name(self) -> str: ...

    @property
    def is_os_sandbox(self) -> bool: ...

    def run(self, candidate_path: str | Path, *, entrypoint: str, **kwargs: Any) -> Any:
        """Execute ``candidate_path::entrypoint`` inside this isolation boundary."""
        ...


@runtime_checkable
class EvaluatorAdapter(Protocol):
    """Drop-in engine adapter returning finite float metric dictionaries."""

    @property
    def engine_name(self) -> str: ...

    def __call__(self, program_path: str | Path) -> dict[str, float]:
        """Evaluate ``program_path`` and return engine-compatible finite metrics."""
        ...


@runtime_checkable
class FindingRule(Protocol):
    """Static Layer 1 audit rule producing structured findings from source text."""

    @property
    def rule_id(self) -> str: ...

    @property
    def taxonomy(self) -> str: ...

    def check(self, source: str, *, target: str) -> Sequence[Any]:
        """Inspect ``source`` text and return detected findings."""
        ...


__all__ = [
    "ArtifactCertificateBackend",
    "CertificateBackend",
    "EvaluatorAdapter",
    "FindingRule",
    "IsolationBackend",
]
