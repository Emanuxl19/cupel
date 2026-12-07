# Changelog

All notable changes to `cupel-guard` (CUPEL — *Continuous-score Unified Program Evaluation Layer*) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-06

First public alpha release of `cupel-guard` on PyPI. Zero external Python runtime dependencies (pure Python 3.11+ stdlib in the core).

### Added
- **Contract-first scaffolding (`cupel-guard init`):** generates a validated `problem.toml`, a baseline `seed.py` that certifies end to end, and a `README.md` for `circle-packing`, `cap-set`, and `matmul-tensor`, published via private staging and a single atomic rename.
- **Declarative contracts (`problem.toml`, `cupel-guard validate-spec`):** fail-closed TOML validation pinning problem facts (`[certification] expected_items`, host-only `params`, `objective`, `primary_metric`, and sandbox policy) so candidates cannot alter problem parameters or self-report scores (`C06`).
- **Layer 2 isolated execution (`cupel-guard run-isolated`, `cupel-guard evaluate`, `cupel-guard fuzz-p1`):** JSON-only IPC (no `pickle`), finite-score validation, bounded $O(1)$-RAM stream draining, `O_NOFOLLOW` IPC reads on POSIX (symlink pre-check fallback on Windows), plus dual isolation backends:
  - `subprocess`: isolated local process with allowlisted environment (accidental-leak / reward-hack mitigation only).
  - `container`: fail-closed OCI sandbox via Docker/Podman (`--network=none`, `--read-only`, `--cap-drop=ALL`, `no-new-privileges`, non-root `65534:65534`, `--memory`/`--memory-swap`, `--pids-limit`, `--cpus`, split `:readonly` input and output mounts).
- **Layer 3 exact host-side certification (registry-driven via `cupel-guard evaluate --spec` / `cupel.certifiers`; plus `cupel-guard certify` for Tao/DeepMind `.ipynb` notebook auditing):**
  - Exact rational & outward-rounded interval-arithmetic geometric certifiers (`interval_packing_v1` with optional ULP-bounded monotonic repair, `interval_squares_v1`, `interval_tammes_v1`).
  - Exact combinatorial certifiers (`exact_cap_set_v1` for FunSearch cap sets in $\mathbb{F}_3^n$, and `exact_matmul_tensor_v1` for matrix-multiplication tensor decompositions over $\mathbb{Q}$ with 256-bit common-denominator and work-budget bounds).
- **Layer 1 static triage auditor (`cupel-guard audit`, `cupel-guard scan-corpus`, `cupel-guard benchmark`, `cupel-guard benchmark-manifest`):** AST & taint analyzer (`L1 v0.4`) for Python evaluators and `.ipynb` notebooks covering taxonomy classes `C01`–`C14`, with Wilson 95% confidence intervals, per-taxonomy breakdowns, regression floors, and git-verified pre-registration checks (`scripts/check_preregistration.py`).
- **Optional Layer 4 adversarial red-teaming (`cupel-guard redteam`):** stdlib-only OpenAI-compatible HTTP client with SSRF/redirect blocking, fail-closed `BudgetLedger`, API-key scrubbing, and mandatory deterministic L2 confirmation.
- **Engine adapters & overhead benchmark:** drop-in TOCTOU-immune `hardened_evaluator`, `OpenEvolveAdapter`, `ShinkaEvolveAdapter` / `make_shinkaevolve_evaluator`, `EvaluationResult.engine_fitness()` (`1/(1+s)` under `minimize`), and `cupel-guard bench-overhead`.
- **Packaging & CLI:** `cupel-guard --version`, PEP 561 `cupel/py.typed` typing marker, PEP 639 `Apache-2.0` metadata, smoke release verifier (`scripts/smoke_release.py`), and token-free PyPI Trusted Publishing (OIDC) release workflow.

### Measured Limits & Known Boundaries
- **L1 static audit is triage, not a guarantee:** on the pre-registered blind holdout v3 (`corpus/blind-holdout-v3.json`, 67 VULN + 54 SAFE), L1 v0.4 achieves **20.9%** recall at `MEDIUM` (14/67; Wilson 95% CI 12.9–32.1%) and **7.5%** at `HIGH` (5/67) with **0%** false positives (0/54). Assurance comes from L2 isolation, L3 exact certification, and the `problem.toml` contract.
- **`subprocess` (`mode = "auto"`) is NOT a security sandbox:** candidate code runs with the invoking OS user's permissions and can read host files (`.env`, `~/.ssh`, workspace), read `/proc/<ppid>/environ` on Linux, or open network sockets. Use `--sandbox-mode container` (Docker/Podman, fail-closed) for untrusted candidates.
- **Same-user race boundary on `cupel-guard init`:** atomic staging + rename prevents partial scaffolds and refuses existing files or non-empty directories, but does not defend against another process with the same OS user permissions renaming entries in the parent directory while `init` runs (and on POSIX an empty directory created in the exact instant before `rename` may be replaced).
