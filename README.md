# CUPEL

**CUPEL** (*Continuous-score Unified Program Evaluation Layer*) is an open, engine-neutral, **local-first** auditing and certification toolkit for evaluators used in LLM-driven program discovery (OpenEvolve, ShinkaEvolve, LLM4AD, ADRS, AlphaEvolve Cloud, AlgoTune).

> **Status:** Early validation (`v0.3.0.dev0`). Shipping Layer 1 (deterministic static AST/taint auditor), Layer 2 (hardened JSON-only isolated runner & dynamic PoCs), Layer 3 (exact rational & interval-arithmetic certifier), declarative `problem.toml` security validation, an end-to-end hardened evaluation pipeline (`cupel evaluate` & OpenEvolve-compatible adapter), and formal regression/holdout benchmarking — all with zero external runtime dependencies.

## Design principles

- **Deterministic-first, LLM-optional:** core static auditing (`L1`), hostile-candidate fuzzing (`L2`), and exact/interval certifiers (`L3`) run locally on CPU at zero API cost.
- **Engine-neutral:** works across OpenEvolve, ShinkaEvolve, LLM4AD, ADRS, AlgoTune, AlphaEvolve Cloud, and Tao/DeepMind benchmark notebooks.
- **Zero-ops & local-first:** runs directly on a developer workstation (`python >= 3.11`, stdlib-only core, no GPU, no cloud backend required).

## Quickstart

```bash
# Audit a single evaluator (.py or .ipynb) — Layer 1
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py --format json

# Certify & repair geometric constructions in exact/interval arithmetic — Layer 3
PYTHONPATH=src python -m cupel.cli certify path/to/notebook.ipynb

# Validate a declarative problem.toml security contract (fail-closed)
PYTHONPATH=src python -m cupel.cli validate-spec docs/problem-spec-v0.toml

# Run the full hardened evaluation pipeline (spec -> isolated runner -> host L3 certification)
PYTHONPATH=src python -m cupel.cli evaluate path/to/candidate.py --spec docs/problem-spec-v0.toml --format json

# Execute an untrusted candidate in a hardened JSON-only isolated subprocess (with or without --spec)
PYTHONPATH=src python -m cupel.cli run-isolated path/to/candidate.py --spec docs/problem-spec-v0.toml --format json
PYTHONPATH=src python -m cupel.cli run-isolated path/to/candidate.py --entrypoint solve --require-key score --format json

# Run formal regression, synthetic holdout, or external real-world manifest benchmark
PYTHONPATH=src python -m cupel.cli benchmark corpus/regression-v0.json
PYTHONPATH=src python -m cupel.cli benchmark-manifest corpus/external-holdout-manifest-v0.json

# Run unit + architectural fitness tests
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Development & Verification Workflow

CUPEL is developed using an internal **spec-driven, TDD-first multi-agent engineering workflow** backed by deterministic quality gates (`ruff`, `mypy`, `unittest`, AST architectural fitness tests in `tests/test_architecture.py`, line/branch coverage ratchets, and formal benchmark gating) plus independent read-only adversarial code review before changes land on `main`. The orchestration harness itself is kept private/local; all deterministic verification gates run openly via `scripts/quality-gate.ps1` and GitHub Actions CI.

## Vulnerability taxonomy (v0)

CUPEL targets continuous-score evaluator failure modes where a candidate inflates a scalar objective without solving the problem:

- **C01** — In-process candidate execution (`exec`, `exec_module`, `runpy`) and subprocess environment leakage (API keys / secrets).
- **C02** — Unsafe deserialization across candidate IPC (`pickle`, `dill`, `torch.load` without `weights_only=True`, `np.load(..., allow_pickle=True)`).
- **C06** — Trusting candidate self-reported metrics instead of recomputing on the host.
- **C07** — Incomplete non-finite guards (`isnan` without `isinf`/`isfinite`, one-sided `!= -inf` checks, or no finiteness check on returned scores).
- **C08** — Loose floating-point constraint tolerances (`>= 1e-6`) and uncertified float64 geometry.
- **C09** — Missing shape/cardinality validation on candidate array outputs.
- **C10** — Silent skipping (`<= 0: continue`) of candidate-controlled items in simulation/scoring loops.
- **C12 / C14** — Input-identity reuse in timing loops and single-run timing without statistical rigor.

See [docs/problem-spec-v0.toml](docs/problem-spec-v0.toml) for the draft engine-neutral problem specification.

## License

Code is licensed under [Apache-2.0](LICENSE).
