# CUPEL

**CUPEL** (*Continuous-score Unified Program Evaluation Layer*) is an open, engine-neutral, **local-first** auditing and certification toolkit for evaluators used in LLM-driven program discovery (OpenEvolve, ShinkaEvolve, LLM4AD, ADRS, AlphaEvolve Cloud, AlgoTune).

> **Status:** Early validation (`v0.1.0.dev0`). Currently shipping Layer 1 (deterministic static AST/taint auditor) with zero external runtime dependencies.

## Design principles

- **Deterministic-first, LLM-optional:** core static auditing (`L1`), hostile-candidate fuzzing (`L2`), and exact/statistical certifiers (`L3`) run locally on CPU at zero API cost.
- **Engine-neutral:** works across OpenEvolve, ShinkaEvolve, LLM4AD, ADRS, AlgoTune, and AlphaEvolve Cloud evaluators.
- **Zero-ops & local-first:** runs directly on a developer workstation (`python >= 3.11`, no GPU, no cloud backend required).

## Quickstart

```bash
# Audit a single evaluator (.py or .ipynb)
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py

# JSON output
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py --format json

# Run unit tests
PYTHONPATH=src python -m unittest discover -s tests -v
```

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
