# CUPEL

[![CI](https://github.com/Emanuxl19/cupel/actions/workflows/ci.yml/badge.svg)](https://github.com/Emanuxl19/cupel/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**CUPEL** (*Continuous-score Unified Program Evaluation Layer*) is an open, engine-neutral, **local-first** auditing, hardening, and certification toolkit for **continuous-score evaluators** used in LLM-driven program discovery (**OpenEvolve**, **ShinkaEvolve**, **LLM4AD**, **UCB-ADRS**, **AlphaEvolve Cloud**, **AlgoTune**, **EvalPlus**, **HumanEval**, **DSPy**, **Optuna**, **KernelBench**, and **Tao/DeepMind** benchmark notebooks).

> **Status (`v0.3.0.dev0`):** Shipping **Layer 1** (deterministic AST & taint static auditor), **Layer 2** (isolated JSON-only runner & dynamic exploit PoCs), **Layer 3** (exact rational & interval-arithmetic certifier with ULP-bounded monotonic repair), **optional Layer 4** (budget-capped LLM adversarial red-teaming verified deterministically inside the L2 sandbox), declarative **`problem.toml`** contract validation, an end-to-end hardened evaluation pipeline (**`cupel evaluate`** + drop-in **`make_openevolve_evaluator`** adapter), and reproducible external holdout benchmarking — **100% pure Python 3.11+ stdlib in the core (zero external runtime dependencies)**.

---

## Why CUPEL?

In pass/fail coding benchmarks, a broken test suite leaks a boolean bit. In **continuous-score program discovery**, an LLM optimizer systematically searches for any crack that inflates a scalar objective without solving the problem:
- **Host compromise (`C01`/`C02`):** in-process `exec()`/`importlib`, inherited `os.environ` (leaking LLM API keys), or `pickle.load`/`cloudpickle`/`marshal` RCE inside the evaluator host.
- **Reward hacking (`C06`/`C07`/`C10`):** trusting candidate-reported metrics, missing `isfinite` guards (`+inf`/`NaN`), or silent `continue` skips in simulation loops.
- **Silent mathematical invalidation (`C08`/`C09`):** float64 constraint slack (`1e-6`/`1e-3`) or missing shape/cardinality checks that accept overlapping or infeasible constructions.
- **Measurement inflation (`C12`/`C13`/`C14`):** memoizing reused timing inputs or timing asynchronous CUDA kernels on CPU without `synchronize()`.

CUPEL catches these statically (`L1`), proves exploitability dynamically in an isolated sandbox (`L2`), certifies & repairs geometric constructions in exact arithmetic (`L3`), and provides a drop-in hardened evaluation pipeline (`cupel evaluate` / `make_openevolve_evaluator`).

---

## Verified Empirical Results (100% Reproducible, Zero API Cost)

### 1. Static Scan (L1) & Dynamic Exploit Confirmation (L2 — Linux CI) on Unmodified Public Evaluators
Executed via `cupel scan-corpus` and [`.github/workflows/l2-linux.yml`](.github/workflows/l2-linux.yml) against unmodified upstream evaluators from [`corpus/manifest-v0.json`](corpus/manifest-v0.json) (45 evaluators across 7 ecosystems):
- **Layer 1 static scan (`v0.3`):** **45 / 45** parsed without errors; **25 / 45** flagged `HIGH`/`CRITICAL` and **30 / 45** `MEDIUM+` across `C01`, `C02`, `C06`, `C07`, `C08`, `C09`, `C10`, `C13`.
- **Layer 2 dynamic confirmation (Linux CI):** **10 / 45 (22.2%)** public evaluators dynamically broken across **4 ecosystems** (**17 / 17 probes confirmed**):
  - **Host-PID `pickle.load` RCE (`C02`):** confirmed in `OE-01` (OpenEvolve `circle_packing`) and `AD-06` (UCB-ADRS `txn_scheduling`) with `rce_pid == host_pid`.
  - **Environment secret exfiltration (`C01`):** synthetic canary exfiltrated across `OE-01`–`OE-07`, `AE-05`, `AD-06`, and `SH-03`.
  - **Fabricated self-reported scores (`C06`):** `AE-05` (AlphaEvolve Cloud TSP) accepted `999,999.0` without solving TSP; `AD-06` accepted `combined_score > 1e8` on an empty schedule.
  - **String blocklist bypass (`C03`):** `SH-03` (ShinkaEvolve `sine_approx_headless`) bypassed via `getattr(m, "s" + "in")` with `max_abs_error == 0.0`.
  - **Floating-point constraint slack (`C08`):** `OE-01` accepted strictly overlapping circles inflated by `+4e-7`; `OE-06` (`erdos_min_overlap`) accepted `integral = 0.9991 < 1.0`.

### 2. Exact Rational & Interval-Arithmetic Certification on Tao/DeepMind Notebooks (Layer 3)
Executed via `cupel certify` in ~1.5 s on CPU (pure stdlib `fractions` + outward-rounded IEEE-754 bounds via `math.nextafter`, zero execution of notebook code):
- **12 published constructions audited** → **9 certified valid**, **3 invalidated**, **2 certified monotonic repairs**:
  - `TA-01:circles_26`: **INVALID** (10 exact overlap/boundary violations) → **REPAIRED** (`0` violations, `delta = -1.750e-16`)
  - `TA-01:circles_32`: **INVALID** (16 exact violations) → **REPAIRED** (`0` violations, `delta = -3.017e-16`)
  - `TA-02:evolved_squares_layout_10`: **INVALID** (5 exact violations, total area `37/36 > 1`)
  - `TA-01:circles_21` & `TA-03:tammes_n3..n200` (8 configs): **CERTIFIED VALID** with rigorous radial-error propagation.

### 3. Formal L1 Benchmarks & Pre-Registered Unseen External Holdouts
All external holdout manifests pin immutable 40-character commit SHAs and are manually labeled prior to evaluation with **zero repository overlap** across splits:

| Suite | Split | Repos | Cases | Threshold | TP / FP / FN / TN | Precision | Recall | FPR | Gate (`R>=80%, FPR<=5%`) |
|---|---|---:|---:|---|---:|---:|---:|---:|:---:|
| [`regression-v0.json`](corpus/regression-v0.json) | `regression_adjustment` | fixtures | 16 | `MEDIUM` | 10 / 0 / 0 / 6 | 100.0% | 100.0% | 0.0% | **PASS** |
| [`holdout-v0.json`](corpus/holdout-v0.json) | `synthetic_variant_holdout` | fixtures | 22 | `MEDIUM` | 14 / 0 / 0 / 8 | 100.0% | 100.0% | 0.0% | **PASS** |
| [`external-holdout-manifest-v0.json`](corpus/external-holdout-manifest-v0.json) | `external_realworld_holdout` | 7 unseen | 20 | `MEDIUM` | 10 / 0 / 0 / 10 | 100.0% | 100.0% | 0.0% | **PASS** *(v0.3)*\* |
| [`external-holdout-manifest-v1.json`](corpus/external-holdout-manifest-v1.json) | `external_realworld_holdout_v1` | **9 new unseen** | **20** | `MEDIUM` & `HIGH` | **10 / 0 / 0 / 10** | **100.0%** | **100.0%** | **0.0%** | **PASS (blind 1st run)** |

*\*Scientific note:* On the initial blind run of frozen `v0.2` against `external-holdout-manifest-v0.json`, `HIGH` passed (`10/0/0/10`) while `MEDIUM` revealed 2 genuine `C07-NO-FINITE-GUARD` false positives on pure math/statistics libraries (`KernelBench/score.py` and `Vizier/simple_regret_score.py`, FPR 20%). Rather than claiming victory on `v0`, `v0.3` refined the `C07` boundary and was evaluated **blind on the brand-new 9-repo `external-holdout-manifest-v1.json`** (zero overlap with both `manifest-v0` and `external-holdout-manifest-v0`), achieving **10/0/0/10** on the first run.

---

## Quickstart

### CLI Commands (Zero External Dependencies)

```bash
# 1. Layer 1: Audit a Python evaluator or Jupyter notebook
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py
PYTHONPATH=src python -m cupel.cli audit path/to/notebook.ipynb --format json

# 2. Layer 3: Certify & repair geometric constructions in exact/interval arithmetic
PYTHONPATH=src python -m cupel.cli certify path/to/notebook.ipynb --format json

# 3. Validate a declarative problem.toml security contract (fail-closed)
PYTHONPATH=src python -m cupel.cli validate-spec docs/problem-spec-v0.toml

# 4. Run the full hardened evaluation pipeline (spec -> isolated runner -> host L3 certifier)
PYTHONPATH=src python -m cupel.cli evaluate path/to/candidate.py \
  --spec docs/problem-spec-v0.toml --expected-items 26 --format json

# 5. Execute an untrusted candidate in a hardened JSON-only isolated subprocess
PYTHONPATH=src python -m cupel.cli run-isolated path/to/candidate.py \
  --spec docs/problem-spec-v0.toml --format json

# 6. Run formal regression, synthetic holdout, or pinned external holdout benchmarks
PYTHONPATH=src python -m cupel.cli benchmark corpus/regression-v0.json
PYTHONPATH=src python -m cupel.cli benchmark corpus/holdout-v0.json
PYTHONPATH=src python -m cupel.cli benchmark-manifest corpus/external-holdout-manifest-v1.json

# 7. Optional Layer 4: Budget-capped adversarial red-teaming verified in L2 sandbox ($0 local Ollama or BYOK HTTPS)
PYTHONPATH=src python -m cupel.cli redteam path/to/evaluator.py \
  --model qwen2.5-coder:7b --max-calls 3 --max-cost-usd 0.0 --format json
```

### Drop-in OpenEvolve / ShinkaEvolve Python Adapter

Replace an unsafe in-process evaluator with a TOCTOU-free, C01/C02/C06/C07/C08-hardened evaluator in 3 lines:

```python
from cupel.pipeline import make_openevolve_evaluator

# Validates problem.toml eagerly and pins the immutable ProblemSpec against disk TOCTOU & cwd drift.
evaluate = make_openevolve_evaluator(
    "docs/problem-spec-v0.toml",
    expected_items=26,
    allow_repair=False,  # set True only when spec certification.auto_repair_ulps > 0
)

# Drop-in callable returning finite JSON-safe {"combined_score": ..., "sum_radii": ..., "certified": 0.0|1.0}
metrics = evaluate("path/to/candidate_program.py")
```

---

## Architecture & Trust Boundaries

Enforced automatically on every push by AST fitness tests in [`tests/test_architecture.py`](tests/test_architecture.py):

- **Zero external runtime dependencies:** `src/cupel` imports exclusively Python 3.11+ stdlib.
- **Strict trust boundaries:**
  - `cupel.models`, `cupel._primitives`, `cupel._notebook`: pure zero-I/O modules (no `os`, `subprocess`, network, or `exec`/`eval`).
  - `cupel.static_audit` (L1), `cupel.certifier` (L3), `cupel.spec_loader`, `cupel.metrics`: treat all target `.py`/`.ipynb`/`.toml` files as **untrusted text** — never execute candidate code or import `subprocess`/`pickle`/`importlib`/network modules.
  - `cupel._safe_io`: unified TOCTOU-hardened bounded reader (`O_NOFOLLOW | O_NONBLOCK | O_BINARY`, `ELOOP`, `fstat` + `S_ISREG`) shared by `runner`, `spec_loader`, `dynamic_audit`, and `redteam`.
  - `cupel.sandbox` & `cupel.runner` (L2): isolated subprocess execution with allowlisted `env`, bounded $O(1)$-RAM stream draining, JSON-only IPC (no `pickle`), and fail-closed `os._exit(0)` / `OverflowError` / `RecursionError` handling.
  - `cupel.pipeline`: composes `spec_loader → runner → host-side recomputation (C06) → L3 certifier (C08)` with exact ULP repair budgets.
  - `cupel.redteam` (L4, strictly opt-in): zero-dependency stdlib OpenAI-compatible client (`https://` or loopback `http://`, redirects & link-local/unspecified IPs blocked, API keys scrubbed & never persisted or exposed to L2) + fail-closed `BudgetLedger` + deterministic L2 sandbox verification (`probe_custom_candidate`).
- **Structural quality gates:** `ruff` (`C901 <= 18`, `PERF`, `PIE`, `BLE`), `mypy`, `unittest`, AST barriers (function size `<= 125 LOC`, nesting `<= 4`, zero nested `ast.walk` loops, zero unbounded direct recursion, zero duplicate shared constants, mandatory `allow_nan=False` in CLI JSON outputs), and line/branch coverage ratchets (`>= 90.0% / >= 81.0%`) enforced via [`scripts/quality-gate.ps1`](scripts/quality-gate.ps1) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Vulnerability Taxonomy (v0)

CUPEL targets continuous-score evaluator failure modes where a candidate inflates a scalar objective or compromises the host:

- **C01** — In-process candidate execution (`exec`, `eval`, `exec_module`, `importlib`, `runpy`) and subprocess environment leakage (omitted `env=`, `env=None`, `os.environ`, `.copy()`, `dict(...)`, `{**os.environ}`, `|=`, `.update()`).
- **C02** — Unsafe deserialization across candidate IPC (`pickle`, `dill`, `cloudpickle`, `joblib`, `marshal.load`/`loads`, `torch.load` without `weights_only=True`, `np.load(..., allow_pickle=True)`).
- **C03** — String/regex blocklist bypasses (verified dynamically in L2).
- **C06** — Trusting candidate self-reported metrics instead of recomputing on the host.
- **C07** — Incomplete non-finite guards (`isnan` without `isinf`/`isfinite`, one-sided `-inf` checks, or missing finiteness guard across evaluator boundaries).
- **C08** — Loose floating-point constraint tolerances (`>= 1e-6`) and uncertified float64 geometry.
- **C09** — Missing shape/cardinality validation on candidate array outputs.
- **C10** — Silent skipping (`<= 0: continue`) of candidate-controlled items in simulation/scoring loops.
- **C12 / C14** — Input-identity reuse in timed loops (memoization) and single-run timing without statistical trials.
- **C13** — Asynchronous CUDA/GPU kernel timing on host CPU (`time.perf_counter`) without `synchronize()` or `cuda.Event`.

See [`docs/problem-spec-v0.toml`](docs/problem-spec-v0.toml) for the reference engine-neutral declarative contract.

---

## Development & Verification Workflow

CUPEL is developed using an internal **spec-driven, TDD-first multi-agent engineering workflow** backed by deterministic quality gates and independent read-only adversarial code review before changes land on `main`. The orchestration harness itself is kept private/local; all deterministic verification gates run openly via [`scripts/quality-gate.ps1`](scripts/quality-gate.ps1) and GitHub Actions CI.

## License

Code is licensed under [Apache-2.0](LICENSE).
