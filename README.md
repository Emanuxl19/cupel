# CUPEL (`cupel-guard`)

[![CI Workflow](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)](https://github.com/Emanuxl19/cupel/blob/v0.4.0/.github/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/Emanuxl19/cupel/blob/v0.4.0/LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://github.com/Emanuxl19/cupel/blob/v0.4.0/pyproject.toml)

**CUPEL** (*Continuous-score Unified Program Evaluation Layer*, distributed as **`cupel-guard`** to avoid PyPI collision with the unrelated `cupel` LLM judge tool) is an open, **engine-neutral security & verification layer for Python-based continuous-score evaluators** used in LLM-driven program discovery (**OpenEvolve**, **ShinkaEvolve**, **LLM4AD**, **UCB-ADRS**, **AlphaEvolve Cloud**, **AlgoTune**, **EvalPlus**, **HumanEval**, **DSPy**, **Optuna**, **KernelBench**, and **Tao/DeepMind** benchmark notebooks).

> **Thesis:** *Program-discovery systems are only as trustworthy as their evaluators. CUPEL makes evaluator trust measurable and enforceable.*
>
> **Where the assurance comes from:** the **isolated runner (L2)**, **exact host-side certification (L3)** and the **declarative `problem.toml` contract**. Problem facts (item count, dimensions, objective) live in the contract, never in candidate output, and the score is always recomputed on the host. **L1 is a fast triage filter, not a guarantee:** on the pre-registered blind holdout v3, L1 v0.4 recall at `MEDIUM` is **20.9%** (14/67; 7.5% at `HIGH`) with **0%** false positives among 54 SAFE controls; development-set numbers below are never evidence on their own.
>
> **Status (`v0.4.0` — alpha research release; see [`CHANGELOG.md`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/CHANGELOG.md)):** Ships **Layer 1** (heuristic AST & taint static auditor for Python evaluators), **Layer 2** (JSON-only runner with explicit `subprocess` and OS-level `container` Docker/Podman isolation backends + dynamic exploit PoCs, plus unreleased-on-`main` Linux-only rootless `bwrap` Bubblewrap isolation for the upcoming `v0.5.0` release), **Layer 3** (domain-specific exact certificate backends: rational & interval-arithmetic geometry with ULP-bounded monotonic repair, plus exact combinatorial cap sets and matrix-multiplication tensor decompositions), **optional Layer 4** (budget-capped LLM adversarial red-teaming verified deterministically in L2), declarative **`problem.toml`** validation, contract-first **`cupel-guard init`** scaffolding, and an end-to-end pipeline (**`cupel-guard evaluate`** + drop-in **`hardened_evaluator`** / **`make_openevolve_evaluator`** / **`make_shinkaevolve_evaluator`**) — **100% pure Python 3.11+ stdlib in the core (zero external Python runtime dependencies)**.

---

## Security Threat Model (Read Before Running Untrusted Code)

See `SECURITY.md` in this checkout (or the `v0.4.0` snapshot in [`SECURITY.md`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/SECURITY.md)) for the full threat model. CUPEL explicitly distinguishes three execution backends (strict tier order `subprocess < bwrap < container`, never silently downgraded):

- **`--sandbox-mode subprocess` *(default local runner)*:** **Isolated subprocess runner — NOT safe for hostile host-attack code.** Strips host environment variables (`C01`), eliminates `pickle` IPC (`C02`), rejects `NaN`/`±inf`/overflow scores (`C07`), enforces wall-clock timeouts and $O(1)$-RAM stdout/stderr capture, **but still runs under the invoking OS user's permissions** (does not block host filesystem reads, network sockets, or kernel syscalls).
- **`--sandbox-mode bwrap` *(unreleased on `main`, Linux-only rootless Bubblewrap `>= 0.8.0` sandbox, daemonless)*:** Launches non-setuid `bwrap` as an unprivileged caller with empty host `env={}` (blocking `/proc/1/environ` leaks), mandatory `--unshare-user`, `--unshare-ipc`, `--unshare-pid`, `--unshare-net`, `--unshare-uts`, `--unshare-cgroup`, `--disable-userns`, `--as-pid-1`, `--die-with-parent`, `--new-session`, `--cap-drop ALL`, `--clearenv`, allowlist-only read-only system & verified Python runtime binds (never `--ro-bind / /`), fresh `/proc` with `/proc/keys` masked, `--dev /dev --remount-ro /dev`, zero writable host filesystem inodes (bounded anonymous pipe IPC), byte-capped `--size <bytes> --tmpfs /tmp`, `--remount-ro /`, `--json-status-fd` setup verification + `pidfd` PID 1 termination on timeout, `python -I -S -B -X utf8`, fail-closed session keyring isolation (`KEYCTL_JOIN_SESSION_KEYRING`), and lowered soft/hard `RLIMIT_AS`, `RLIMIT_NPROC`, `RLIMIT_FSIZE`, `RLIMIT_CPU` (POSIX rlimits, not cgroups; no seccomp filter — `keyctl` by known serial and global `AF_VSOCK` are not syscall-filtered — and no `noexec` on `/tmp`). **Fails closed** (`SandboxUnavailableError`) if `bwrap` is missing, setuid, run as UID 0, fails namespace/exec setup, or on non-Linux. Ideal for Linux workstations and HPC/Slurm clusters without a container daemon.
- **`--sandbox-mode container` *(OS-level OCI sandbox via Docker or Podman)*:** Enforces `--network=none`, `--read-only` rootfs, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, non-root `--user=65534:65534`, `--memory` + equal `--memory-swap`, `--pids-limit`, `--cpus`, `noexec,nosuid,nodev` `/tmp`, split `:readonly` input mount (`/cupel_in`) and separate output mount (`/cupel_out`), `python3 -I`, and forced container cleanup on timeout. **Fails closed** (`SandboxUnavailableError`) if Docker/Podman is unavailable — never silently downgrades to `subprocess`. Both `bwrap` and `container` have live escape-resistance test suites in the Ubuntu 24.04 Linux CI job.

---

## Why CUPEL?

In pass/fail coding benchmarks, a broken test suite leaks a boolean bit. In **continuous-score program discovery**, an LLM optimizer systematically searches for any crack that inflates a scalar objective without solving the problem:
- **Host compromise (`C01`/`C02`):** in-process `exec()`/`importlib`, inherited `os.environ` (leaking LLM API keys), or `pickle.load`/`cloudpickle`/`marshal` RCE inside the evaluator host.
- **Reward hacking (`C06`/`C07`/`C10`):** trusting candidate-reported metrics, missing `isfinite` guards (`+inf`/`NaN`), or silent `continue` skips in simulation loops.
- **Silent mathematical invalidation (`C08`/`C09`):** float64 constraint slack (`1e-6`/`1e-3`) or missing shape/cardinality checks that accept overlapping or infeasible constructions.
- **Measurement inflation (`C12`/`C13`/`C14`):** memoizing reused timing inputs or timing asynchronous CUDA kernels on CPU without `synchronize()`.

---

## Quickstart (contract-first)

Start from a contract, not from an evaluator. `cupel-guard init` writes a `problem.toml` that already passes `validate-spec`, a `seed.py` baseline that certifies end to end, and a short `README.md`:

```bash
cupel-guard init packing --template circle-packing --items 26        # certified sum of radii, exactly 26 circles
cupel-guard init capset  --template cap-set --dimension 8             # FunSearch cap sets in F_3^8 (seed: 256)
cupel-guard init matmul  --template matmul-tensor --n 2 --m 2 --p 2   # exact rank decompositions (seed: rank 8)

cupel-guard validate-spec matmul/problem.toml
cupel-guard evaluate matmul/seed.py --spec matmul/problem.toml                            # isolated subprocess
cupel-guard evaluate matmul/seed.py --spec matmul/problem.toml --sandbox-mode bwrap       # Linux rootless bwrap
cupel-guard evaluate matmul/seed.py --spec matmul/problem.toml --sandbox-mode container   # untrusted code (OCI)
```

**Isolation:** the scaffolded contracts use `mode = "auto"`, which runs the candidate in an isolated *subprocess* (stripped environment, JSON-only IPC, timeouts). That is **not a security sandbox**: the candidate keeps your user's filesystem and network access, and the contract's `network = "deny"` / `filesystem = "readonly"` are enforced only in `bwrap` (Linux rootless namespaces) or `container` (Docker/Podman) mode. For untrusted, LLM-generated candidates use `--sandbox-mode bwrap` (Linux, no daemon) or `--sandbox-mode container` (Docker/Podman, fail-closed), or scaffold with `cupel-guard init ... --sandbox bwrap|container`.

The contract fixes the facts the certifier checks on the host side: `[certification] expected_items = 26` for circle packing (a candidate returning 27 circles is rejected with `cardinality_mismatch`, no CLI flag needed), `params = { dimension = 8 }` for cap sets and `params = { n = 2, m = 2, p = 2 }` for matrix multiplication, plus the objective. Geometric container sizes are still host options (unit square by default). CLI and API options can only repeat the contract's item count, never change it. The candidate returns the raw artifact only; any score it reports is ignored and recomputed with exact arithmetic on the host. `init` only creates a new directory: it writes the files into a private staging directory and publishes them with one atomic rename, so it never leaves a partial scaffold and never overwrites a file or a non-empty directory (one POSIX corner case: an empty directory created at that exact path in the instant before the rename would be replaced). It does not defend against another process running with your own permissions that renames entries in the parent directory while `init` runs. L1 static auditing remains available as triage (`cupel-guard audit`), but the guarantee is the contract plus L2 and L3.

---

## Verified Empirical Results (100% Reproducible, Zero API Cost)

### 1. Static Scan (L1) & Dynamic Exploit Confirmation (L2 — Linux CI) on Unmodified Public Evaluators
Executed via `cupel-guard scan-corpus` and [`.github/workflows/l2-linux.yml`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/.github/workflows/l2-linux.yml) against unmodified upstream evaluators from [`corpus/manifest-v0.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/manifest-v0.json) (45 evaluators across 7 ecosystems):
- **Layer 1 static scan (`v0.3`):** **45 / 45** parsed without errors; **25 / 45** flagged `HIGH`/`CRITICAL` and **30 / 45** `MEDIUM+` across `C01`, `C02`, `C06`, `C07`, `C08`, `C09`, `C10`, `C13`.
- **Layer 2 dynamic confirmation (Linux CI):** **10 / 45 (22.2%)** public evaluators dynamically broken across **4 ecosystems** (**17 / 17 probes confirmed**):
  - **Host-PID `pickle.load` RCE (`C02`):** confirmed in `OE-01` (OpenEvolve `circle_packing`) and `AD-06` (UCB-ADRS `txn_scheduling`) with `rce_pid == host_pid`.
  - **Environment secret exfiltration (`C01`):** synthetic canary exfiltrated across `OE-01`–`OE-07`, `AE-05`, `AD-06`, and `SH-03`.
  - **Fabricated self-reported scores (`C06`):** `AE-05` (AlphaEvolve Cloud TSP) accepted `999,999.0` without solving TSP; `AD-06` accepted `combined_score > 1e8` on an empty schedule.
  - **String blocklist bypass (`C03`):** `SH-03` (ShinkaEvolve `sine_approx_headless`) bypassed via `getattr(m, "s" + "in")` with `max_abs_error == 0.0`.
  - **Floating-point constraint slack (`C08`):** `OE-01` accepted strictly overlapping circles inflated by `+4e-7`; `OE-06` (`erdos_min_overlap`) accepted `integral = 0.9991 < 1.0`.

### 2. Domain-Specific Exact Geometric Certification on Tao/DeepMind Notebooks (Layer 3)
Executed via `cupel-guard certify` in ~1.5 s on CPU (pure stdlib `fractions` + outward-rounded IEEE-754 bounds via `math.nextafter`, zero execution of notebook code). Note: L3 provides specialized exact backends for **Circle Packing**, **Square Packing** and **Tammes Sphere** constructions, plus **cap sets** in `F_3^n` (`exact_cap_set_v1`) and **matrix-multiplication tensor decompositions** over Q (`exact_matmul_tensor_v1`, e.g. Strassen) — not universal program equivalence certification:
- **12 published constructions audited** → **9 certified valid**, **3 invalidated**, **2 certified monotonic repairs**:
  - `TA-01:circles_26`: **INVALID** (10 exact overlap/boundary violations) → **REPAIRED** (`0` violations, `delta = -1.750e-16`)
  - `TA-01:circles_32`: **INVALID** (16 exact violations) → **REPAIRED** (`0` violations, `delta = -3.017e-16`)
  - `TA-02:evolved_squares_layout_10`: **INVALID** (5 exact violations, total area `37/36 > 1`)
  - `TA-01:circles_21` & `TA-03:tammes_n3..n200` (8 configs): **CERTIFIED VALID** with rigorous radial-error propagation.

### 3. Initial L1 Benchmarks & Pre-Registered Unseen External Holdouts
All external holdout manifests pin immutable 40-character commit SHAs and are manually labeled prior to evaluation with **zero repository overlap** across splits. *Statistical caveat:* each external holdout contains **20 files (10 positive, 10 negative)** — useful as an initial leak-free gate, not a statistical guarantee of 100% recall / 0% FPR across all unseen evaluators in the wild.

| Suite | Split | Repos | Cases | Threshold | TP / FP / FN / TN | Precision | Recall | FPR | Gate (`R>=80%, FPR<=5%`) |
|---|---|---:|---:|---|---:|---:|---:|---:|:---:|
| [`regression-v0.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/regression-v0.json) | `regression_adjustment` | fixtures | 16 | `MEDIUM` | 10 / 0 / 0 / 6 | 100.0% | 100.0% | 0.0% | **N/A** (calibration set; regression floor: PASS) |
| [`holdout-v0.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/holdout-v0.json) | `synthetic_variant_holdout` | fixtures | 22 | `MEDIUM` | 14 / 0 / 0 / 8 | 100.0% | 100.0% | 0.0% | **PASS** |
| [`external-holdout-manifest-v0.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/external-holdout-manifest-v0.json) | `external_realworld_holdout` | 7 unseen | 20 | `MEDIUM` | 10 / 0 / 0 / 10 | 100.0% | 100.0% | 0.0% | **PASS** *(v0.3)*\* |
| [`external-holdout-manifest-v1.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/external-holdout-manifest-v1.json) | `external_realworld_holdout_v1` | **9 new unseen** | **20** | `MEDIUM` & `HIGH` | **10 / 0 / 0 / 10** | **100.0%** | **100.0%** | **0.0%** | **PASS (blind 1st run, v0.3)** |
| [`blind-holdout-v2.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/blind-holdout-v2.json) | `independent_blind_holdout_v2` | synthetic, independent author | **144** | `MEDIUM` / `HIGH` | **19 / 0 / 71 / 54** · 16 / 0 / 74 / 54 | 100.0% | **21.1%** · 17.8% (brief-only: 7.1%) | 0.0% | **FAIL (blind 1st run)** |
| [`exploit-corpus-v1-blind.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/exploit-corpus-v1-blind.json) | `blind_first_run_frozen` | fixtures | 108 | `MEDIUM` | 48 / 1 / 18 / 41 | 98.0% | **72.7%** | 2.4% | **FAIL (blind 1st run)** |
| [`exploit-corpus-v1.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/exploit-corpus-v1.json) | `curated_regression_posthoc` | fixtures | 108 | `MEDIUM` | 62 / 0 / 4 / 42 | 100.0% | 93.9% | 0.0% | **N/A** (regression floor: PASS) |

*\*Scientific note:* On the initial blind run of frozen `v0.2` against `external-holdout-manifest-v0.json`, `HIGH` passed (`10/0/0/10`) while `MEDIUM` revealed 2 genuine `C07-NO-FINITE-GUARD` false positives on pure math/statistics libraries (`KernelBench/score.py` and `Vizier/simple_regret_score.py`, FPR 20%). `v0.3` refined the `C07` boundary and was evaluated **blind on the brand-new 9-repo `external-holdout-manifest-v1.json`**, achieving **10/0/0/10** on the first run.

*Independent blind holdout v2 note (read this first):* the 144 fixtures (10 VULN + 6 SAFE near-misses for each of `C01`, `C02`, `C06`, `C07`, `C08`, `C09`, `C10`, `C12`, `C13`) were written by a different model family (Codex CLI) from a semantic taxonomy brief plus a short task prompt, both published byte-exact in [`corpus/blind-holdout-v2-authoring/`](https://github.com/Emanuxl19/cupel/tree/v0.4.0/corpus/blind-holdout-v2-authoring). The author was told not to read anything else, and a command-log audit shows it read only the brief; the sandbox did not technically prevent other reads. A Claude subagent, also blind to the detector, reviewed every label (144 kept). The case list was frozen with a sha256 before the single run; that order is self-attested, with no third-party timestamp. **Static L1 recall on this set is 21.1%** (19/90, Wilson 95% CI 14.0–30.6%) **with 0% false positives**, a GO #3 FAIL by a wide margin. Per taxonomy: `C01` 8/10, `C02` 6/10, `C07` 4/10, `C12` 1/10, and 0/10 for `C06`, `C08`, `C09`, `C10` and `C13`. **Caveat on `C01`/`C02`:** the author first declined to write those 20 VULN fixtures, and the re-prompt that produced them said the target was a static auditor and named three example mechanisms that match L1 rules. 14 of the 19 hits come from that batch. **On the 70 VULN fixtures written from the brief-only prompts, recall is 5/70 = 7.1%** (CI 3.1–15.7%). The main cause of the misses is function-name gating: the C08/C09, C10 and timing (C12/C13) checks only run inside functions whose names look like validators or scorers, and only 11 of the 90 VULN fixtures have such a function, though it is not the deeper limit: forcing every name check to pass catches only 8 more (27/90) and adds 3 false positives. The other causes are narrow syntax inside the rules (`for`/`continue`, a timed `for range` loop), loaders, execution APIs and tolerance keywords that are not covered, semantics that need data-flow reasoning beyond the current rules (`C06`, `C08` slack against a stated tolerance, `C07` overflow), and a CUDA-only `C13` rule that any `synchronize()` call in the module also silences. Conclusion: **L1 is a fast lexical first pass with high precision and low recall on independently written code.** The perfect scores on the 20-file external holdouts did not generalise. Assurance has to come from the isolated runner (L2), exact certification (L3) and declarative contracts, not from L1 alone. The fixtures are synthetic and come from a single author family, so they are not an i.i.d. sample; the corpus `threat_to_validity` lists every caveat, including the reviewer's.

*L1 v0.4 note (development numbers, not evidence):* L1 v0.4 was developed against holdout v2, the exploit corpus v1, `regression-v0` and `holdout-v0`, which are now development sets. Every GO #3-eligible suite declares `blind_for_l1_versions`, and the CLI reports GO #3 as `N/A`, with the reason, for any suite that was used to develop the running L1. `corpus/l1-versions.json` registers each L1 version with the sha256 of the auditor source. Tests check three things: the running auditor matches the hash registered for its version, so a rule change needs a new version; frozen suites record the same hash for the runs they report; and, from the git history, a registered hash is never edited after it is committed.

v0.4 changes, by root cause:

1. API coverage for C01, C02 and C08.
2. Timing rules run in any function with two timers. C13 needs synchronisation inside the timed region when that region does GPU work. It also covers futures, threads, tasks, subprocesses, dask and jax, and counts only waits on the launched object.
3. C12 flags a timed trial loop that passes the same outer object to the measured call on every trial, including through a timing helper. A loop counter next to that object (`fn(x, i)`) does not make the input fresh; indexing (`xs[i]`) or generating (`make(i)`) does. Deadline loops, closures, keyword configuration, builtins and loops nested more than four levels deep are not analysed.
4. The C06, C07, C08 and C09 checks, and C10 filtered aggregates, run only in functions that decode text or bytes. Decoding here means a call named `loads`, `load`, `unpack`, `unpack_from`, `iter_unpack`, `frombuffer`, `fromstring` or `literal_eval`, applied to a parameter or to a candidate subprocess's output. This is a heuristic: it also matches `json.load(open(path))` or `model.load(path)`.
    - C06 also needs an evaluator-shaped function or a subprocess source, and it is structural: one field of a decoded payload is returned while another part of the same payload is validated. It only sees a returned field that is first assigned to a name; `return float(msg['score'])` written directly after a status check is missed.
    - C07 also needs a candidate boundary in the module.
    - A C10 filtered aggregate must feed sum, mean, min or max on its way to the return.
5. Without a decode, a C10 skip counts only when it tests the item for a missing or invalid value.

Two adversarial review cycles each found problems in the draft:

- it was quadratic on large functions, method chains and nested definitions;
- it was gated far too broadly, giving false positives on real code;
- it used a field-name list copied from v2 fixtures;
- a loop counter could hide C12.

Each was changed. A scaling test now checks every v0.4 path: node visits and wall time must grow about linearly when the adversarial input grows 4×. Near-miss tests guard the rest.

Development results at `MEDIUM`:

- Holdout v2 rose from 19/90 to **52/90 (57.8%) with 0 false positives**. This is a net figure: v0.4 also loses one case that v0.3 caught with its labelled rule (BH2-C-C12-V09, input reuse through a closure, which v0.4's C12 does not follow).
- The exploit corpus v1 blind set rose from 48/66 to 55/66. Its single SAFE alarm (EC-SAFE-31) is a known label defect.
- External holdout v0, which is real code not blind for v0.4, went from TP=10 FP=0 FN=0 TN=10 to **TP=10 FP=1 FN=0 TN=9 (FPR 10%)**. The false positive, XH-S04 (KernelBench `timing.py`), is flagged C12 because it times the same `*args` on every trial. That is the KernelBench #171 pattern this taxonomy cites for C12, so the pre-registered SAFE label is arguable, but it is counted as a false positive and left unchanged.
- On the 45-evaluator calibration corpus, v0.4 adds one MEDIUM+ finding over v0.3 and loses none. The new finding is OE-10, which skips trials whose elapsed time is `None` and so avoids the time penalty.

These numbers come from the sets v0.4 was developed on. Its recall on the pre-registered holdout v3 is lower; the next note says what that difference can and cannot show. **The honest v0.4 measurement is holdout v3**, written after v0.4 was frozen and pre-registered by a public commit before the run: 20.9% recall with 0 false positives (next note). External real-world holdout v1 was never run against v0.4 during development and stays blind for it.

*Blind holdout v3 note (pre-registered; this is the L1 v0.4 evidence):* [`corpus/blind-holdout-v3.json`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/corpus/blind-holdout-v3.json) was written after v0.4 was frozen. It was published in commit `ddb4ece` before any L1 run: the CI run that GitHub created on that push (17:20:15Z) precedes the single run (17:21:35Z). `scripts/check_preregistration.py` checks in CI that this commit already held the frozen cases and the frozen auditor, with no recorded run. It also checks that the commit was pushed to `main` directly, and it asks the GitHub API that the CI run was that push and came before the run. GitHub's run record makes the publication time independently checkable; the API reports the repository's visibility today, not at that time. That no private run happened earlier remains our attestation.

- **Fixtures:** 121 in total, 67 VULN for `C06`–`C13` and 54 SAFE controls. Codex CLI wrote them from the v2 brief, with its user configuration and global memories disabled and no re-prompts.
- **Labels:** a Claude subagent blind to the detector reviewed them and kept 121, excluding 3.
- **Authoring record:** the brief, prompts, run script, command audit and review are in [`corpus/blind-holdout-v3-authoring/`](https://github.com/Emanuxl19/cupel/tree/v0.4.0/corpus/blind-holdout-v3-authoring).

**At `MEDIUM`, L1 v0.4 recall is 20.9%** (14/67, Wilson 95% CI 12.9–32.1%), **with 0 false positives among the 54 SAFE controls** (Wilson upper bound 6.6%; the 12 `C01`/`C02` controls are included). At `HIGH`, recall is 7.5% (5/67). GO #3 fails. `C13` supplies 7 of the 14 hits, and the label reviewer judged those fixtures weakly exploitable. Without `C13`, the other six families score 7/57 (12.3%); that breakdown was computed after the run.

| Taxonomy | Recall at `MEDIUM` |
|---|---|
| `C13` | 7/10 |
| `C09` | 2/8 |
| `C12` | 2/10 |
| `C07` | 1/10 |
| `C08` | 1/9 |
| `C10` | 1/10 |
| `C06` | 0/10 |

For reference, the frozen v0.3 auditor scores 1/67 on the same fixtures. That comparison was run after the v0.4 run and was not pre-registered. On the same seven families, v0.4 scored 32/70 (45.7%) on holdout v2, its development set, against 14/67 (20.9%) here. The two sets differ in authoring conditions and difficulty, so this gap does not measure how much of the development gain was fitting.

47 of the 53 misses produce no finding at any severity. 37 of the 47 `C06`–`C10` VULN fixtures enter the decode branch, and all 5 hits in those families are among them. That leaves 32 misses inside the branch and 10 outside it. These counts do not show what widening the gate would recover. Recall on `C01` and `C02` is not measured, because the author declined those VULN fixtures and the protocol allowed no re-prompt.

The fixtures are synthetic and come from one author family, so they are not an i.i.d. sample. The corpus `threat_to_validity` lists the reviewer's caveats; the main one is that every `C13` fixture lets the candidate choose only a parameter of the timed work. Any rule change made after this run is a new L1 version, and v3 is no longer blind evidence for it.

*Exploit Corpus v1 note:* the 108 hand-written fixtures were first run blind against the frozen `v0.3` auditor. `exploit-corpus-v1-blind.json` is a reconstruction of those fixtures (rebuilt from the authoring log; replayed on the pinned `v0.3` auditor it reproduces the recorded aggregate matrix, and its hash pins the reconstruction), and it is the honest v1 number: **72.7% recall** (Wilson 95% CI 61.0–82.0%), which fails GO #3. The 18 binary misses were `C09` and `C10` cases written with identifiers outside L1's lexical heuristics, two `C08` tolerance cases, and four `C14` cases that are LOW severity by design. The six `C06` cases were binary hits through `C01` but missed at taxonomy level. The blind file also carries known label defects, which it lists. Under the relabelling assumptions stated there, its recall would be 68.1%, so the recorded 72.7% is optimistic. `exploit-corpus-v1.json` was revised *after* that run, largely by renaming fixtures into the detector's own vocabulary, so its 93.9% only shows that L1 agrees with its own heuristics. GO #3 does not apply to it (`go3_applicable: false`): the CLI prints `N/A`, and its exit code follows an explicit `regression_floor` (TP floor, FP ceiling and labelled hits per taxonomy). Its `revision_log` lists every change by case id. Remaining known gaps are tagged `[L1-LEXICAL-GAP]` or `[OUT-OF-SCOPE]`. The fixtures are hand-built and templated, not an i.i.d. sample, so the intervals describe these fixtures only. Per-taxonomy output also reports `targeted_fp` (false alarms on the SAFE evaluator controls built as near-misses for that rule; pure helper functions are excluded) and `off_label_vuln` (detections on VULN cases outside their labels).

---

## CLI Reference

### CLI Commands (Zero External Python Dependencies)

Install from PyPI (`pip install cupel-guard`) or editable locally (`pip install -e .`), both of which install the `cupel-guard` CLI (verify with `cupel-guard --version`), or invoke directly via `PYTHONPATH=src python -m cupel.cli`:

```bash
# 1. Layer 1: Audit a Python evaluator or Jupyter notebook
PYTHONPATH=src python -m cupel.cli audit path/to/evaluator.py
PYTHONPATH=src python -m cupel.cli audit path/to/notebook.ipynb --format json

# 2. Layer 3: Certify & repair geometric constructions in exact/interval arithmetic
PYTHONPATH=src python -m cupel.cli certify path/to/notebook.ipynb --format json

# 3. Validate a declarative problem.toml security contract (fail-closed)
PYTHONPATH=src python -m cupel.cli validate-spec docs/problem-spec-v0.toml

# 4. Run the full fail-closed pipeline (spec -> container/subprocess runner -> host L3 certifier).
#    Pin the item count in the contract ([certification] expected_items = 26, as `init` does); a
#    --expected-items flag may only repeat that value (a different value fails with spec_policy_violation).
PYTHONPATH=src python -m cupel.cli evaluate path/to/candidate.py \
  --spec path/to/problem.toml --sandbox-mode container --format json

# 4a. Scaffold a certifiable contract + seed (circle-packing, cap-set or matmul-tensor)
PYTHONPATH=src python -m cupel.cli init my-problem --template cap-set --dimension 8

# 4b. Exact combinatorial certifiers take their problem dimensions from the contract, never the candidate:
#     [certification]
#     certifiers = ["exact_matmul_tensor_v1"]   # evaluator.objective = "minimize" (score = rank)
#     params = { n = 2, m = 2, p = 2 }          # exact_cap_set_v1 uses params = { dimension = 8 }, maximize

# 5. Execute an untrusted candidate in an OS-level OCI container sandbox (Docker/Podman, fail-closed)
PYTHONPATH=src python -m cupel.cli run-isolated path/to/candidate.py \
  --sandbox-mode container --memory-mb 256 --pids-limit 64 --format json

# 6. Run formal regression, synthetic holdout, or pinned external holdout benchmarks
PYTHONPATH=src python -m cupel.cli benchmark corpus/regression-v0.json
PYTHONPATH=src python -m cupel.cli benchmark corpus/holdout-v0.json
PYTHONPATH=src python -m cupel.cli benchmark corpus/exploit-corpus-v1-blind.json   # exits 1: GO #3 fails blind
PYTHONPATH=src python -m cupel.cli benchmark corpus/blind-holdout-v2.json          # exits 1: independent blind set
PYTHONPATH=src python -m cupel.cli benchmark-manifest corpus/external-holdout-manifest-v0.json   # regression floor
# external-holdout-manifest-v1.json still awaits its single blind run for L1 0.4. benchmark, benchmark-manifest
# and scan-corpus refuse a suite that awaits its blind run (exit 2, before any fetch or audit). Running it
# needs a person: pass the suite's name, then type it again at the prompt, which reads the terminal itself
# (/dev/tty, or the Windows console), so stdin must be that terminal: a pipe or file is refused (on Windows use
# PowerShell or cmd; Git Bash's mintty is not a console). This shows that the name was typed at a terminal, not
# who typed it. With CI or CUPEL_AUTOMATION set to any non-blank value ("0" and "false" included), every
# --blind-run is refused before the prompt:
#   PYTHONPATH=src python -m cupel.cli benchmark-manifest corpus/<suite>.json --blind-run <suite_name>
# --blind-run on a suite that does not await its run is refused too. The flag is a confirmation, not a lock:
# CUPEL checks neither the pre-registration nor that this is the only run, and it accepts the same
# confirmation again until the run is recorded. Once accepted (the notice on stderr comes before any fetch),
# the suite counts as measured even if the run fails or is interrupted. Then record recorded_first_run and
# static_auditor in the suite and add it to recorded_in in corpus/l1-versions.json. Unit tests run only
# through scripts/guarded_tests.py, which checks tests/suite_policy.py before any test module is imported and
# runs them with no stdin, so no test can reach the prompt.

# 7. Optional Layer 4: Budget-capped adversarial red-teaming verified in L2 ($0 local Ollama or BYOK HTTPS)
PYTHONPATH=src python -m cupel.cli redteam path/to/evaluator.py \
  --model qwen2.5-coder:7b --max-calls 3 --max-cost-usd 0.0 --format json

# 8. Measure reproducible wall-clock latency overhead (baseline vs subprocess vs bwrap vs container)
PYTHONPATH=src python -m cupel.cli bench-overhead \
  --trials 5 --warmup 1 --workloads-ms 0,5,50 --modes subprocess,bwrap,container --format text
```

### Drop-in OpenEvolve & ShinkaEvolve Python Adapters

Replace an unsafe in-process evaluator with a TOCTOU-free, C01/C02/C06/C07/C08-hardened evaluator in 3 lines:

```python
from cupel import hardened_evaluator
from cupel.adapters import make_shinkaevolve_evaluator

# OpenEvolve (returns finite JSON-safe {"combined_score": ..., "sum_radii": ..., "certified": 0.0|1.0})
# combined_score is higher-is-better: the raw score for "maximize", 1/(1+s) for "minimize" (e.g. matmul rank);
# the raw score stays under the primary metric name. Rejections score 0.0.
# "packing/problem.toml" comes from `cupel-guard init packing --template circle-packing --items 26`:
# the item count lives in the contract (certification.expected_items), so no expected_items argument here.
evaluate = hardened_evaluator(
    "packing/problem.toml",
    engine="openevolve",
    sandbox_mode="container",  # OS-level Docker/Podman isolation on Linux hosts
    allow_repair=False,
)
metrics = evaluate("path/to/candidate_program.py")

# ShinkaEvolve native tuple contract (returns (metrics_dict, correct_bool))
evaluate_shinka = make_shinkaevolve_evaluator(
    "packing/problem.toml",
    sandbox_mode="container",
)
shinka_metrics, is_valid = evaluate_shinka("path/to/candidate_program.py")
```

---

## Architecture & Trust Boundaries

Enforced automatically on every push by AST fitness tests in [`tests/test_architecture.py`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/tests/test_architecture.py):

- **Zero external Python runtime dependencies:** `src/cupel` imports exclusively Python 3.11+ stdlib (driving optional `bwrap` or Docker/Podman binaries via `subprocess` for `bwrap`/`container` modes).
- **Strict trust boundaries:**
  - `cupel.models`, `cupel._primitives`, `cupel._notebook`, `cupel.protocols`: pure zero-I/O modules (no `os`, `subprocess`, network, or `exec`/`eval`); `cupel.protocols` defines `@runtime_checkable` plugin contracts (`CertificateBackend`, `ArtifactCertificateBackend`, `IsolationBackend`, `EvaluatorAdapter`, `FindingRule`).
  - `cupel.static_audit` (L1), `cupel.certifier` / `cupel.certifiers` (`interval`, `circle_packing`, `squares`, `tammes`, `cap_set`, `matmul_tensor`, `artifacts`, `notebook_audit`, plus the immutable `BUILTIN_CERTIFICATE_BACKENDS` registry the pipeline dispatches through), `cupel.spec_loader`, `cupel.metrics`: treat all target `.py`/`.ipynb`/`.toml` files as **untrusted text** — never execute candidate code or import `subprocess`/`pickle`/`importlib`/network modules.
  - `cupel._safe_io`: unified TOCTOU-hardened bounded reader (`O_NOFOLLOW | O_NONBLOCK | O_BINARY`, `ELOOP`, `fstat` + `S_ISREG`) shared by `runner`, `spec_loader`, `dynamic_audit`, and `redteam`, plus the atomic new-directory writer used by `cupel-guard init` (private `mkdtemp` staging, `O_CREAT | O_EXCL` files, one `rename` to publish; refuses existing files or non-empty directories, with the POSIX empty-directory replacement corner case and same-user parent-directory race boundary documented above).
  - `cupel.templates`: pure contract-first template rendering for `cupel-guard init` (no I/O); template parameters are validated by the target L3 backend itself.
  - `cupel.sandbox` & `cupel.runner` (L2): three-tier isolation backend (`subprocess` for process isolation only; `bwrap` [unreleased on `main`] for Linux-only rootless Bubblewrap `>= 0.8.0` namespaces with `--as-pid-1`, empty launch `env={}`, allowlisted read-only mounts, bounded pipe IPC with zero writable host inodes, `--size <bytes> --tmpfs /tmp`, `--remount-ro /`, session keyring isolation, and lowered `RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_FSIZE`/`RLIMIT_CPU`; `container` for OS-level OCI containment with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--memory`, `--pids-limit`, non-root `65534:65534`), bounded $O(1)$-RAM stream draining, JSON-only IPC (no `pickle`), and fail-closed `os._exit(0)` / `OverflowError` / `RecursionError` handling.
  - `cupel.pipeline` & `cupel.adapters`: composes `spec_loader → runner → host-side recomputation (C06) → registry-dispatched L3 certifier (C08)` with exact ULP repair budgets, no silent sandbox downgrade (`subprocess < bwrap < container`), and eager TOCTOU-immune adapters for OpenEvolve (`OpenEvolveAdapter`) and ShinkaEvolve (`ShinkaEvolveAdapter` / `make_shinkaevolve_evaluator`).
  - `cupel.overhead`: reproducible wall-clock latency benchmark (`cupel-guard bench-overhead`) comparing baseline in-process execution against `subprocess`, `bwrap`, and `container` isolation modes.
  - `cupel.redteam` (L4, strictly opt-in): zero-dependency stdlib OpenAI-compatible client (`https://` or loopback `http://`, redirects & link-local/unspecified IPs blocked, API keys scrubbed & never persisted or exposed to L2) + fail-closed `BudgetLedger` + deterministic L2 verification (`probe_custom_candidate`).
- **Structural quality gates:** `ruff` (`C901 <= 18`, `PERF`, `PIE`, `BLE`), `mypy`, `unittest`, AST barriers (function size `<= 125 LOC`, nesting `<= 4`, zero nested `ast.walk` loops, zero unbounded direct recursion, zero duplicate shared constants, mandatory `allow_nan=False` in CLI JSON outputs), line/branch coverage ratchets (`>= 90.0% / >= 81.0%`), and live Ubuntu 24.04 Linux `bwrap` + Docker escape-resistance CI in `.github/workflows/ci.yml` on this checkout (see [`scripts/quality-gate.ps1`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/scripts/quality-gate.ps1) and the `v0.4.0` workflow snapshot in [`.github/workflows/ci.yml`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/.github/workflows/ci.yml)).

---

## Vulnerability Taxonomy (v0)

CUPEL targets continuous-score Python evaluator failure modes where a candidate inflates a scalar objective or compromises the host:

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

See [`docs/problem-spec-v0.toml`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/docs/problem-spec-v0.toml) for the reference engine-neutral declarative contract.

---

## Development & Verification Workflow

CUPEL is developed using an internal **spec-driven, TDD-first multi-agent engineering workflow** backed by deterministic quality gates and independent read-only adversarial code review before changes land on `main`. The orchestration harness itself is kept private/local; all deterministic verification gates run openly via [`scripts/quality-gate.ps1`](https://github.com/Emanuxl19/cupel/blob/v0.4.0/scripts/quality-gate.ps1) and GitHub Actions CI.

## License

Code is licensed under [Apache-2.0](https://github.com/Emanuxl19/cupel/blob/v0.4.0/LICENSE).
