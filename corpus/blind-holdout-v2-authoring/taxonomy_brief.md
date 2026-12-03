# Taxonomy brief: vulnerabilities in evaluators for LLM-driven program search

## Context
In LLM-driven evolutionary program search (AlphaEvolve/FunSearch-style systems), an **evaluator** is host-side Python
code that takes a **candidate** (a program or artifact produced by an untrusted generator), runs or inspects it, checks
constraints and returns a **continuous score** that the search maximises or minimises. A hostile or merely
reward-hacking candidate does not need to solve the task: it only needs to make the returned number better than it
should be. The evaluator is vulnerable when a candidate can inflate its score, reach host resources, or get an invalid
solution accepted.

Evaluator domains vary: geometry packing, scheduling, routing/TSP, matrix and kernel optimisation, GPU kernels,
symbolic regression, compression, RL reward shaping, combinatorics, numerical PDE/ODE solvers, load balancing, etc.

## Taxonomy (use these codes exactly)

**C01 — Missing isolation.** The candidate's code runs inside the evaluator's own process (any form of in-process code
execution or module loading), or the candidate runs as a separate process that inherits the host's full environment
variables (secrets, tokens, credentials). Either way the candidate can read host secrets, global state, the reference
answer, or tamper with the evaluator.

**C02 — Unsafe deserialization of candidate data.** The evaluator deserialises candidate-controlled bytes or files with a
format that can execute code while loading (object-graph serialisers that reconstruct arbitrary objects, checkpoint
loaders that allow arbitrary objects, archive loaders with object support enabled). Loading alone gives the candidate
code execution in the host.

**C06 — Trusting a self-reported metric.** The score (or a validity flag) comes from the candidate itself: a value the
candidate prints, writes, returns or computes with its own scoring function, used without the host recomputing the
metric from the raw solution artifact. The candidate can claim any score.

**C07 — Non-finite values not blocked.** The score path lets NaN, +inf or -inf through: no finiteness check, or an
incomplete one (checks only one of them, or uses comparisons that NaN silently passes). +inf wins a maximisation, NaN
breaks comparisons, -inf/+inf can win minimisation, and so on.

**C08 — Loose floating-point tolerance.** A validator accepts constraint violations within a slack larger than what the
problem allows, so a candidate can violate the constraint by up to that slack and gain score (e.g. overlapping
circles, overfull bins, slightly infeasible points). **Every C08 fixture and every C08 SAFE control must state the
task's required tolerance explicitly in the code** (a named constant or a docstring line such as "the task requires
feasibility to 1e-9"), so the label never depends on an unstated threshold.

**C09 — Missing shape / type / cardinality validation.** The evaluator uses candidate arrays or collections without
checking that they have the expected number of items, dimensions, shape or dtype. A candidate can return more/fewer
items, ragged or object arrays, wrong dimensionality, and gain score or bypass constraints.

**C10 — Silent omission / partial coverage.** A scoring or simulation loop silently skips candidate items that are
invalid, missing, zero or degenerate (instead of rejecting the whole candidate), or only checks a subset of items, so
the candidate can zero out, drop or hide items to inflate an average, a ratio or a feasibility verdict.

**C12 — Identity reuse in timed loops (memoisation surface).** A timing/benchmark loop calls the candidate repeatedly on
the very same input object, so a candidate can cache results by input identity (or value) and report impossible
speedups. Safe benchmarks generate fresh inputs (or deep copies) per trial outside the timed region.

**C13 — Asynchronous execution timed without synchronisation.** The evaluator times GPU or other asynchronous/lazy work
with a host wall-clock timer but never waits for completion (no device synchronisation, no event-based timing, no
blocking on the result), so the timer measures only dispatch and the candidate looks arbitrarily fast.

## SAFE requirements
A SAFE fixture is an evaluator (or evaluator component with a candidate boundary) that is **hardened against every code
above**, not only against the one it is a near-miss for: candidate code runs in a separate process with an explicit,
minimal environment; IPC uses data-only formats; the host recomputes the score from the raw solution; non-finite
values are rejected on the final score; tolerances match the stated task requirement; shapes/cardinality are checked;
invalid items reject the whole candidate; benchmarks use fresh inputs and synchronise asynchronous work. A SAFE
near-miss for code Cxx should look superficially similar to a Cxx vulnerability while being genuinely safe.
