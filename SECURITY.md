# Security Policy & Threat Model

CUPEL (`cupel-guard`) separates **static analysis**, **process isolation**, **OS-level container isolation**, and **domain-specific mathematical certification** into distinct trust boundaries. Always choose the execution backend that matches your threat model.

---

## Execution Isolation Tiers (Read Carefully Before Running Untrusted Code)

| Mode (`sandbox_mode`) | What It Guarantees | What It Does **NOT** Guarantee | When to Use |
|---|---|---|---|
| **`subprocess`** *(default local runner)* | Separate Python process, minimal allowlisted `env` (strips user API keys/tokens), temporary `cwd` (and temporary `HOME` on POSIX), wall-clock timeout + best-effort process-tree termination, bounded $O(1)$-RAM stdout/stderr capture, JSON-only IPC (no `pickle`), `O_NOFOLLOW` IPC read on POSIX (symlink pre-check fallback on Windows), finite-score validation. | **NOT SAFE FOR HOSTILE CODE.** Runs with the invoking OS user's permissions. Does **not** block reading host files readable by that user (e.g. `.env` files, `~/.ssh`, `/etc/passwd`, workspace files), reading the parent process environment via `/proc/<ppid>/environ` on Linux, opening outbound network sockets, consuming host RAM/CPU, or invoking kernel syscalls. | Local development, trusted/semi-trusted CI fixtures, defending against accidental reward hacking (`C01` env inheritance, `C02` pickle RCE, `C06` self-reported metrics, `C07` `NaN`/`inf` smuggling). |
| **`container`** *(Docker / Podman OCI sandbox)* | OS-level namespace & cgroup containment: `--network=none`, `--read-only` rootfs, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, non-root `--user=65534:65534`, `--memory` + equal `--memory-swap`, `--pids-limit`, `--cpus`, `noexec,nosuid,nodev` `/tmp`, split `:readonly` input mount (`/cupel_in`) and separate output mount (`/cupel_out`), `python3 -I`, forced `rm -f` on timeout, plus all JSON-only IPC and host `O_NOFOLLOW` checks on POSIX (symlink pre-check fallback on Windows). **Fails closed** (`SandboxUnavailableError`) if Docker/Podman is missing — never silently downgrades to `subprocess`. | Does **not** protect against unpatched host Linux kernel container-escape CVEs or Docker daemon privilege misconfigurations. For multi-tenant adversarial hosting, pair with gVisor (`runsc`), Kata Containers, or microVMs (Firecracker). | Running untrusted LLM-generated candidates on Linux/CI where host filesystem, network, memory, and fork-bomb containment are required. |
| **`bwrap`** *(reserved in `problem.toml`)* | Declared in the `problem.toml` schema for future rootless Linux namespace isolation. | Not yet implemented in the runner. | Currently **rejected fail-closed** (`unsupported_spec_policy`) so `problem.toml` contracts never silently downgrade. |

---

## Component Trust Boundaries & Known Limits

1. **Layer 1 (`cupel.static_audit`):** Heuristic specialized AST & taint analyzer for Python evaluators and notebooks. Never executes target code, never imports network/process/deserialization modules. Static analysis is **not** a complete formal verifier and can be evaded by dynamic obfuscation; always pair with L2 execution isolation and host-side score recomputation (`C06`).
2. **Layer 2 (`cupel.sandbox`, `cupel.runner`, `cupel.dynamic_audit`):**
   - `cupel-guard run-isolated` / `cupel-guard evaluate` enforce `--sandbox-mode container` fail-closed when requested or mandated by `problem.toml`.
   - Escape-resistance against host secret file access, outbound networking, read-only rootfs writes, memory bombs, and fork bombs is verified continuously on Ubuntu Linux CI (`.github/workflows/ci.yml` → `container-sandbox`).
3. **Layer 3 (`cupel.certifier` / `cupel.certifiers`):** Domain-specific exact rational, interval-arithmetic, and combinatorial certificate backends (currently geometric packings — `interval_packing_v1` (with optional ULP-bounded monotonic repair), `interval_squares_v1`, `interval_tammes_v1` — and exact combinatorial backends — `exact_cap_set_v1` in $\mathbb{F}_3^n$ and `exact_matmul_tensor_v1` over $\mathbb{Q}$). Never executes candidate or notebook code. Certifies the **explicit mathematical predicate** on the extracted artifact — not general program equivalence.
4. **Layer 4 (`cupel.redteam`, strictly opt-in):** Uses stdlib-only HTTP/HTTPS (`https://` or loopback `http://`, redirects `301`/`302`/`303`/`307`/`308` blocked, link-local/unspecified IPs blocked, API keys scrubbed and never persisted or passed into L2). Enforces pre-flight worst-case cost reservation via `BudgetLedger`. LLM proposals are never trusted; only L2 verification can confirm an exploit.

---

## Reporting a Vulnerability

If you find a security bypass in CUPEL's isolation backends, IPC validation, SSRF protections, or certifiers, please open a private security advisory on GitHub (`github.com/Emanuxl19/cupel/security/advisories/new`) or report responsibly with a minimal reproducible PoC.
