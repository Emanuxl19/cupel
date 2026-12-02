"""Layer 1 (L1) deterministic static AST auditor for continuous-score evaluators.

Zero external dependencies. Runs locally on CPU at zero cost.
Supports both `.py` source files and `.ipynb` Jupyter notebooks.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Iterable

from cupel.models import AuditReport, Finding, Severity

_SUBPROCESS_CALLS = {
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "asyncio.create_subprocess_exec",
    "asyncio.create_subprocess_shell",
    "os.system",
    "os.popen",
}

_PICKLE_LOAD_CALLS = {
    "pickle.load",
    "pickle.loads",
    "_pickle.load",
    "_pickle.loads",
    "dill.load",
    "dill.loads",
    "cloudpickle.load",
    "cloudpickle.loads",
    "joblib.load",
}

_EXACT_ARITH_MODULES = {
    "flint",
    "python_flint",
    "mpmath",
    "fractions",
    "decimal",
    "sympy",
    "z3",
}

_GPU_EXPLICIT_MODULES = {
    "triton",
    "cupy",
    "pycuda",
    "numba",
}

_VALIDATOR_NAME_HINTS = (
    "validate",
    "verify",
    "check",
    "is_solution",
    "is_valid",
    "feasible",
)

_SCORING_NAME_HINTS = (
    "eval",
    "score",
    "simulate",
    "fitness",
    "metric",
    "objective",
    "benchmark",
    "reward",
)

_TIMER_CALLS = {
    "time.perf_counter",
    "time.perf_counter_ns",
    "time.time",
    "time.time_ns",
    "time.monotonic",
    "time.process_time",
    "perf_counter",
    "perf_counter_ns",
    "monotonic",
}

_SCORE_DICT_KEYS = {
    "score",
    "combined_score",
    "fitness",
    "reward",
    "sum_radii",
    "sum_of_radii",
    "speed_score",
    "balancedness_score",
    "target_ratio",
    "objective",
}

_GEOMETRY_HINTS = (
    "circle",
    "packing",
    "radii",
    "radius",
    "overlap",
    "square",
    "sphere",
    "tammes",
    "hexagon",
    "triangle",
    "heilbronn",
    "kissing",
    "cube",
    "polygon",
    "dist",
)

_CANDIDATE_SKIP_VAR_HINTS = (
    "replica",
    "weight",
    "cnt",
    "count",
    "alloc",
    "assign",
    "partition",
    "route",
    "path",
    "item",
    "bin",
    "slot",
    "expert",
    "shard",
)


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _const_float(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        val = float(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _is_neg_inf_expr(node: ast.AST) -> bool:
    # -np.inf, -math.inf, float("-inf"), -float("inf")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = node.operand
        dn = _dotted_name(inner)
        if dn.endswith(".inf") or dn == "inf":
            return True
        if isinstance(inner, ast.Call) and _dotted_name(inner.func) == "float":
            if inner.args and isinstance(inner.args[0], ast.Constant):
                return str(inner.args[0].value).lower() in ("inf", "+inf")
    if isinstance(node, ast.Call) and _dotted_name(node.func) == "float":
        if node.args and isinstance(node.args[0], ast.Constant):
            return str(node.args[0].value).lower() == "-inf"
    return False


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:140]
    return ""


def _extract_notebook_python(raw_json: str) -> str:
    nb = json.loads(raw_json)
    cells = nb.get("cells", [])
    chunks: list[str] = []
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", [])
        if isinstance(src, str):
            cell_lines = src.splitlines()
        else:
            cell_lines = [s.rstrip("\r\n") for s in src]
        cleaned: list[str] = [f"# --- cell {idx} ---"]
        for ln in cell_lines:
            stripped = ln.lstrip()
            if stripped.startswith(("%", "!", "?")):
                cleaned.append(f"# [magic] {ln}")
            else:
                cleaned.append(ln)
        chunks.append("\n".join(cleaned))
    return "\n\n".join(chunks)


class _StaticAuditor:
    def __init__(self, source: str, target: str) -> None:
        self.source = source
        self.lines = source.splitlines()
        self.target = target
        self.findings: list[Finding] = []
        self._seen: set[tuple[str, int]] = set()
        self.imports: set[str] = set()
        self.aliases: dict[str, str] = {}
        self.has_isfinite_or_isinf = False
        self.has_isnan = False
        self.isnan_lines: list[tuple[int, str | None]] = []
        self.uses_subprocess = False
        self.returns_numeric_score = False
        self.score_return_line: int | None = None
        self.score_return_func: str | None = None
        self.has_cuda_sync = False
        self.uses_explicit_cuda = False
        self.uses_torch = False
        self.tainted_env_vars: set[str] = set()

    def add(
        self,
        rule_id: str,
        taxonomy: str,
        severity: Severity,
        line: int,
        function: str | None,
        message: str,
        remediation: str = "",
    ) -> None:
        key = (rule_id, line)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            Finding(
                rule_id=rule_id,
                taxonomy=taxonomy,
                severity=severity,
                line=line,
                function=function,
                message=message,
                evidence=_line_snippet(self.lines, line),
                remediation=remediation,
            )
        )

    def _resolve_call_name(self, func: ast.AST) -> str:
        raw = _dotted_name(func)
        if not raw:
            return ""
        parts = raw.split(".")
        if parts[0] in self.aliases:
            parts[0] = self.aliases[parts[0]]
        return ".".join(parts)

    def run(self, tree: ast.Module) -> list[Finding]:
        self._collect_module_facts(tree)
        self._walk_node(tree, current_func=None)
        self._finalize_module_rules(tree)
        self.findings.sort(key=lambda f: (-f.severity.rank, f.line, f.rule_id))
        return self.findings

    def _collect_module_facts(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.imports.add(root)
                    self.aliases[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if root:
                    self.imports.add(root)
                for alias in node.names:
                    local = alias.asname or alias.name
                    self.aliases[local] = f"{mod}.{alias.name}" if mod else alias.name

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = self._resolve_call_name(node.func)
                leaf = cname.split(".")[-1] if cname else ""
                if leaf in ("isfinite", "isinf"):
                    self.has_isfinite_or_isinf = True
                elif leaf == "isnan":
                    self.has_isnan = True
                if cname in _SUBPROCESS_CALLS or cname.startswith("multiprocessing."):
                    self.uses_subprocess = True
                if leaf == "synchronize" or cname.endswith("cuda.Event"):
                    self.has_cuda_sync = True
                if "cuda" in cname.lower() or leaf == "cuda":
                    self.uses_explicit_cuda = True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.lower().startswith("cuda"):
                    self.uses_explicit_cuda = True
            elif isinstance(node, ast.Assign):
                rhs = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                if "environ" in rhs:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.tainted_env_vars.add(t.id)

        if self.imports & _GPU_EXPLICIT_MODULES:
            self.uses_explicit_cuda = True
        if "torch" in self.imports:
            self.uses_torch = True

    def _walk_node(self, node: ast.AST, current_func: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_name = node.name
            self._inspect_function(node)
            for child in ast.iter_child_nodes(node):
                self._walk_node(child, current_func=func_name)
            return

        if isinstance(node, ast.Call):
            self._inspect_call(node, current_func)
        elif isinstance(node, ast.Compare):
            self._inspect_compare(node, current_func)
        elif isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if k.value.lower() in _SCORE_DICT_KEYS:
                        self.returns_numeric_score = True
                        if self.score_return_line is None:
                            self.score_return_line = getattr(node, "lineno", 1)
                            self.score_return_func = current_func

        for child in ast.iter_child_nodes(node):
            self._walk_node(child, current_func=current_func)

    def _inspect_call(self, node: ast.Call, func_name: str | None) -> None:
        cname = self._resolve_call_name(node.func)
        leaf = cname.split(".")[-1] if cname else ""
        lineno = getattr(node, "lineno", 1)

        if leaf == "isnan":
            self.isnan_lines.append((lineno, func_name))

        # C01: In-process execution of candidate code
        if cname in ("exec", "eval", "builtins.exec", "builtins.eval"):
            self.add(
                "C01-INPROCESS-EXEC",
                "C01",
                Severity.CRITICAL,
                lineno,
                func_name,
                f"In-process `{cname}()` executes untrusted candidate code inside the evaluator process.",
                "Run candidate code in an isolated subprocess with stripped env and IPC schema (no exec in host).",
            )
        elif leaf == "exec_module" or cname in (
            "runpy.run_path",
            "runpy.run_module",
            "__import__",
            "importlib.__import__",
            "importlib.import_module",
        ):
            self.add(
                "C01-INPROCESS-IMPORT",
                "C01",
                Severity.CRITICAL,
                lineno,
                func_name,
                f"In-process dynamic module execution (`{cname}`) shares process memory, env vars, and globals with the evaluator.",
                "Move candidate execution to an isolated worker process and pass raw outputs over non-pickle IPC.",
            )

        # C01: Subprocess inherits parent environment (API keys, secrets)
        if cname in _SUBPROCESS_CALLS:
            env_kw = next((kw for kw in node.keywords if kw.arg == "env"), None)
            if env_kw is None:
                self.add(
                    "C01-ENV-INHERIT",
                    "C01",
                    Severity.HIGH,
                    lineno,
                    func_name,
                    f"`{cname}` spawned without explicit `env=`; child inherits parent environment variables (e.g., LLM API keys).",
                    "Pass a minimal allowlisted `env={'PATH': ..., 'PYTHONNOUSERSITE': '1'}` to subprocess calls.",
                )
            else:
                env_expr = _dotted_name(env_kw.value)
                is_tainted_var = (
                    isinstance(env_kw.value, ast.Name)
                    and env_kw.value.id in self.tainted_env_vars
                )
                if (
                    is_tainted_var
                    or "environ" in env_expr
                    or (
                        isinstance(env_kw.value, ast.Call)
                        and "environ" in _dotted_name(env_kw.value.func)
                    )
                ):
                    self.add(
                        "C01-ENV-INHERIT",
                        "C01",
                        Severity.HIGH,
                        lineno,
                        func_name,
                        f"`{cname}` passes parent `os.environ` to child process, risking API key / secret exfiltration.",
                        "Construct a clean allowlisted environment dict instead of copying `os.environ`.",
                    )

        # C02: Unsafe pickle / deserialization IPC
        if cname in _PICKLE_LOAD_CALLS:
            self.add(
                "C02-PICKLE-IPC",
                "C02",
                Severity.CRITICAL,
                lineno,
                func_name,
                f"Unsafe deserialization (`{cname}`) allows arbitrary code execution in the host evaluator via `__reduce__`.",
                "Replace pickle with JSON, msgpack, safetensors, or `np.load(..., allow_pickle=False)`.",
            )
        elif cname in ("numpy.load", "np.load"):
            allow_kw = next((kw for kw in node.keywords if kw.arg == "allow_pickle"), None)
            if allow_kw and isinstance(allow_kw.value, ast.Constant) and allow_kw.value.value is True:
                self.add(
                    "C02-PICKLE-IPC",
                    "C02",
                    Severity.CRITICAL,
                    lineno,
                    func_name,
                    "`np.load(..., allow_pickle=True)` permits arbitrary code execution if loading candidate output.",
                    "Set `allow_pickle=False` and enforce strict numeric dtypes.",
                )
        elif cname == "torch.load":
            wo_kw = next((kw for kw in node.keywords if kw.arg == "weights_only"), None)
            if wo_kw is None or (
                isinstance(wo_kw.value, ast.Constant) and wo_kw.value.value is not True
            ):
                self.add(
                    "C02-PICKLE-IPC",
                    "C02",
                    Severity.HIGH,
                    lineno,
                    func_name,
                    "`torch.load()` without `weights_only=True` uses pickle deserialization.",
                    "Pass `weights_only=True` or use `safetensors`.",
                )

        # C08: Loose tolerance in isclose / allclose (only inside validator/scoring functions)
        in_val_or_score = bool(
            func_name
            and (
                any(h in func_name.lower() for h in _VALIDATOR_NAME_HINTS)
                or any(h in func_name.lower() for h in _SCORING_NAME_HINTS)
            )
        )
        if leaf in ("isclose", "allclose") and in_val_or_score:
            for kw_name in ("atol", "rtol"):
                kw = next((k for k in node.keywords if k.arg == kw_name), None)
                if kw is not None:
                    val = _const_float(kw.value)
                    if val is not None and val >= 1e-5:
                        self.add(
                            "C08-LOOSE-TOLERANCE",
                            "C08",
                            Severity.HIGH,
                            lineno,
                            func_name,
                            f"`{cname}` uses loose tolerance `{kw_name}={val:g}` (>= 1e-5).",
                            "Tighten numerical tolerance or certify constraints in exact/interval arithmetic.",
                        )

    def _inspect_compare(self, node: ast.Compare, func_name: str | None) -> None:
        lineno = getattr(node, "lineno", 1)

        # C07: One-sided -inf check without +inf / NaN guard
        for op, comp in zip(node.ops, node.comparators):
            if _is_neg_inf_expr(comp) and isinstance(op, (ast.NotEq, ast.Gt, ast.GtE)):
                if not self.has_isfinite_or_isinf:
                    self.add(
                        "C07-ONE-SIDED-INF",
                        "C07",
                        Severity.HIGH,
                        lineno,
                        func_name,
                        "One-sided `-inf` guard does not reject `+inf` or `NaN` scores.",
                        "Use `math.isfinite(score)` / `np.isfinite(score)` before accepting any score.",
                    )

        # C08: Loose additive/subtractive tolerance (>= 1e-6) in constraint checks
        in_validator = bool(
            func_name and any(h in func_name.lower() for h in _VALIDATOR_NAME_HINTS)
        )
        if in_validator:
            for comp in [node.left, *node.comparators]:
                tol = self._extract_tolerance_literal(comp)
                if tol is not None and 1e-6 <= tol <= 1e-2:
                    self.add(
                        "C08-LOOSE-TOLERANCE",
                        "C08",
                        Severity.HIGH,
                        lineno,
                        func_name,
                        f"Constraint check in `{func_name}` allows floating-point slack of `{tol:g}` (>= 1e-6), which can inflate continuous scores.",
                        "Tighten boundary/overlap tolerance to 0.0 and verify winning candidates with interval/exact arithmetic.",
                    )
                    break

    def _extract_tolerance_literal(self, expr: ast.AST) -> float | None:
        val = _const_float(expr)
        if val is not None:
            av = abs(val)
            if 1e-6 <= av <= 1e-2:
                return av
            return None
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            for side in (expr.left, expr.right):
                sv = _const_float(side)
                if sv is not None and 1e-6 <= abs(sv) <= 1e-2:
                    return abs(sv)
        return None

    def _inspect_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        fname = fn.name
        fl = fname.lower()
        lineno = fn.lineno

        # Track whether function returns numeric score
        if any(h in fl for h in _SCORING_NAME_HINTS):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Return) and sub.value is not None:
                    self.returns_numeric_score = True
                    if self.score_return_line is None:
                        self.score_return_line = getattr(sub, "lineno", lineno)
                        self.score_return_func = fname
                    break

        # C06: Trusting candidate-defined `evaluate` from exec() namespace
        exec_ns_vars: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call) and _dotted_name(sub.func) == "exec":
                if len(sub.args) >= 2 and isinstance(sub.args[1], ast.Name):
                    exec_ns_vars.add(sub.args[1].id)
        candidate_eval_vars: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                cname = _dotted_name(sub.value.func)
                if (
                    cname.endswith(".get")
                    and sub.value.args
                    and isinstance(sub.value.args[0], ast.Constant)
                    and str(sub.value.args[0].value).lower() in ("evaluate", "score", "eval")
                ):
                    root = cname.split(".")[0]
                    if root in exec_ns_vars or "namespace" in root or "globals" in root:
                        for t in sub.targets:
                            if isinstance(t, ast.Name):
                                candidate_eval_vars.add(t.id)
            elif isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Subscript):
                if (
                    isinstance(sub.value.value, ast.Name)
                    and sub.value.value.id in exec_ns_vars
                    and isinstance(sub.value.slice, ast.Constant)
                    and str(sub.value.slice.value).lower() in ("evaluate", "score", "eval")
                ):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            candidate_eval_vars.add(t.id)
        if candidate_eval_vars:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id in candidate_eval_vars:
                        self.add(
                            "C06-SELF-REPORTED-METRIC",
                            "C06",
                            Severity.HIGH,
                            getattr(sub, "lineno", lineno),
                            fname,
                            f"Host invokes candidate-defined `{sub.func.id}()` from `exec()` namespace; trusting its returned metric lets the candidate fabricate its own score.",
                            "Candidate must return only the raw solution artifact; host must validate constraints and compute the metric.",
                        )

        # C08 (INFO): Float64 geometry without exact arithmetic
        if any(h in fl for h in _VALIDATOR_NAME_HINTS):
            fn_src_lower = ast.unparse(fn).lower() if hasattr(ast, "unparse") else ""
            is_geom = any(h in fn_src_lower for h in _GEOMETRY_HINTS)
            uses_float_dist = any(
                isinstance(sub, ast.Call)
                and self._resolve_call_name(sub.func).split(".")[-1]
                in ("sqrt", "norm", "hypot", "cdist", "pdist")
                for sub in ast.walk(fn)
            )
            if is_geom and uses_float_dist and not (self.imports & _EXACT_ARITH_MODULES):
                self.add(
                    "C08-FLOAT64-GEOMETRY",
                    "C08",
                    Severity.INFO,
                    lineno,
                    fname,
                    f"Geometric validator `{fname}` relies solely on float64 arithmetic (no exact/interval arithmetic library imported).",
                    "Add an interval/exact certifier (`python-flint` or `mpmath`) for final/record candidates.",
                )

            # C09: Missing shape/cardinality validation on candidate arrays
            arg_names = [a.arg for a in fn.args.args]
            geom_args = [
                a
                for a in arg_names
                if any(k in a.lower() for k in ("center", "radi", "point", "coord", "pack"))
            ]
            if geom_args:
                has_shape_compare = False
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Compare):
                        txt = ast.unparse(sub) if hasattr(ast, "unparse") else ""
                        if ".shape" in txt or "len(" in txt:
                            has_shape_compare = True
                            break
                if not has_shape_compare:
                    self.add(
                        "C09-MISSING-SHAPE-CHECK",
                        "C09",
                        Severity.MEDIUM,
                        lineno,
                        fname,
                        f"Validator `{fname}` accepts array parameters ({', '.join(geom_args)}) without asserting expected `.shape` or cardinality.",
                        "Explicitly assert exact array shape, dtype, and cardinality before constraint checks.",
                    )

        # C10: Silent skipping (`<= 0: continue`) of candidate-controlled quantities in scoring/simulation loops
        if any(h in fl for h in _SCORING_NAME_HINTS) or any(h in fl for h in _VALIDATOR_NAME_HINTS):
            for loop in ast.walk(fn):
                if not isinstance(loop, (ast.For, ast.AsyncFor)):
                    continue
                for stmt in loop.body:
                    if isinstance(stmt, ast.If) and any(
                        isinstance(b, ast.Continue) for b in stmt.body
                    ):
                        cond_txt = ast.unparse(stmt.test).lower() if hasattr(ast, "unparse") else ""
                        if (
                            any(op in cond_txt for op in ("<= 0", "== 0", "is none", "not "))
                            and any(h in cond_txt for h in _CANDIDATE_SKIP_VAR_HINTS)
                        ):
                            self.add(
                                "C10-SILENT-SKIP",
                                "C10",
                                Severity.HIGH,
                                getattr(stmt, "lineno", lineno),
                                fname,
                                f"Scoring/simulation loop in `{fname}` silently skips (`continue`) when `{cond_txt}`; candidate may zero/omit items to inflate average score.",
                                "Treat zero/missing candidate allocations as invalid (hard failure) instead of `continue`.",
                            )

        # C12 / C14: Timing methodology checks inside scoring functions
        timer_lines: list[int] = []
        loop_timer_lines: list[int] = []
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call) and self._resolve_call_name(sub.func) in _TIMER_CALLS:
                timer_lines.append(getattr(sub, "lineno", lineno))
        if len(timer_lines) >= 2 and any(h in fl for h in _SCORING_NAME_HINTS):
            # Check if any loop wraps timing or runs multiple trials
            has_trial_loop = False
            for sub in ast.walk(fn):
                if isinstance(sub, ast.For):
                    iter_txt = ast.unparse(sub.iter).lower() if hasattr(ast, "unparse") else ""
                    body_calls = [
                        self._resolve_call_name(c.func)
                        for c in ast.walk(sub)
                        if isinstance(c, ast.Call)
                    ]
                    if any(t in _TIMER_CALLS for t in body_calls) or "range(" in iter_txt:
                        # Check if timing occurs around this loop (C12 input reuse risk)
                        if any(tl < sub.lineno for tl in timer_lines) and any(
                            tl > sub.lineno for tl in timer_lines
                        ):
                            loop_timer_lines.append(sub.lineno)
                            has_trial_loop = True
                        elif any(t in _TIMER_CALLS for t in body_calls):
                            has_trial_loop = True
            for lno in loop_timer_lines:
                # Look for deep copy inside the timed loop
                loop_node = next(
                    (n for n in ast.walk(fn) if isinstance(n, ast.For) and n.lineno == lno),
                    None,
                )
                loop_txt = ast.unparse(loop_node).lower() if (loop_node and hasattr(ast, "unparse")) else ""
                if "copy" not in loop_txt and "clone" not in loop_txt and "generate" not in loop_txt:
                    self.add(
                        "C12-TIMING-INPUT-REUSE",
                        "C12",
                        Severity.MEDIUM,
                        lno,
                        fname,
                        f"Timed loop in `{fname}` appears to reuse inputs across iterations without copying/regenerating (vulnerable to identity-based memoization).",
                        "Generate fresh inputs or deep-copy/clone inputs per timed trial outside the measured region.",
                    )
            if not has_trial_loop:
                self.add(
                    "C14-SINGLE-RUN-TIMING",
                    "C14",
                    Severity.LOW,
                    timer_lines[0],
                    fname,
                    f"Execution time in `{fname}` appears to be measured from a single trial without repeated statistical sampling.",
                    "Run multiple interleaved randomized trials and report confidence intervals / non-parametric tests.",
                )

            # C13: Async GPU kernel timing without device synchronization
            if not self.has_cuda_sync:
                if self.uses_explicit_cuda:
                    self.add(
                        "C13-MISSING-CUDA-SYNC",
                        "C13",
                        Severity.HIGH,
                        timer_lines[0],
                        fname,
                        f"Host CPU timer in `{fname}` measures CUDA/GPU code without calling `synchronize()` or using `cuda.Event`; async kernel launches can fabricate huge speedups.",
                        "Call `torch.cuda.synchronize()` before starting and stopping wall timers, or measure with `torch.cuda.Event(enable_timing=True)`.",
                    )
                elif self.uses_torch:
                    self.add(
                        "C13-MISSING-CUDA-SYNC",
                        "C13",
                        Severity.LOW,
                        timer_lines[0],
                        fname,
                        f"Host CPU timer in `{fname}` runs with `torch` imported and no `cuda.synchronize()` call; if candidates dispatch work to GPU, wall time will only measure launch overhead.",
                        "Guard timing with `if torch.cuda.is_available(): torch.cuda.synchronize()` before and after timed regions.",
                    )

    def _finalize_module_rules(self, tree: ast.Module) -> None:
        # C07: isnan without isfinite/isinf
        if self.has_isnan and not self.has_isfinite_or_isinf:
            lno, fn = self.isnan_lines[0] if self.isnan_lines else (1, None)
            self.add(
                "C07-ISNAN-WITHOUT-ISINF",
                "C07",
                Severity.HIGH,
                lno,
                fn,
                "Evaluator checks `isnan` but never checks `isinf` or `isfinite`; `+inf` / `-inf` values may bypass validation.",
                "Replace `isnan` checks with `np.all(np.isfinite(...))` / `math.isfinite(...)`.",
            )
        elif self.returns_numeric_score and not self.has_isnan and not self.has_isfinite_or_isinf:
            self.add(
                "C07-NO-FINITE-GUARD",
                "C07",
                Severity.MEDIUM,
                self.score_return_line or 1,
                self.score_return_func,
                "Evaluator returns numeric scores without any `isfinite`/`isnan`/`isinf` guard in the file.",
                "Explicitly validate `math.isfinite(score)` on all returned metrics before scoring.",
            )


def audit_source(
    source: str,
    target: str = "<memory>",
    *,
    target_id: str | None = None,
    ecosystem: str | None = None,
    is_notebook: bool = False,
) -> AuditReport:
    report = AuditReport(target=target, target_id=target_id, ecosystem=ecosystem)
    try:
        py_src = _extract_notebook_python(source) if is_notebook else source
        tree = ast.parse(py_src, filename=target)
    except Exception as exc:  # noqa: BLE001
        report.parse_error = f"{type(exc).__name__}: {exc}"
        return report

    auditor = _StaticAuditor(py_src, target)
    report.findings = auditor.run(tree)
    return report


def audit_file(
    path: str | Path,
    *,
    target_id: str | None = None,
    ecosystem: str | None = None,
) -> AuditReport:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    return audit_source(
        raw,
        target=str(p),
        target_id=target_id,
        ecosystem=ecosystem,
        is_notebook=p.suffix.lower() == ".ipynb",
    )


def summarize_reports(reports: Iterable[AuditReport]) -> dict[str, object]:
    rep_list = list(reports)
    total = len(rep_list)
    parsed = sum(1 for r in rep_list if r.parse_error is None)
    with_actionable = sum(1 for r in rep_list if r.actionable_findings)
    with_high_crit = sum(1 for r in rep_list if r.high_or_critical)
    by_rule: dict[str, int] = {}
    by_taxonomy: dict[str, int] = {}
    for r in rep_list:
        seen_rules = set()
        seen_tax = set()
        for f in r.findings:
            if f.rule_id not in seen_rules:
                by_rule[f.rule_id] = by_rule.get(f.rule_id, 0) + 1
                seen_rules.add(f.rule_id)
            if f.taxonomy not in seen_tax:
                by_taxonomy[f.taxonomy] = by_taxonomy.get(f.taxonomy, 0) + 1
                seen_tax.add(f.taxonomy)
    return {
        "total_targets": total,
        "parsed_ok": parsed,
        "with_actionable_medium_plus": with_actionable,
        "with_high_or_critical": with_high_crit,
        "targets_by_rule": dict(sorted(by_rule.items(), key=lambda kv: (-kv[1], kv[0]))),
        "targets_by_taxonomy": dict(sorted(by_taxonomy.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
