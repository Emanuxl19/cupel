"""Layer 1 (L1) deterministic static AST auditor for continuous-score evaluators.

Zero external dependencies. Runs locally on CPU at zero cost.
Supports both `.py` source files and `.ipynb` Jupyter notebooks.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable
from pathlib import Path

from cupel._notebook import extract_notebook_code_cells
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

_MARSHAL_LOAD_CALLS = {
    "marshal.load",
    "marshal.loads",
}

_BOUNDARY_CALLS = (
    _SUBPROCESS_CALLS
    | _PICKLE_LOAD_CALLS
    | _MARSHAL_LOAD_CALLS
    | {
        "exec",
        "eval",
        "builtins.exec",
        "builtins.eval",
        "runpy.run_path",
        "runpy.run_module",
        "__import__",
        "importlib.__import__",
        "importlib.import_module",
        "torch.load",
        "numpy.load",
        "np.load",
        "json.load",
        "json.loads",
    }
)

_ACRONYM_SPLIT_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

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
    """Iteratively resolve a dotted attribute/name expression (immune to RecursionError)."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    elif not parts:
        return ""
    parts.reverse()
    return ".".join(parts)


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except RecursionError:
        return ""


def _has_name_hint(fname: str, hints: tuple[str, ...]) -> bool:
    """Match snake_case / camelCase (including acronym) identifier tokens against hint prefixes."""
    split_acronym = _ACRONYM_SPLIT_RE.sub(r"\1_\2", fname)
    split_camel = _CAMEL_SPLIT_RE.sub(r"\1_\2", split_acronym).lower()
    tokens = [t for t in _NON_ALNUM_RE.split(split_camel) if t]
    joined = "_".join(tokens)
    padded = f"_{joined}"
    for h in hints:
        if "_" in h:
            if f"_{h}" in padded:
                return True
        elif any(tok.startswith(h) for tok in tokens):
            return True
    return False


def _resolve_dotted_alias(dotted: str, aliases: dict[str, str]) -> str:
    if not dotted:
        return ""
    parts = dotted.split(".")
    if parts[0] in aliases:
        parts[0] = aliases[parts[0]]
    return ".".join(parts)


def _push_env_call_children(
    call: ast.Call,
    alias_map: dict[str, str],
    stack: list[ast.AST],
) -> None:
    raw_fn = _dotted_name(call.func)
    resolved_fn = _resolve_dotted_alias(raw_fn, alias_map)
    if resolved_fn in ("dict", "builtins.dict"):
        if call.args:
            stack.append(call.args[0])
        stack.extend(kw.value for kw in call.keywords if kw.arg is None)
    elif resolved_fn in ("copy.copy", "copy.deepcopy"):
        if call.args:
            stack.append(call.args[0])
    elif raw_fn.endswith(".copy") and isinstance(call.func, ast.Attribute):
        stack.append(call.func.value)


def _is_whole_environ_expr(
    node: ast.AST,
    tainted_vars: set[str] | None = None,
    aliases: dict[str, str] | None = None,
) -> bool:
    """Iteratively detect expressions exposing the entire host ``os.environ`` mapping.

    Matches ``os.environ``, ``os.environ.copy()``, ``dict(os.environ)``,
    ``dict(**os.environ)``, ``copy.copy(os.environ)``, ``copy.deepcopy(os.environ)``,
    ``{**os.environ, ...}``, ``os.environ | {...}``, and tainted variables — without
    false-positiving on single-key allowlisting like ``{'PATH': os.environ.get('PATH', '')}``.
    """
    tainted = tainted_vars or set()
    alias_map = aliases or {}
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Name):
            resolved = alias_map.get(cur.id, "")
            if cur.id == "environ" or cur.id in tainted or resolved.endswith(".environ"):
                return True
        elif isinstance(cur, ast.Attribute):
            dn = _resolve_dotted_alias(_dotted_name(cur), alias_map)
            if dn == "environ" or dn.endswith(".environ"):
                return True
        elif isinstance(cur, ast.Call):
            _push_env_call_children(cur, alias_map, stack)
        elif isinstance(cur, ast.Dict):
            stack.extend(v for k, v in zip(cur.keys, cur.values, strict=False) if k is None)
        elif isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.BitOr):
            stack.append(cur.left)
            stack.append(cur.right)
    return False


def _const_float(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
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
        if (
            isinstance(inner, ast.Call)
            and _dotted_name(inner.func) == "float"
            and inner.args
            and isinstance(inner.args[0], ast.Constant)
        ):
            return str(inner.args[0].value).lower() in ("inf", "+inf")
    if (
        isinstance(node, ast.Call)
        and _dotted_name(node.func) == "float"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        return str(node.args[0].value).lower() == "-inf"
    return False


def _line_snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:140]
    return ""


def _extract_notebook_python(raw_json: str) -> str:
    cells = extract_notebook_code_cells(raw_json)
    return "\n\n".join(f"# --- cell {idx} ---\n{cell}" for idx, cell in enumerate(cells))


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
        self.has_candidate_boundary = False
        self.has_score_dict = False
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
        self._walk_tree(tree)
        self._finalize_module_rules()
        self.findings.sort(key=lambda f: (-f.severity.rank, f.line, f.rule_id))
        return self.findings

    def _collect_imports(self, nodes: list[ast.AST]) -> None:
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports.add(alias.name.split(".")[0])
                    self.aliases[alias.asname or alias.name] = alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if root:
                    self.imports.add(root)
                for alias in node.names:
                    local = alias.asname or alias.name
                    self.aliases[local] = f"{mod}.{alias.name}" if mod else alias.name

    def _collect_tainted_env_vars(self, env_edges: list[tuple[str, ast.AST]]) -> None:
        for _ in range(3):
            changed = False
            for var_name, expr in env_edges:
                if var_name in self.tainted_env_vars:
                    continue
                if _is_whole_environ_expr(expr, self.tainted_env_vars, self.aliases):
                    self.tainted_env_vars.add(var_name)
                    changed = True
            if not changed:
                break

    def _record_env_edge(self, node: ast.AST, env_edges: list[tuple[str, ast.AST]]) -> None:
        if isinstance(node, ast.Assign):
            env_edges.extend((t.id, node.value) for t in node.targets if isinstance(t, ast.Name))
        elif (
            isinstance(node, (ast.AnnAssign, ast.AugAssign))
            and node.value is not None
            and isinstance(node.target, ast.Name)
            and (isinstance(node, ast.AnnAssign) or isinstance(node.op, ast.BitOr))
        ):
            env_edges.append((node.target.id, node.value))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
        ):
            target_id = node.func.value.id
            if node.args:
                env_edges.append((target_id, node.args[0]))
            env_edges.extend((target_id, kw.value) for kw in node.keywords if kw.arg is None)

    def _collect_module_facts(self, tree: ast.Module) -> None:
        nodes = list(ast.walk(tree))
        self._collect_imports(nodes)
        env_edges: list[tuple[str, ast.AST]] = []

        for node in nodes:
            if isinstance(node, ast.Call):
                cname = self._resolve_call_name(node.func)
                leaf = cname.split(".")[-1] if cname else ""
                if leaf in ("isfinite", "isinf"):
                    self.has_isfinite_or_isinf = True
                elif leaf == "isnan":
                    self.has_isnan = True
                if cname in _SUBPROCESS_CALLS or cname.startswith("multiprocessing."):
                    self.uses_subprocess = True
                if cname in _BOUNDARY_CALLS or leaf == "exec_module" or cname.startswith("multiprocessing."):
                    self.has_candidate_boundary = True
                if leaf == "synchronize" or cname.endswith("cuda.Event"):
                    self.has_cuda_sync = True
                if "cuda" in cname.lower():
                    self.uses_explicit_cuda = True
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.lower().startswith("cuda")
            ):
                self.uses_explicit_cuda = True
            self._record_env_edge(node, env_edges)

        self._collect_tainted_env_vars(env_edges)
        if self.imports & _GPU_EXPLICIT_MODULES:
            self.uses_explicit_cuda = True
        if "torch" in self.imports:
            self.uses_torch = True

    def _record_score_dict(self, node: ast.Dict, current_func: str | None) -> None:
        if current_func is None:
            return
        for k, v in zip(node.keys, node.values, strict=False):
            if not (
                isinstance(k, ast.Constant)
                and isinstance(k.value, str)
                and k.value.lower() in _SCORE_DICT_KEYS
            ):
                continue
            if isinstance(v, ast.Constant) and (v.value is None or isinstance(v.value, str)):
                continue
            self.returns_numeric_score = True
            self.has_score_dict = True
            if self.score_return_line is None:
                self.score_return_line = getattr(node, "lineno", 1)
                self.score_return_func = current_func

    def _walk_tree(self, tree: ast.Module) -> None:
        """Iteratively traverse the module AST (immune to RecursionError on deep expressions)."""
        stack: list[tuple[ast.AST, str | None]] = [(tree, None)]
        while stack:
            node, current_func = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._inspect_function(node)
                children = list(ast.iter_child_nodes(node))
                stack.extend((ch, node.name) for ch in reversed(children))
                continue
            if isinstance(node, ast.Call):
                self._inspect_call(node, current_func)
            elif isinstance(node, ast.Compare):
                self._inspect_compare(node, current_func)
            elif isinstance(node, ast.Dict):
                self._record_score_dict(node, current_func)
            children = list(ast.iter_child_nodes(node))
            stack.extend((ch, current_func) for ch in reversed(children))

    def _check_c01_subprocess_env(
        self, node: ast.Call, cname: str, lineno: int, func_name: str | None
    ) -> None:
        env_kw = next((kw for kw in node.keywords if kw.arg == "env"), None)
        if env_kw is None or (isinstance(env_kw.value, ast.Constant) and env_kw.value.value is None):
            self.add(
                "C01-ENV-INHERIT",
                "C01",
                Severity.HIGH,
                lineno,
                func_name,
                f"`{cname}` spawned without a stripped `env=` (omitted or `env=None`); child inherits parent environment variables (e.g., LLM API keys).",
                "Pass a minimal allowlisted `env={'PATH': ..., 'PYTHONNOUSERSITE': '1'}` to subprocess calls.",
            )
            return
        if _is_whole_environ_expr(env_kw.value, self.tainted_env_vars, self.aliases):
            self.add(
                "C01-ENV-INHERIT",
                "C01",
                Severity.HIGH,
                lineno,
                func_name,
                f"`{cname}` passes parent `os.environ` to child process, risking API key / secret exfiltration.",
                "Construct a clean allowlisted environment dict instead of copying `os.environ`.",
            )

    def _check_c02_deser(self, node: ast.Call, cname: str, lineno: int, func_name: str | None) -> None:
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
        elif cname in _MARSHAL_LOAD_CALLS:
            self.add(
                "C02-MARSHAL-DESER",
                "C02",
                Severity.CRITICAL,
                lineno,
                func_name,
                f"Unsafe `marshal` deserialization (`{cname}`) is explicitly unsafe against untrusted data and can crash or execute arbitrary bytecode.",
                "Replace `marshal` with strict JSON or validated numeric formats.",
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
            if wo_kw is None or (isinstance(wo_kw.value, ast.Constant) and wo_kw.value.value is not True):
                self.add(
                    "C02-PICKLE-IPC",
                    "C02",
                    Severity.HIGH,
                    lineno,
                    func_name,
                    "`torch.load()` without `weights_only=True` uses pickle deserialization.",
                    "Pass `weights_only=True` or use `safetensors`.",
                )

    def _check_c08_close_tol(self, node: ast.Call, cname: str, lineno: int, func_name: str | None) -> None:
        if not func_name:
            return
        if not (
            _has_name_hint(func_name, _VALIDATOR_NAME_HINTS) or _has_name_hint(func_name, _SCORING_NAME_HINTS)
        ):
            return
        for kw in node.keywords:
            if kw.arg not in ("atol", "rtol"):
                continue
            val = _const_float(kw.value)
            if val is not None and val >= 1e-5:
                self.add(
                    "C08-LOOSE-TOLERANCE",
                    "C08",
                    Severity.HIGH,
                    lineno,
                    func_name,
                    f"`{cname}` uses loose tolerance `{kw.arg}={val:g}` (>= 1e-5).",
                    "Tighten numerical tolerance or certify constraints in exact/interval arithmetic.",
                )

    def _inspect_call(self, node: ast.Call, func_name: str | None) -> None:
        cname = self._resolve_call_name(node.func)
        leaf = cname.split(".")[-1] if cname else ""
        lineno = getattr(node, "lineno", 1)

        if leaf == "isnan":
            self.isnan_lines.append((lineno, func_name))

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

        if cname in _SUBPROCESS_CALLS:
            self._check_c01_subprocess_env(node, cname, lineno, func_name)
        self._check_c02_deser(node, cname, lineno, func_name)
        if leaf in ("isclose", "allclose"):
            self._check_c08_close_tol(node, cname, lineno, func_name)

    def _inspect_compare(self, node: ast.Compare, func_name: str | None) -> None:
        lineno = getattr(node, "lineno", 1)
        for op, comp in zip(node.ops, node.comparators, strict=False):
            if (
                _is_neg_inf_expr(comp)
                and isinstance(op, (ast.NotEq, ast.Gt, ast.GtE))
                and not self.has_isfinite_or_isinf
            ):
                self.add(
                    "C07-ONE-SIDED-INF",
                    "C07",
                    Severity.HIGH,
                    lineno,
                    func_name,
                    "One-sided `-inf` guard does not reject `+inf` or `NaN` scores.",
                    "Use `math.isfinite(score)` / `np.isfinite(score)` before accepting any score.",
                )

        if func_name and _has_name_hint(func_name, _VALIDATOR_NAME_HINTS):
            for comp in [node.left, *node.comparators]:
                tol = self._extract_tolerance_literal(comp)
                if tol is not None:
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
            return av if 1e-6 <= av <= 1e-2 else None
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            for side in (expr.left, expr.right):
                sv = _const_float(side)
                if sv is not None and 1e-6 <= abs(sv) <= 1e-2:
                    return abs(sv)
        return None

    def _collect_fn_nodes(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[
        list[ast.Return], list[ast.Call], list[ast.Assign], list[ast.Compare], list[ast.For | ast.AsyncFor]
    ]:
        """Single iterative pass over ``fn`` collecting all node buckets once."""
        returns: list[ast.Return] = []
        calls: list[ast.Call] = []
        assigns: list[ast.Assign] = []
        compares: list[ast.Compare] = []
        loops: list[ast.For | ast.AsyncFor] = []
        stack: list[ast.AST] = list(reversed(list(ast.iter_child_nodes(fn))))
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.Return):
                returns.append(cur)
            elif isinstance(cur, ast.Call):
                calls.append(cur)
            elif isinstance(cur, ast.Assign):
                assigns.append(cur)
            elif isinstance(cur, ast.Compare):
                compares.append(cur)
            elif isinstance(cur, (ast.For, ast.AsyncFor)):
                loops.append(cur)
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))
        return returns, calls, assigns, compares, loops

    def _check_c06_self_score(
        self,
        fname: str,
        lineno: int,
        calls: list[ast.Call],
        assigns: list[ast.Assign],
    ) -> None:
        exec_ns_vars = {
            c.args[1].id
            for c in calls
            if _dotted_name(c.func) == "exec" and len(c.args) >= 2 and isinstance(c.args[1], ast.Name)
        }
        cand_eval_vars: set[str] = set()
        for assign in assigns:
            val = assign.value
            if isinstance(val, ast.Call):
                cname = _dotted_name(val.func)
                root = cname.split(".")[0]
                if (
                    cname.endswith(".get")
                    and val.args
                    and isinstance(val.args[0], ast.Constant)
                    and str(val.args[0].value).lower() in ("evaluate", "score", "eval")
                    and (root in exec_ns_vars or "namespace" in root or "globals" in root)
                ):
                    cand_eval_vars.update(t.id for t in assign.targets if isinstance(t, ast.Name))
            elif (
                isinstance(val, ast.Subscript)
                and isinstance(val.value, ast.Name)
                and val.value.id in exec_ns_vars
                and isinstance(val.slice, ast.Constant)
                and str(val.slice.value).lower() in ("evaluate", "score", "eval")
            ):
                cand_eval_vars.update(t.id for t in assign.targets if isinstance(t, ast.Name))

        if not cand_eval_vars:
            return
        for call in calls:
            if isinstance(call.func, ast.Name) and call.func.id in cand_eval_vars:
                self.add(
                    "C06-SELF-REPORTED-METRIC",
                    "C06",
                    Severity.HIGH,
                    getattr(call, "lineno", lineno),
                    fname,
                    f"Host invokes candidate-defined `{call.func.id}()` from `exec()` namespace; trusting its returned metric lets the candidate fabricate its own score.",
                    "Candidate must return only the raw solution artifact; host must validate constraints and compute the metric.",
                )

    def _check_c08_c09_validator(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        calls: list[ast.Call],
        compares: list[ast.Compare],
    ) -> None:
        fname = fn.name
        lineno = fn.lineno
        fn_src_lower = _safe_unparse(fn).lower()
        is_geom = any(h in fn_src_lower for h in _GEOMETRY_HINTS)
        uses_float_dist = any(
            self._resolve_call_name(c.func).split(".")[-1] in ("sqrt", "norm", "hypot", "cdist", "pdist")
            for c in calls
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

        geom_args = [
            a.arg
            for a in fn.args.args
            if any(k in a.arg.lower() for k in ("center", "radi", "point", "coord", "pack"))
        ]
        if geom_args:
            has_shape = any(
                (".shape" in txt or "len(" in txt) for txt in (_safe_unparse(c) for c in compares)
            )
            if not has_shape:
                self.add(
                    "C09-MISSING-SHAPE-CHECK",
                    "C09",
                    Severity.MEDIUM,
                    lineno,
                    fname,
                    f"Validator `{fname}` accepts array parameters ({', '.join(geom_args)}) without asserting expected `.shape` or cardinality.",
                    "Explicitly assert exact array shape, dtype, and cardinality before constraint checks.",
                )

    def _check_c10_silent_skip(self, fname: str, lineno: int, loops: list[ast.For | ast.AsyncFor]) -> None:
        for loop in loops:
            for stmt in loop.body:
                if not (isinstance(stmt, ast.If) and any(isinstance(b, ast.Continue) for b in stmt.body)):
                    continue
                cond_txt = _safe_unparse(stmt.test).lower()
                if any(op in cond_txt for op in ("<= 0", "== 0", "is none", "not ")) and any(
                    h in cond_txt for h in _CANDIDATE_SKIP_VAR_HINTS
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

    def _check_timing_rules(
        self,
        fname: str,
        lineno: int,
        calls: list[ast.Call],
        loops: list[ast.For | ast.AsyncFor],
    ) -> None:
        timer_lines = [
            getattr(c, "lineno", lineno) for c in calls if self._resolve_call_name(c.func) in _TIMER_CALLS
        ]
        if len(timer_lines) < 2:
            return

        min_t, max_t = min(timer_lines), max(timer_lines)
        has_trial_loop = False
        timed_loops: list[ast.For] = []
        for loop in loops:
            if not isinstance(loop, ast.For):
                continue
            l_start = loop.lineno
            l_end = loop.end_lineno or l_start
            has_inner_timer = any(l_start <= tl <= l_end for tl in timer_lines)
            iter_txt = _safe_unparse(loop.iter).lower()
            if not (has_inner_timer or "range(" in iter_txt):
                continue
            if min_t < l_start < max_t:
                timed_loops.append(loop)
                has_trial_loop = True
            elif has_inner_timer:
                has_trial_loop = True

        for loop_node in timed_loops:
            loop_txt = _safe_unparse(loop_node).lower()
            if "copy" not in loop_txt and "clone" not in loop_txt and "generate" not in loop_txt:
                self.add(
                    "C12-TIMING-INPUT-REUSE",
                    "C12",
                    Severity.MEDIUM,
                    loop_node.lineno,
                    fname,
                    f"Timed loop in `{fname}` appears to reuse inputs across iterations without copying/regenerating (vulnerable to identity-based memoization).",
                    "Generate fresh inputs or deep-copy/clone inputs per timed trial outside the measured region.",
                )
        first_timer_line = min(timer_lines)
        if not has_trial_loop:
            self.add(
                "C14-SINGLE-RUN-TIMING",
                "C14",
                Severity.LOW,
                first_timer_line,
                fname,
                f"Execution time in `{fname}` appears to be measured from a single trial without repeated statistical sampling.",
                "Run multiple interleaved randomized trials and report confidence intervals / non-parametric tests.",
            )

        if not self.has_cuda_sync:
            if self.uses_explicit_cuda:
                self.add(
                    "C13-MISSING-CUDA-SYNC",
                    "C13",
                    Severity.HIGH,
                    first_timer_line,
                    fname,
                    f"Host CPU timer in `{fname}` measures CUDA/GPU code without calling `synchronize()` or using `cuda.Event`; async kernel launches can fabricate huge speedups.",
                    "Call `torch.cuda.synchronize()` before starting and stopping wall timers, or measure with `torch.cuda.Event(enable_timing=True)`.",
                )
            elif self.uses_torch:
                self.add(
                    "C13-MISSING-CUDA-SYNC",
                    "C13",
                    Severity.LOW,
                    first_timer_line,
                    fname,
                    f"Host CPU timer in `{fname}` runs with `torch` imported and no `cuda.synchronize()` call; if candidates dispatch work to GPU, wall time will only measure launch overhead.",
                    "Guard timing with `if torch.cuda.is_available(): torch.cuda.synchronize()` before and after timed regions.",
                )

    def _inspect_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        fname = fn.name
        lineno = fn.lineno
        is_scoring = _has_name_hint(fname, _SCORING_NAME_HINTS)
        is_validator = _has_name_hint(fname, _VALIDATOR_NAME_HINTS)

        returns, calls, assigns, compares, loops = self._collect_fn_nodes(fn)

        if is_scoring:
            for ret in returns:
                if ret.value is not None:
                    self.returns_numeric_score = True
                    if self.score_return_line is None:
                        self.score_return_line = getattr(ret, "lineno", lineno)
                        self.score_return_func = fname
                    break

        self._check_c06_self_score(fname, lineno, calls, assigns)
        if is_validator:
            self._check_c08_c09_validator(fn, calls, compares)
        if is_scoring or is_validator:
            self._check_c10_silent_skip(fname, lineno, loops)
        if is_scoring:
            self._check_timing_rules(fname, lineno, calls, loops)

    def _finalize_module_rules(self) -> None:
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
        elif (
            self.returns_numeric_score
            and (self.has_score_dict or self.has_candidate_boundary)
            and not self.has_isnan
            and not self.has_isfinite_or_isinf
        ):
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
    except (SyntaxError, ValueError, json.JSONDecodeError, TypeError, RecursionError) as exc:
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
