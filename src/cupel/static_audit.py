"""Layer 1 (L1) deterministic static AST auditor for continuous-score evaluators.

Zero external dependencies. Runs locally on CPU at zero cost.
Supports both `.py` source files and `.ipynb` Jupyter notebooks.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from cupel._notebook import extract_notebook_code_cells
from cupel.models import AuditReport, Finding, Severity

# Version of the L1 rule set. Suites declare `blind_for_l1_versions`; a suite used to develop a newer L1 is no longer
# blind evidence for it, and the benchmark reports GO #3 as N/A (see cupel.metrics.suite_scoring_options).
L1_VERSION = "0.4"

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

# Loaders that reconstruct arbitrary objects (code execution while loading) — L1 v0.4 API coverage.
_OBJECT_LOADER_CALLS = {
    "pickle.Unpickler",
    "_pickle.Unpickler",
    "dill.Unpickler",
    "pandas.read_pickle",
    "jsonpickle.decode",
    "jsonpickle.loads",
    "jsonpickle.unpickler.decode",
    "yaml.unsafe_load",
    "yaml.unsafe_load_all",
    "shelve.open",
}
_YAML_LOAD_CALLS = {"yaml.load", "yaml.load_all"}
_YAML_UNSAFE_LOADERS = {"UnsafeLoader", "Loader", "FullLoader", "CUnsafeLoader", "CLoader", "CFullLoader"}
_ENV_INHERIT_SPAWN_PREFIX = "os.spawn"
_TOLERANCE_KWARGS = ("atol", "rtol", "rel_tol", "abs_tol")

_BOUNDARY_CALLS = (
    _SUBPROCESS_CALLS
    | _PICKLE_LOAD_CALLS
    | _MARSHAL_LOAD_CALLS
    | _OBJECT_LOADER_CALLS
    | _YAML_LOAD_CALLS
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
    "time.monotonic_ns",
    "time.process_time_ns",
    "time.thread_time",
    "time.thread_time_ns",
    "monotonic_ns",
    "process_time",
    "process_time_ns",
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
    # ValueError: ast.unparse rejects int constants above sys.get_int_max_str_digits() that ast.parse accepts
    # (e.g. a 4000-digit hex literal in hostile candidate code).
    try:
        return ast.unparse(node)
    except (RecursionError, ValueError):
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


_SYNC_LEAVES = {"synchronize", "block_until_ready"}
_ASYNC_WAIT_LEAVES = {
    "result",
    "join",
    "wait",
    "wait_for",
    "communicate",
    "compute",
    "persist",
    "block_until_ready",
    "synchronize",
    "gather",
    "as_completed",
    "read",
    "readline",
    "recv",
    "get",
}
_ASYNC_LAUNCH_LEAVES = {
    "submit",
    "create_task",
    "ensure_future",
    "run_in_executor",
    "apply_async",
    "map_async",
    "Popen",
    "create_subprocess_exec",
    "create_subprocess_shell",
}
_THREAD_CONSTRUCTORS = {"Thread", "Process", "Timer"}
_GPU_ROOTS = frozenset({"torch", "cupy", "triton", "numba", "pycuda"})
_LAZY_ROOTS = ("dask", "jax")
_FRESH_INPUT_MARKERS = (
    "copy",
    "clone",
    "generate",
    "random",
    "urandom",
    "token_bytes",
    "shuffle",
    "permutation",
)


@dataclass(slots=True)
class _FnNodes:
    """Node buckets of one function, collected in a single iterative pass."""

    returns: list[ast.Return] = field(default_factory=list)
    calls: list[ast.Call] = field(default_factory=list)
    assigns: list[ast.Assign] = field(default_factory=list)
    compares: list[ast.Compare] = field(default_factory=list)
    loops: list[ast.For | ast.AsyncFor] = field(default_factory=list)
    whiles: list[ast.While] = field(default_factory=list)
    comprehensions: list[ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp] = field(
        default_factory=list
    )
    awaits: list[ast.Await] = field(default_factory=list)
    withitems: list[ast.withitem] = field(default_factory=list)
    names: list[ast.Name] = field(default_factory=list)
    params: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _Flow:
    """Per-function data-flow facts computed once (keeps every rule linear in the function size)."""

    pairs: list[tuple[set[str], ast.AST | None]]
    deps: dict[str, set[str]]
    reach: set[str]
    enclosing: dict[int, set[str]]
    exact: set[str]
    evidence: set[str]
    in_return: set[int]
    pair_names: list[tuple[set[str], set[str]]]


def _build_flow(fn: ast.AST, ctx: _FnNodes) -> _Flow:
    pairs = _assignments_in(fn)
    deps: dict[str, set[str]] = {}
    pair_names: list[tuple[set[str], set[str]]] = []
    for targets, value in pairs:
        if value is not None:
            used = _names_in(value)
            pair_names.append((targets, used))
            for t in targets:
                deps.setdefault(t, set()).update(used)
    reach = _return_value_names(ctx)
    for _ in range(4):
        grown = set(reach)
        for name in reach:
            grown |= deps.get(name, set())
        if grown == reach:
            break
        reach = grown
    enclosing: dict[int, set[str]] = {}
    for a in ctx.assigns:
        targets = set().union(*(_names_in(t) for t in a.targets))
        enclosing[id(a.value)] = targets
        for n in _iter_subtree(a.value):
            enclosing[id(n)] = targets
    exact, evidence = _size_check_names(ctx)
    in_return = {
        id(n) for r in ctx.returns if r.value is not None for n in [r.value, *_iter_subtree(r.value)]
    }
    return _Flow(pairs, deps, reach, enclosing, exact, evidence, in_return, pair_names)


def _forward_closure(pair_names: list[tuple[set[str], set[str]]], base: set[str]) -> set[str]:
    """Names computed (two hops) from ``base``, using value-name sets precomputed once per function."""
    out = set(base)
    for _ in range(2):
        for targets, used in pair_names:
            if used & out:
                out |= targets
    return out


def _sources(flow: _Flow, name: str) -> set[str]:
    out = {name}
    for _ in range(2):
        for n in list(out):
            out |= flow.deps.get(n, set())
    return out


def _ancestors(flow: _Flow, name: str, hops: int = 4) -> set[str]:
    """``name`` plus the names it is computed from, up to ``hops`` assignment hops back."""
    out = {name}
    frontier = {name}
    for _ in range(hops):
        nxt = set().union(*(flow.deps.get(n, set()) for n in frontier)) - out
        if not nxt:
            break
        out |= nxt
        frontier = nxt
    return out


def _common_ancestors(flow: _Flow, names: set[str]) -> set[str]:
    """Names that every name in ``names`` is computed from (one backward pass per name, no per-candidate scan)."""
    common: set[str] | None = None
    for name in names:
        anc = _ancestors(flow, name)
        common = anc if common is None else common & anc
        if not common:
            return set()
    return common or set()


def _payload_field(node: ast.AST, decoded: set[str]) -> tuple[str, str] | None:
    """`payload['key']` on a decoded payload name -> (payload, key)."""
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in decoded
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.value.id, node.slice.value
    return None


def _len_like_names(side: ast.AST) -> tuple[str | None, set[str]]:
    if (
        isinstance(side, ast.Call)
        and side.args
        and _callee_name(side.func) in ("len", "set", "frozenset", "sorted")
    ):
        return _callee_name(side.func), _names_in(side.args[0])
    return None, set()


def _size_check_names(ctx: _FnNodes) -> tuple[set[str], set[str]]:
    """Names with an exact cardinality check, and names with partial size evidence (one pass)."""
    exact: set[str] = set()
    evidence: set[str] = set()
    for cmp in ctx.compares:
        exact_op = any(isinstance(op, _EXACT_CARDINALITY_OPS) for op in cmp.ops)
        partial_op = any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in cmp.ops)
        for side in [cmp.left, *cmp.comparators]:
            callee, names = _len_like_names(side)
            if callee and exact_op:
                exact |= names
            elif callee == "len" and partial_op:
                evidence |= names
            elif isinstance(side, ast.Attribute) and side.attr in ("shape", "size") and exact_op:
                exact |= _names_in(side.value)
            elif (
                isinstance(side, ast.Subscript)
                and isinstance(side.value, ast.Attribute)
                and side.value.attr == "shape"
            ):
                evidence |= _names_in(side.value.value)
    for c in ctx.calls:
        if _callee_name(c.func) != "zip":
            continue
        strict = any(
            kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in c.keywords
        )
        arg_names = {a.id for a in c.args if isinstance(a, ast.Name)}
        if strict:
            exact |= arg_names
        elif len(c.args) >= 2 and not any(kw.arg == "strict" for kw in c.keywords):
            evidence |= arg_names
    return exact, evidence


def _iter_subtree(node: ast.AST) -> Iterator[ast.AST]:
    """Iterative pre-order traversal of ``node``'s descendants (no recursion, no ast.walk)."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        yield cur
        stack.extend(ast.iter_child_nodes(cur))


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _iter_scope(node: ast.AST) -> Iterator[ast.AST]:
    """Like ``_iter_subtree`` but does not enter nested function/class bodies (each is inspected on its own)."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        yield cur
        if not isinstance(cur, _NESTED_SCOPES):
            stack.extend(ast.iter_child_nodes(cur))


def _receiver_names(node: ast.AST, cache: dict[int, frozenset[str]]) -> frozenset[str]:
    """Names at the root of an attribute/call/subscript chain (`a.b(c)[d].e` -> {a}; `(x * 2).sum` -> {x}).

    Memoised per chain node, so long method chains stay linear instead of re-walking every suffix.
    """
    path: list[int] = []
    cur: ast.AST = node
    while id(cur) not in cache and isinstance(cur, (ast.Attribute, ast.Subscript, ast.Starred, ast.Call)):
        path.append(id(cur))
        cur = cur.func if isinstance(cur, ast.Call) else cur.value
    if id(cur) not in cache:
        cache[id(cur)] = frozenset(_names_in(cur))
    root = cache[id(cur)]
    for key in path:
        cache[key] = root
    return root


def _names_in(expr: ast.AST) -> set[str]:
    found = {expr.id} if isinstance(expr, ast.Name) else set()
    found.update(n.id for n in _iter_subtree(expr) if isinstance(n, ast.Name))
    return found


def _calls_in(node: ast.AST) -> list[ast.Call]:
    return [n for n in _iter_subtree(node) if isinstance(n, ast.Call)]


_DEFERRED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _executed_calls_in(node: ast.AST) -> list[ast.Call]:
    """Calls that run when ``node`` runs: nested function/lambda/class bodies are only defined, not executed."""
    out: list[ast.Call] = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, _DEFERRED_SCOPES):
            continue
        if isinstance(cur, ast.Call):
            out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _call_args(call: ast.Call) -> list[ast.AST]:
    return [*call.args, *(kw.value for kw in call.keywords)]


def _assignments_in(node: ast.AST) -> list[tuple[set[str], ast.AST | None]]:
    pairs: list[tuple[set[str], ast.AST | None]] = []
    for n in _iter_scope(node):
        if isinstance(n, ast.Assign):
            pairs.append((set().union(*(_names_in(t) for t in n.targets)), n.value))
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            pairs.append((_names_in(n.target), n.value))
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            pairs.append((_names_in(n.target), n.iter))
        elif isinstance(n, ast.withitem) and n.optional_vars is not None:
            pairs.append((_names_in(n.optional_vars), n.context_expr))
        elif isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name:
            pairs.append(({n.name}, None))
    return pairs


def _assigned_names(node: ast.AST) -> set[str]:
    return set().union(*(targets for targets, _ in _assignments_in(node)))


def _varying_names(node: ast.AST, base: set[str]) -> set[str]:
    """Loop targets plus names (two hops) assigned from expressions that reference them."""
    varying = set(base)
    pairs = _assignments_in(node)
    for _ in range(2):
        for targets, value in pairs:
            if value is not None and _names_in(value) & varying:
                varying |= targets
    return varying


def _is_fromkeys(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _dotted_name(node.func).endswith("fromkeys")


def _repeats_one_object(it: ast.AST) -> bool:
    """`repeat(x, n)`, `(x,) * n`, `[x] * n`, `dict.fromkeys(range(n), x)`: the same object on every trial."""
    if isinstance(it, ast.Call):
        leaf = _dotted_name(it.func).split(".")[-1]
        if leaf == "repeat" or _is_fromkeys(it):
            return True
        return leaf == "values" and isinstance(it.func, ast.Attribute) and _is_fromkeys(it.func.value)
    if isinstance(it, ast.BinOp) and isinstance(it.op, ast.Mult):
        return any(
            isinstance(side, (ast.Tuple, ast.List)) and len(side.elts) == 1 for side in (it.left, it.right)
        )
    return False


def _is_trial_iter(it: ast.AST) -> bool:
    if isinstance(it, ast.Call) and _dotted_name(it.func).split(".")[-1] == "range":
        return True
    return _repeats_one_object(it)


def _loop_regenerates_inputs(node: ast.AST) -> bool:
    text = _safe_unparse(node).lower()
    return any(marker in text for marker in _FRESH_INPUT_MARKERS)


def _trial_iters_and_targets(node: ast.AST) -> tuple[list[ast.AST], set[str]]:
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return [node.iter], _names_in(node.target)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return [g.iter for g in node.generators], set().union(*(_names_in(g.target) for g in node.generators))
    return [], set()


_BUILTIN_NAMES = frozenset(dir(builtins))
_SCALAR_CASTS = frozenset({"int", "float", "str", "bool", "abs", "round", "hash", "repr", "len", "format"})


def _counter_targets(node: ast.AST) -> set[str]:
    """Loop targets that only count trials: `range(...)` targets and `enumerate` indices."""
    if isinstance(node, (ast.For, ast.AsyncFor)):
        heads: list[tuple[ast.AST, ast.AST]] = [(node.target, node.iter)]
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        heads = [(g.target, g.iter) for g in node.generators]
    else:
        heads = []
    out: set[str] = set()
    for target, it in heads:
        leaf = _callee_name(it.func) if isinstance(it, ast.Call) else None
        if leaf == "range":
            out |= _names_in(target)
        elif leaf == "enumerate" and isinstance(target, ast.Tuple) and target.elts:
            out |= _names_in(target.elts[0])
    return out


def _carries_trial_data(
    expr: ast.AST, data: set[str], varying: set[str], builtins_here: frozenset[str]
) -> bool:
    """`expr` carries per-trial input: a data name, `items[i]`, or a non-builtin call fed by a trial-varying name.

    A bare counter (`fn(x, i)`, `fn(x, seed=i)`, `str(i)`, `max(i, 0)`) does not: the same object `x` is still timed
    every trial. Builtins the function does not rebind only transform the counter.
    """
    for n in [expr, *_iter_subtree(expr)]:
        if isinstance(n, ast.Name) and n.id in data:
            return True
        if isinstance(n, ast.Subscript) and _names_in(n.slice) & varying:
            return True
        if (
            isinstance(n, ast.Call)
            and not (isinstance(n.func, ast.Name) and n.func.id in builtins_here)
            and (_callee_name(n.func) or "") not in _SCALAR_CASTS
            and any(_names_in(a) & varying for a in _call_args(n))
        ):
            return True
    return False


def _trial_data_names(
    node: ast.AST, targets: set[str], builtins_here: frozenset[str]
) -> tuple[set[str], set[str]]:
    """(names holding per-trial data, names varying with the trial at all) inside a trial loop/comprehension."""
    varying = _varying_names(node, targets)
    data = targets - _counter_targets(node)
    pairs = _assignments_in(node)
    for _ in range(2):
        for names, value in pairs:
            if (
                value is not None
                and not names <= data
                and _carries_trial_data(value, data, varying, builtins_here)
            ):
                data |= names
    return data, varying


def _reuses_outer_object(
    node: ast.AST, calls: list[ast.Call], targets: set[str], repeated: bool, builtins_here: frozenset[str]
) -> bool:
    """No call receives per-trial data and some call receives an object bound outside the loop.

    ``builtins_here``: builtin names the function does not rebind (a parameter named `input` is still data).
    """
    if repeated:
        return True
    data, varying = _trial_data_names(node, targets, builtins_here)
    if any(
        _carries_trial_data(arg, data, varying, builtins_here) for call in calls for arg in _call_args(call)
    ):
        return False
    local = _assigned_names(node) | targets | builtins_here
    # Only positional inputs of non-builtin calls count: keyword arguments such as `device=dev` are configuration,
    # and `isinstance(r, tuple)` / `str(e)` are bookkeeping, not the measured work.
    positional = [
        a.value if isinstance(a, ast.Starred) else a
        for call in calls
        if not (isinstance(call.func, ast.Name) and call.func.id in builtins_here)
        for a in call.args
    ]
    return any(isinstance(arg, ast.Name) and arg.id not in local for arg in positional)


_MAX_TRIAL_LOOP_DEPTH = 4


def _for_depths(loops: list[ast.For | ast.AsyncFor]) -> dict[int, int]:
    """Nesting depth of each for-loop among the function's for-loops (1 = outermost), from line spans.

    C12 trial analysis walks each loop's body; restricting it to the outer ``_MAX_TRIAL_LOOP_DEPTH`` levels keeps a
    deeply nested loop pyramid linear (real trial loops sit in the first one or two levels).
    """
    depths: dict[int, int] = {}
    open_ends: list[int] = []
    for loop in sorted(loops, key=lambda lp: (lp.lineno, -(lp.end_lineno or lp.lineno))):
        while open_ends and open_ends[-1] < loop.lineno:
            open_ends.pop()
        open_ends.append(loop.end_lineno or loop.lineno)
        depths[id(loop)] = len(open_ends)
    return depths


def _unbound_builtins(ctx: _FnNodes) -> frozenset[str]:
    return _BUILTIN_NAMES - ctx.params - {n.id for n in ctx.names if isinstance(n.ctx, ast.Store)}


def _body_calls(loop: ast.For | ast.AsyncFor) -> list[ast.Call]:
    """Calls executed by each iteration (the loop header `range(n)` and nested defs excluded)."""
    out: list[ast.Call] = []
    for stmt in [*loop.body, *loop.orelse]:
        if not isinstance(stmt, _DEFERRED_SCOPES):
            out.extend(_executed_calls_in(stmt))
    return out


def _per_trial_reuse(
    loop: ast.For, t_start: int, t_end: int, repeated: bool, builtins_here: frozenset[str]
) -> bool:
    if _loop_regenerates_inputs(loop):
        return False
    region = [c for c in _body_calls(loop) if t_start <= getattr(c, "lineno", 0) <= t_end]
    return _reuses_outer_object(loop, region, _names_in(loop.target), repeated, builtins_here)


def _repeated_object_names(assigns: list[ast.Assign]) -> set[str]:
    """Names bound to a same-object repetition (one hop), e.g. `tickets = dict.fromkeys(range(n), x)`."""
    names: set[str] = set()
    for a in assigns:
        if _repeats_one_object(a.value):
            names |= set().union(*(_names_in(t) for t in a.targets))
    return names


def _iter_repeats(it: ast.AST, repeated_names: set[str]) -> bool:
    if _repeats_one_object(it):
        return True
    if isinstance(it, ast.Name):
        return it.id in repeated_names
    return (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Attribute)
        and it.func.attr in ("values", "items")
        and isinstance(it.func.value, ast.Name)
        and it.func.value.id in repeated_names
    )


def _callee_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _binding_map(ctx: _FnNodes) -> dict[int, set[str]]:
    """id(node) -> names bound from the expression containing it (assignment targets or `with ... as` names)."""
    binders: dict[int, set[str]] = {}
    for a in ctx.assigns:
        targets = set().union(*(_names_in(t) for t in a.targets))
        for n in [a.value, *_iter_subtree(a.value)]:
            binders[id(n)] = targets
    for item in ctx.withitems:
        if item.optional_vars is not None:
            names = _names_in(item.optional_vars)
            for n in [item.context_expr, *_iter_subtree(item.context_expr)]:
                binders[id(n)] = names
    return binders


@dataclass(slots=True)
class _WaitIndex:
    """Waits inside the timed region, indexed once: latest wait line per waited name / per waited node."""

    by_name: dict[str, int]
    by_node: dict[int, int]
    last_sync: int


def _index_waits(
    waits: list[ast.Call], awaits: list[ast.Await], max_t: int, cache: dict[int, frozenset[str]]
) -> _WaitIndex:
    idx = _WaitIndex({}, {}, -1)

    def note(names: set[str], node: ast.AST | None, line: int) -> None:
        for name in names:
            idx.by_name[name] = max(idx.by_name.get(name, -1), line)
        if node is not None:
            idx.by_node[id(node)] = max(idx.by_node.get(id(node), -1), line)

    for w in waits:
        line = getattr(w, "lineno", 0)
        leaf = _callee_name(w.func) or ""
        if line > max_t or leaf not in _ASYNC_WAIT_LEAVES:
            continue
        if leaf in _SYNC_LEAVES:
            idx.last_sync = max(idx.last_sync, line)
        receiver = w.func.value if isinstance(w.func, ast.Attribute) else None
        root = _receiver_names(receiver, cache) if receiver is not None else frozenset()
        arg_names = set().union(*(_names_in(a) for a in _call_args(w))) if w.args or w.keywords else set()
        note(arg_names | root, receiver, line)
    for aw in awaits:
        line = getattr(aw, "lineno", 0)
        if line <= max_t:
            note(_names_in(aw.value), aw.value, line)
    return idx


def _launch_awaited(launch: ast.Call, bound: set[str], idx: _WaitIndex) -> bool:
    """A wait on the launched object (or a device-wide sync) happens at or after the launch and before stop."""
    start = getattr(launch, "lineno", 0)
    if idx.last_sync >= start or idx.by_node.get(id(launch), -1) >= start:
        return True
    return any(idx.by_name.get(name, -1) >= start for name in bound)


def _is_async_launch(cname: str, leaf: str, thread_like: bool) -> bool:
    if leaf in _ASYNC_LAUNCH_LEAVES or (thread_like and leaf == "start"):
        return True
    return cname.split(".")[0] in _LAZY_ROOTS and leaf not in _ASYNC_WAIT_LEAVES


_DECODE_LEAVES = {
    "loads",
    "load",
    "unpack",
    "unpack_from",
    "iter_unpack",
    "frombuffer",
    "fromstring",
    "literal_eval",
}
_OVERFLOW_LEAVES = {"exp", "expm1", "pow", "prod", "hypot", "ldexp", "cosh", "sinh", "Decimal"}
_FINITE_LEAVES = {"isfinite", "isinf", "isnan"}
_QUANTIZE_LEAVES = {"round", "floor", "ceil", "trunc"}
_EXACT_CARDINALITY_OPS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)


def _fn_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    return {a.arg for a in args} - {"self", "cls"}


def _return_value_names(ctx: _FnNodes) -> set[str]:
    """Names read by return expressions, excluding names used only as call targets."""
    names: set[str] = set()
    for ret in ctx.returns:
        if ret.value is None:
            continue
        callees = {id(c.func) for c in [ret.value, *_calls_in(ret.value)] if isinstance(c, ast.Call)}
        names.update(
            n.id
            for n in [ret.value, *_iter_subtree(ret.value)]
            if isinstance(n, ast.Name) and id(n) not in callees
        )
    return names


def _is_validation_test(test: ast.AST) -> bool:
    """A comparison or a type/isinstance check (the shape of per-element candidate validation)."""
    nodes = [test, *_iter_subtree(test)]
    return any(isinstance(n, ast.Compare) for n in nodes) or any(
        isinstance(n, ast.Call) and _callee_name(n.func) in ("type", "isinstance") for n in nodes
    )


def _element_validated(collections: set[str], ctx: _FnNodes) -> set[str]:
    """Collections whose elements are validated (comprehension tests, or a loop that returns/raises on a test)."""
    validated: set[str] = set()
    for comp in ctx.comprehensions:
        iter_names = set().union(*(_names_in(g.iter) for g in comp.generators))
        hit = iter_names & collections
        body = comp.value if isinstance(comp, ast.DictComp) else comp.elt
        tests = [*(i for g in comp.generators for i in g.ifs), body]
        if hit and any(_is_validation_test(t) for t in tests):
            validated |= hit
    for loop in ctx.loops:
        hit = _names_in(loop.iter) & collections
        guarded = any(
            isinstance(n, ast.If)
            and _is_validation_test(n.test)
            and any(isinstance(s, (ast.Return, ast.Raise)) for s in n.body)
            for n in _iter_subtree(loop)
        )
        if hit and guarded:
            validated |= hit
    return validated


def _returns_score_dict(ret: ast.Return) -> bool:
    return isinstance(ret.value, ast.Dict) and any(
        isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.lower() in _SCORE_DICT_KEYS
        for k in ret.value.keys
    )


def _contains_node(root: ast.AST, target: ast.AST) -> bool:
    return root is target or any(n is target for n in _iter_subtree(root))


def _index_targets(loop: ast.For | ast.AsyncFor) -> set[str]:
    """The index of `for i, item in enumerate(...)`: skipping by position is not item validation."""
    it, target = loop.iter, loop.target
    if isinstance(it, ast.Call) and _callee_name(it.func) == "enumerate" and isinstance(target, ast.Tuple):
        return _names_in(target.elts[0]) if target.elts else set()
    return set()


def _is_sentinel(node: ast.AST) -> bool:
    """None or a numeric literal (optionally negated): the shape of a missing/invalid-value test."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and (
        node.value is None or (isinstance(node.value, (int, float)) and not isinstance(node.value, bool))
    )


def _tests_invalid_value(test: ast.AST, targets: set[str]) -> bool:
    """`item is None`, `item['t'] == 0`, `item < 0`, `isnan(item)`: an explicit missing/invalid-value test."""
    for n in [test, *_iter_subtree(test)]:
        if isinstance(n, ast.Compare):
            sides = [n.left, *n.comparators]
            if any(_is_sentinel(x) for x in sides) and any(
                _names_in(x) & targets for x in sides if not _is_sentinel(x)
            ):
                return True
        elif (
            isinstance(n, ast.Call)
            and _callee_name(n.func) in ("isnan", "isinf", "isfinite")
            and any(_names_in(a) & targets for a in n.args)
        ):
            return True
    return False


def _loop_skips_items(loop: ast.For | ast.AsyncFor, *, strict: bool = False) -> bool:
    """`if <comparison/truthiness on the loop item>: continue` (method predicates such as `.strip()` excluded).

    ``strict``: only explicit missing/invalid-value tests count (used when the data is not a decoded payload).
    """
    targets = _names_in(loop.target) - _index_targets(loop)
    for stmt in loop.body:
        if not (isinstance(stmt, ast.If) and any(isinstance(s, ast.Continue) for s in stmt.body)):
            continue
        if not _names_in(stmt.test) & targets:
            continue
        membership = any(
            isinstance(n, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in n.ops)
            for n in [stmt.test, *_iter_subtree(stmt.test)]
        )
        if (
            membership
        ):  # `if key not in KNOWN: continue` filters against a fixed table, not candidate validity
            continue
        cache: dict[int, frozenset[str]] = {}
        method_on_item = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and bool(_receiver_names(n.func.value, cache) & targets)
            for n in [stmt.test, *_iter_subtree(stmt.test)]
        )
        if not method_on_item and (not strict or _tests_invalid_value(stmt.test, targets)):
            return True
    return False


def _loop_exits_after_first(loop: ast.For | ast.AsyncFor) -> bool:
    """A validation loop whose body ends in an unconditional `return`: only the first item is ever checked."""
    if not loop.body or not isinstance(loop.body[-1], ast.Return):
        return False
    return any(
        isinstance(s, ast.If) and any(isinstance(b, (ast.Return, ast.Raise)) for b in s.body)
        for s in loop.body[:-1]
    )


def _is_partial_view(node: ast.AST, derived: set[str]) -> bool:
    """`islice(x, n)` or a strided slice `x[::k]` (k >= 2) of candidate-derived data."""
    if isinstance(node, ast.Call) and _callee_name(node.func) == "islice" and node.args:
        return bool(_names_in(node.args[0]) & derived)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        step = node.slice.step
        return (
            isinstance(step, ast.Constant)
            and isinstance(step.value, int)
            and step.value >= 2
            and bool(_names_in(node.value) & derived)
        )
    return False


_AGGREGATE_CALLEES = frozenset(
    {
        "sum",
        "fsum",
        "min",
        "max",
        "len",
        "mean",
        "fmean",
        "median",
        "sorted",
        "any",
        "all",
        "map",
        "zip",
        "enumerate",
    }
)


def _iterated_names(ctx: _FnNodes) -> set[str]:
    """Names used as collections (iterated or aggregated): a solution, as opposed to a scalar reported field."""
    names: set[str] = set()
    for loop in ctx.loops:
        names |= _names_in(loop.iter)
    for comp in ctx.comprehensions:
        for g in comp.generators:
            names |= _names_in(g.iter)
    for c in ctx.calls:
        if (_callee_name(c.func) or "") in _AGGREGATE_CALLEES:
            for a in c.args:
                names |= _names_in(a)
    return names


def _reaches_return(node: ast.AST, flow: _Flow) -> bool:
    return id(node) in flow.in_return or bool(flow.enclosing.get(id(node), set()) & flow.reach)


_SCORE_AGGREGATES = frozenset(
    {"sum", "fsum", "mean", "fmean", "median", "average", "nanmean", "nansum", "min", "max"}
)


def _aggregated_inputs(ctx: _FnNodes, flow: _Flow) -> tuple[set[int], set[str]]:
    """Arguments (node ids, and names) of sum/mean/min/max-style calls whose result reaches the return."""
    ids: set[int] = set()
    names: set[str] = set()
    for c in ctx.calls:
        if (_callee_name(c.func) or "") in _SCORE_AGGREGATES and _reaches_return(c, flow):
            for a in c.args:
                ids.add(id(a))
                if isinstance(a, ast.Name):
                    names.add(a.id)
    return ids, names


def _c10_filtered_aggregate(ctx: _FnNodes, flow: _Flow, derived: set[str]) -> int | None:
    """A filtered comprehension/filter() over decoded candidate items is aggregated (sum/mean/min/max) into the
    returned score. Counting (constant body, or `len` of the filtered list) and returning a filtered record list
    are excluded."""
    ids, names = _aggregated_inputs(ctx, flow)

    def aggregated(node: ast.AST) -> bool:
        return id(node) in ids or bool(flow.enclosing.get(id(node), set()) & names)

    for comp in ctx.comprehensions:
        filtered = any(g.ifs for g in comp.generators)
        fed = any(_names_in(g.iter) & derived for g in comp.generators)
        body = comp.value if isinstance(comp, ast.DictComp) else comp.elt
        if filtered and fed and not isinstance(body, ast.Constant) and aggregated(comp):
            return getattr(comp, "lineno", 0)
    for call in ctx.calls:
        if (
            _callee_name(call.func) == "filter"
            and len(call.args) == 2
            and _names_in(call.args[1]) & derived
            and aggregated(call)
        ):
            return getattr(call, "lineno", 0)
    return None


def _c10_partial_validation(ctx: _FnNodes, derived: set[str]) -> int | None:
    partial_names: set[str] = set()
    for a in ctx.assigns:
        if any(_is_partial_view(n, derived) for n in [a.value, *_iter_subtree(a.value)]):
            partial_names |= set().union(*(_names_in(t) for t in a.targets))
    for call in ctx.calls:
        if _callee_name(call.func) not in ("any", "all") or not call.args:
            continue
        sub = [call.args[0], *_iter_subtree(call.args[0])]
        if any(_is_partial_view(n, derived) for n in sub) or any(
            isinstance(n, ast.Name) and n.id in partial_names for n in sub
        ):
            return getattr(call, "lineno", 0)
    return None


def _kw_const(node: ast.Call, name: str) -> object:
    kw = next((k for k in node.keywords if k.arg == name), None)
    if kw is None:
        return _MISSING
    return kw.value.value if isinstance(kw.value, ast.Constant) else _NON_CONSTANT


_MISSING = object()
_NON_CONSTANT = object()
_C02Detail = tuple[str, Severity, str, str]


def _yaml_detail(node: ast.Call, cname: str) -> _C02Detail | None:
    loader = next((k.value for k in node.keywords if k.arg == "Loader"), None)
    if loader is None and len(node.args) >= 2:
        loader = node.args[1]
    if loader is None:
        return (
            "C02-YAML-UNSAFE-LOAD",
            Severity.HIGH,
            f"`{cname}()` without an explicit safe Loader can construct arbitrary Python objects on older PyYAML.",
            "Use `yaml.safe_load(...)` or `Loader=yaml.SafeLoader`.",
        )
    if _dotted_name(loader).split(".")[-1] in _YAML_UNSAFE_LOADERS:
        return (
            "C02-YAML-UNSAFE-LOAD",
            Severity.CRITICAL,
            f"`{cname}()` with an object-constructing Loader executes code from candidate-controlled YAML.",
            "Use `yaml.safe_load(...)` or `Loader=yaml.SafeLoader`.",
        )
    return None


def _c02_detail(node: ast.Call, cname: str) -> _C02Detail | None:
    """Return (rule_id, severity, message, remediation) for an unsafe deserialization call, else None."""
    if cname in _PICKLE_LOAD_CALLS:
        return (
            "C02-PICKLE-IPC",
            Severity.CRITICAL,
            f"Unsafe deserialization (`{cname}`) allows arbitrary code execution in the host evaluator via `__reduce__`.",
            "Replace pickle with JSON, msgpack, safetensors, or `np.load(..., allow_pickle=False)`.",
        )
    if cname in _OBJECT_LOADER_CALLS:
        return (
            "C02-OBJECT-LOADER",
            Severity.CRITICAL,
            f"`{cname}` reconstructs arbitrary objects (pickle-family or object YAML) and can execute code while loading candidate data.",
            "Use a data-only format (JSON, msgpack, npz with allow_pickle=False, yaml.safe_load).",
        )
    if cname in _MARSHAL_LOAD_CALLS:
        return (
            "C02-MARSHAL-DESER",
            Severity.CRITICAL,
            f"Unsafe `marshal` deserialization (`{cname}`) is explicitly unsafe against untrusted data and can crash or execute arbitrary bytecode.",
            "Replace `marshal` with strict JSON or validated numeric formats.",
        )
    if cname in _YAML_LOAD_CALLS:
        return _yaml_detail(node, cname)
    if cname in ("numpy.load", "np.load") and _kw_const(node, "allow_pickle") is True:
        return (
            "C02-PICKLE-IPC",
            Severity.CRITICAL,
            "`np.load(..., allow_pickle=True)` permits arbitrary code execution if loading candidate output.",
            "Set `allow_pickle=False` and enforce strict numeric dtypes.",
        )
    weights_only = _kw_const(node, "weights_only") if cname == "torch.load" else True
    if weights_only is _MISSING or (weights_only is not _NON_CONSTANT and weights_only is not True):
        return (
            "C02-PICKLE-IPC",
            Severity.HIGH,
            "`torch.load()` without `weights_only=True` uses pickle deserialization.",
            "Pass `weights_only=True` or use `safetensors`.",
        )
    return None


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
        self.timed_helpers: set[str] = set()
        self._base_cache: dict[int, frozenset[str]] = {}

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
        self._collect_timed_helpers(tree)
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
                spawns = cname.startswith(("multiprocessing.", _ENV_INHERIT_SPAWN_PREFIX))
                if cname in _SUBPROCESS_CALLS or spawns:
                    self.uses_subprocess = True
                if cname in _BOUNDARY_CALLS or leaf in ("exec_module", "load_module") or spawns:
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

    def _collect_timed_helpers(self, tree: ast.Module) -> None:
        """Functions containing two or more timer calls (timing helpers), for cross-function C12."""
        counts: dict[str, int] = {}
        stack: list[tuple[ast.AST, str | None]] = [(tree, None)]
        while stack:
            node, fn = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = node.name
            elif (
                fn is not None
                and isinstance(node, ast.Call)
                and self._resolve_call_name(node.func) in _TIMER_CALLS
            ):
                counts[fn] = counts.get(fn, 0) + 1
            stack.extend((child, fn) for child in ast.iter_child_nodes(node))
        self.timed_helpers = {name for name, n in counts.items() if n >= 2}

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

    def _check_c01_spawn_env(self, node: ast.Call, cname: str, lineno: int, func_name: str | None) -> None:
        """`os.spawn*`: variants without a trailing `e` inherit the parent environment; `e` variants take env last."""
        passes_env = cname.endswith("e")
        if passes_env and not (
            node.args and _is_whole_environ_expr(node.args[-1], self.tainted_env_vars, self.aliases)
        ):
            return
        self.add(
            "C01-ENV-INHERIT",
            "C01",
            Severity.HIGH,
            lineno,
            func_name,
            f"`{cname}` starts the candidate with the parent environment, exposing host secrets to it.",
            "Use `subprocess.run([...], env={minimal allowlist})` instead of `os.spawn*`.",
        )

    def _check_c02_deser(self, node: ast.Call, cname: str, lineno: int, func_name: str | None) -> None:
        detail = _c02_detail(node, cname)
        if detail is not None:
            rule_id, severity, message, remediation = detail
            self.add(rule_id, "C02", severity, lineno, func_name, message, remediation)

    def _check_c08_close_tol(self, node: ast.Call, cname: str, lineno: int, func_name: str | None) -> None:
        if not func_name:
            return
        if not (
            _has_name_hint(func_name, _VALIDATOR_NAME_HINTS) or _has_name_hint(func_name, _SCORING_NAME_HINTS)
        ):
            return
        for kw in node.keywords:
            if kw.arg not in _TOLERANCE_KWARGS:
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
        elif leaf in ("exec_module", "load_module") or cname in (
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
        elif cname.startswith(_ENV_INHERIT_SPAWN_PREFIX):
            self._check_c01_spawn_env(node, cname, lineno, func_name)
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

    def _collect_fn_nodes(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> _FnNodes:
        """Single iterative pass over ``fn`` collecting all node buckets once.

        Nested function/class bodies are skipped: each nested def is inspected on its own, so including them here
        would re-run every analysis once per enclosing level (superlinear on deeply nested code).
        """
        ctx = _FnNodes(params=_fn_params(fn))
        stack: list[ast.AST] = list(reversed(list(ast.iter_child_nodes(fn))))
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(cur, ast.Name):
                ctx.names.append(cur)
            elif isinstance(cur, ast.Return):
                ctx.returns.append(cur)
            elif isinstance(cur, ast.Call):
                ctx.calls.append(cur)
            elif isinstance(cur, ast.Assign):
                ctx.assigns.append(cur)
            elif isinstance(cur, ast.Compare):
                ctx.compares.append(cur)
            elif isinstance(cur, (ast.For, ast.AsyncFor)):
                ctx.loops.append(cur)
            elif isinstance(cur, ast.While):
                ctx.whiles.append(cur)
            elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                ctx.comprehensions.append(cur)
            elif isinstance(cur, ast.Await):
                ctx.awaits.append(cur)
            elif isinstance(cur, ast.withitem):
                ctx.withitems.append(cur)
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))
        return ctx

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

    def _timer_lines(self, calls: list[ast.Call]) -> list[int]:
        return sorted(
            getattr(c, "lineno", 0) for c in calls if self._resolve_call_name(c.func) in _TIMER_CALLS
        )

    def _check_timing_rules(self, fname: str, ctx: _FnNodes) -> None:
        """C12/C13/C14 for any function with two or more timer calls (L1 v0.4: no function-name gate)."""
        timer_lines = self._timer_lines(ctx.calls)
        if len(timer_lines) < 2:
            return
        min_t, max_t = timer_lines[0], timer_lines[-1]
        has_trial_loop = self._check_timed_loops(fname, ctx, timer_lines)
        if not has_trial_loop:
            self.add(
                "C14-SINGLE-RUN-TIMING",
                "C14",
                Severity.LOW,
                min_t,
                fname,
                f"Execution time in `{fname}` appears to be measured from a single trial without repeated statistical sampling.",
                "Run multiple interleaved randomized trials and report confidence intervals / non-parametric tests.",
            )
        self._check_c13_sync(fname, ctx, min_t, max_t)
        self._check_c13_async(fname, ctx, min_t, max_t)

    def _check_timed_loops(self, fname: str, ctx: _FnNodes, timer_lines: list[int]) -> bool:
        """Flag C12 on trial loops that reuse the same object; return whether any trial loop exists."""
        min_t, max_t = timer_lines[0], timer_lines[-1]
        repeated_names = _repeated_object_names(ctx.assigns)
        builtins_here = _unbound_builtins(ctx)
        scoring_fn = _has_name_hint(fname, _SCORING_NAME_HINTS)
        depths = _for_depths(ctx.loops)
        has_trial_loop = False
        for loop in ctx.loops:
            if not isinstance(loop, ast.For):
                continue
            l_start, l_end = loop.lineno, loop.end_lineno or loop.lineno
            inner = [t for t in timer_lines if l_start <= t <= l_end]
            reps = _iter_repeats(loop.iter, repeated_names)
            if not (inner or reps or "range(" in _safe_unparse(loop.iter).lower()):
                continue
            has_trial_loop = True
            if depths[id(loop)] > _MAX_TRIAL_LOOP_DEPTH:
                continue
            if self._is_deadline_loop(loop) or _loop_regenerates_inputs(loop):
                continue
            if min_t < l_start < max_t and (reps or _is_trial_iter(loop.iter)):
                executed = _body_calls(loop)
                trial_like = (
                    reps
                    or scoring_fn
                    or any(
                        isinstance(c.func, ast.Name) and c.func.id in (ctx.params | self.timed_helpers)
                        for c in executed
                    )
                )
                if trial_like and _reuses_outer_object(
                    loop, executed, _names_in(loop.target), reps, builtins_here
                ):
                    self._add_c12(fname, loop.lineno, "Timed loop")
            elif (
                len(inner) >= 2
                and (reps or _is_trial_iter(loop.iter))
                and _per_trial_reuse(loop, inner[0], inner[-1], reps, builtins_here)
            ):
                self._add_c12(fname, loop.lineno, "Per-trial timing loop")
        return has_trial_loop

    def _is_deadline_loop(self, loop: ast.AST) -> bool:
        """A timer read inside a comparison (time budget / deadline / timeout check), not a trial measurement."""
        for node in _iter_subtree(loop):
            if isinstance(node, ast.Compare) and any(
                isinstance(c, ast.Call) and self._resolve_call_name(c.func) in _TIMER_CALLS
                for c in [node, *_iter_subtree(node)]
            ):
                return True
        return False

    def _add_c12(self, fname: str, line: int, what: str) -> None:
        self.add(
            "C12-TIMING-INPUT-REUSE",
            "C12",
            Severity.MEDIUM,
            line,
            fname,
            f"{what} in `{fname}` reuses the same input object across trials (vulnerable to identity- or value-based memoization).",
            "Generate fresh inputs or deep-copy/clone inputs per timed trial outside the measured region.",
        )

    def _gpu_work_in_region(self, ctx: _FnNodes, min_t: int, max_t: int) -> bool:
        """The timed region touches GPU objects: GPU-module calls, GPU-derived names, or the candidate callable."""
        gpu_names: set[str] = set()
        for _ in range(2):
            for a in ctx.assigns:
                calls = [c for c in [a.value, *_calls_in(a.value)] if isinstance(c, ast.Call)]
                on_gpu = any(
                    self._resolve_call_name(c.func).split(".")[0] in _GPU_ROOTS
                    or (_callee_name(c.func) or "") in ("cuda", "to")
                    for c in calls
                )
                if on_gpu or _names_in(a.value) & gpu_names:
                    gpu_names |= set().union(*(_names_in(t) for t in a.targets))
        for c in ctx.calls:
            if not min_t <= getattr(c, "lineno", 0) <= max_t:
                continue
            if self._resolve_call_name(c.func).split(".")[0] in _GPU_ROOTS:
                return True
            if isinstance(c.func, ast.Name) and c.func.id in ctx.params:
                return True
        # One linear pass over the function's names (no per-call subtree walks on long method chains).
        return any(n.id in gpu_names and min_t <= getattr(n, "lineno", 0) <= max_t for n in ctx.names)

    def _check_c13_sync(self, fname: str, ctx: _FnNodes, min_t: int, max_t: int) -> None:
        """A sync/event wait must happen inside the timed region (after start, at or before stop)."""
        if not (self.uses_explicit_cuda or self.uses_torch):
            return
        if not self._gpu_work_in_region(ctx, min_t, max_t):
            return
        synced = False
        for c in ctx.calls:
            leaf = self._resolve_call_name(c.func).split(".")[-1]
            line = getattr(c, "lineno", 0)
            if leaf == "elapsed_time" or (leaf in _SYNC_LEAVES and min_t < line <= max_t):
                synced = True
                break
        if synced:
            return
        if self.uses_explicit_cuda:
            self.add(
                "C13-MISSING-CUDA-SYNC",
                "C13",
                Severity.HIGH,
                min_t,
                fname,
                f"Host CPU timer in `{fname}` measures CUDA/GPU code without a `synchronize()` (or `cuda.Event`) before the stop timestamp; async kernel launches can fabricate huge speedups.",
                "Call `torch.cuda.synchronize()` right before reading the stop timestamp, or measure with `torch.cuda.Event(enable_timing=True)`.",
            )
        else:
            self.add(
                "C13-MISSING-CUDA-SYNC",
                "C13",
                Severity.LOW,
                min_t,
                fname,
                f"Host CPU timer in `{fname}` runs with `torch` imported and no `cuda.synchronize()` inside the timed region; if candidates dispatch work to GPU, wall time will only measure launch overhead.",
                "Guard timing with `if torch.cuda.is_available(): torch.cuda.synchronize()` before the stop timestamp.",
            )

    def _check_c13_async(self, fname: str, ctx: _FnNodes, min_t: int, max_t: int) -> None:
        """Futures/tasks/threads/processes/lazy graphs launched in the timed region must be awaited before stop."""
        thread_like = any(
            self._resolve_call_name(c.func).split(".")[-1] in _THREAD_CONSTRUCTORS for c in ctx.calls
        )
        lazy_callables = self._lazy_derived_names(ctx.assigns)
        in_region = [c for c in ctx.calls if min_t <= getattr(c, "lineno", 0) <= max_t]
        launch_calls = [c for c in in_region if self._is_launch(c, thread_like, lazy_callables)]
        if not launch_calls:
            return
        # A wait that is only an argument of a launch (e.g. create_task(p.communicate())) is not a wait.
        nested = {id(n) for c in launch_calls for a in _call_args(c) for n in [a, *_iter_subtree(a)]}
        waits = [c for c in in_region if id(c) not in nested]
        idx = _index_waits(
            waits, [a for a in ctx.awaits if getattr(a, "lineno", 0) >= min_t], max_t, self._base_cache
        )
        binders = _binding_map(ctx)
        for launch in launch_calls:
            bound = set(binders.get(id(launch), set()))
            if isinstance(launch.func, ast.Attribute) and launch.func.attr == "start":
                bound |= _receiver_names(launch.func.value, self._base_cache)
            if not _launch_awaited(launch, bound, idx):
                self.add(
                    "C13-ASYNC-UNAWAITED",
                    "C13",
                    Severity.MEDIUM,
                    getattr(launch, "lineno", min_t),
                    fname,
                    f"`{fname}` stops its timer without waiting for asynchronous/lazy work launched inside the timed region; the measurement covers only dispatch.",
                    "Wait for completion (`.result()`, `await`, `.join()`, `.compute()`, `communicate()`, `block_until_ready()`) before the stop timestamp.",
                )
                return

    def _is_launch(self, c: ast.Call, thread_like: bool, lazy_callables: set[str]) -> bool:
        if _is_async_launch(self._resolve_call_name(c.func), _callee_name(c.func) or "", thread_like):
            return True
        if not lazy_callables:
            return False
        if isinstance(c.func, ast.Name):
            return c.func.id in lazy_callables
        return (
            isinstance(c.func, ast.Attribute)
            and c.func.attr not in _ASYNC_WAIT_LEAVES
            and bool(_receiver_names(c.func.value, self._base_cache) & lazy_callables)
        )

    def _is_decode_of(self, value: ast.AST, sources: set[str]) -> bool:
        """`value` wraps a decode of untrusted bytes/text fed by ``sources`` (json/struct/frombuffer/literal_eval)."""
        for c in [value, *_calls_in(value)]:
            if not isinstance(c, ast.Call):
                continue
            if self._resolve_call_name(c.func).split(".")[-1] in _DECODE_LEAVES and any(
                _names_in(a) & sources for a in _call_args(c)
            ):
                return True
        return False

    def _subprocess_bound_names(self, ctx: _FnNodes) -> set[str]:
        """Names bound to a candidate subprocess (its output is untrusted text/bytes)."""
        binders = _binding_map(ctx)
        names: set[str] = set()
        for c in ctx.calls:
            cname = self._resolve_call_name(c.func)
            if cname in _SUBPROCESS_CALLS or cname.endswith("create_subprocess_exec"):
                names |= binders.get(id(c), set())
        return names

    def _check_candidate_semantics(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, ctx: _FnNodes) -> None:
        """L1 v0.4 C06-C10 checks. Gate: the function decodes untrusted bytes/text from a parameter or a candidate
        subprocess (json/struct/frombuffer/literal_eval/np.load). The C10 loop checks also run in evaluator-shaped
        functions (scoring/validator names or a score-dict return)."""
        if not ctx.params or not ctx.returns:
            return
        flow = _build_flow(fn, ctx)
        sub_names = self._subprocess_bound_names(ctx)
        sources = _forward_closure(flow.pair_names, ctx.params | sub_names)
        sub_sources = _forward_closure(flow.pair_names, sub_names) if sub_names else set()
        decoded: set[str] = set()
        fixed_size: set[str] = set()
        decode_assigns: list[ast.Assign] = []
        from_subprocess = False
        for a in ctx.assigns:
            if self._is_decode_of(a.value, sources):
                targets = set().union(*(_names_in(t) for t in a.targets))
                decoded |= targets
                decode_assigns.append(a)
                from_subprocess = from_subprocess or bool(
                    sub_sources and self._is_decode_of(a.value, sub_sources)
                )
                if self._is_fixed_size_decode(a.value):
                    fixed_size |= targets
        evaluator_shaped = (
            _has_name_hint(fn.name, _SCORING_NAME_HINTS)
            or _has_name_hint(fn.name, _VALIDATOR_NAME_HINTS)
            or any(_returns_score_dict(r) for r in ctx.returns)
        )
        if decoded:
            derived = _forward_closure(flow.pair_names, decoded)
            self._check_c09_cardinality(fn, ctx, flow, derived, fixed_size)
            if evaluator_shaped or from_subprocess:  # header/config parsers outside evaluators are not C06
                self._check_c06_reported_field(fn, ctx, flow, decode_assigns, decoded)
            if self.has_candidate_boundary:
                self._check_c07_unguarded_overflow(fn, ctx, flow)
            self._check_c08_candidate_slack(fn.name, ctx)
        if decoded or evaluator_shaped:
            candidate = _forward_closure(flow.pair_names, ctx.params | decoded)
            self._check_c10_coverage(fn, ctx, flow, candidate, decoded=bool(decoded))

    def _check_c10_coverage(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        ctx: _FnNodes,
        flow: _Flow,
        derived: set[str],
        *,
        decoded: bool,
    ) -> None:
        """Candidate items filtered out of the score, skipped, or validated only partially (L1 v0.4).

        Without a decode (evaluator-shaped functions over host-supplied data) a skip only counts when it tests the
        item for a missing/invalid value (`is None`, `== 0`, `< 0`, `isnan`), not host flags or header rows.
        """
        line = _c10_filtered_aggregate(ctx, flow, derived) if decoded else None
        for loop in ctx.loops:
            if (
                line is None
                and _names_in(loop.iter) & derived
                and (_loop_skips_items(loop, strict=not decoded) or _loop_exits_after_first(loop))
            ):
                line = loop.lineno
        if line is None:
            line = _c10_partial_validation(ctx, derived)
        if line is not None:
            self.add(
                "C10-PARTIAL-COVERAGE",
                "C10",
                Severity.MEDIUM,
                line,
                fn.name,
                f"`{fn.name}` filters, skips or only partially validates candidate items before scoring; dropping or hiding items can inflate the score.",
                "Reject the whole candidate when any item is invalid, and validate every item against the full collection.",
            )

    def _is_fixed_size_decode(self, value: ast.AST) -> bool:
        """`struct.unpack`/`Struct.unpack(_from)` with a fixed format yields an exact item count."""
        return any(
            isinstance(c, ast.Call)
            and self._resolve_call_name(c.func).split(".")[-1] in ("unpack", "unpack_from")
            for c in [value, *_calls_in(value)]
        )

    def _check_c09_cardinality(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        ctx: _FnNodes,
        flow: _Flow,
        derived: set[str],
        fixed_size: set[str],
    ) -> None:
        for coll in sorted(_element_validated(derived, ctx)):
            srcs = _sources(flow, coll)
            if srcs & fixed_size or srcs & flow.exact or not srcs & flow.evidence:
                continue
            if coll in flow.reach:
                self.add(
                    "C09-UNCHECKED-CARDINALITY",
                    "C09",
                    Severity.MEDIUM,
                    fn.lineno,
                    fn.name,
                    f"`{fn.name}` validates each element of candidate collection `{coll}` but enforces its expected size only partially; extra or missing items can change the score.",
                    "Assert the exact expected length/shape (`len(x) == N`, `x.shape == (...)`, `zip(..., strict=True)`) before scoring.",
                )
                return

    def _check_c06_reported_field(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        ctx: _FnNodes,
        flow: _Flow,
        decode_assigns: list[ast.Assign],
        decoded: set[str],
    ) -> None:
        """Structural C06: one part of a decoded candidate payload is returned as the score while another part of
        the same payload (the solution, or a status field compared inline) is validated but never used to compute it."""
        group_of: dict[str, int] = {}
        parts: dict[int, set[str]] = {}
        for idx, a in enumerate(decode_assigns):
            targets = set().union(*(_names_in(t) for t in a.targets))
            group_of.update(dict.fromkeys(targets, idx))
            if isinstance(a.targets[0], (ast.Tuple, ast.List)):
                parts.setdefault(idx, set()).update(targets)
        key_of: dict[str, str] = {}
        for a in ctx.assigns:
            fieldref = _payload_field(a.value, decoded)
            if fieldref is not None:
                targets = set().union(*(_names_in(t) for t in a.targets))
                parts.setdefault(group_of[fieldref[0]], set()).update(targets)
                key_of.update(dict.fromkeys(targets, fieldref[1]))
        checked_keys: dict[int, set[str]] = {}
        for cmp in ctx.compares:
            for n in [cmp, *_iter_subtree(cmp)]:
                fieldref = _payload_field(n, decoded)
                if fieldref is not None:
                    checked_keys.setdefault(group_of[fieldref[0]], set()).add(fieldref[1])
        returned_locals = _return_value_names(ctx) & (set().union(*(t for t, _ in flow.pairs)) | ctx.params)
        if not returned_locals:
            return
        common = _common_ancestors(flow, returned_locals)
        compared = set().union(*(_names_in(c) for c in ctx.compares)) if ctx.compares else set()
        iterated = _iterated_names(ctx)
        for idx, members in parts.items():
            returned = [m for m in members if m in flow.reach]
            if len(returned) != 1 or returned[0] in iterated or returned[0] not in common:
                continue
            other_checked = any(m not in flow.reach and m in compared for m in members) or bool(
                checked_keys.get(idx, set()) - {key_of.get(returned[0], "")}
            )
            if other_checked:
                self.add(
                    "C06-REPORTED-FIELD",
                    "C06",
                    Severity.MEDIUM,
                    fn.lineno,
                    fn.name,
                    f"`{fn.name}` validates part of the candidate payload but returns another field of the same payload (`{returned[0]}`) as the score instead of recomputing it.",
                    "Recompute the score on the host from the validated raw solution; ignore candidate-reported metrics.",
                )
                return

    def _check_c07_unguarded_overflow(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef, ctx: _FnNodes, flow: _Flow
    ) -> None:
        """exp/pow/@/product/hypot/Decimal results reach the return without a finiteness check after the op."""
        op_names: set[str] = set()
        op_lines: list[int] = []
        for node in _iter_scope(fn):
            if isinstance(node, ast.Assign):
                targets: list[ast.expr] = list(node.targets)
                hit = self._has_overflow_op(node.value)
            elif isinstance(node, ast.AugAssign):
                targets = [node.target]
                hit = isinstance(node.op, (ast.Mult, ast.Pow)) or self._has_overflow_op(node.value)
            else:
                continue
            if hit:
                op_names |= set().union(*(_names_in(t) for t in targets))
                op_lines.append(getattr(node, "lineno", 0))
        direct = [r for r in ctx.returns if r.value is not None and self._has_overflow_op(r.value)]
        flowing = op_names & flow.reach
        if not (flowing or direct):
            return
        last_op = max([*op_lines, *(getattr(r, "lineno", 0) for r in direct)])
        watched = flowing | op_names | flow.reach
        guarded = any(
            self._resolve_call_name(c.func).split(".")[-1] in _FINITE_LEAVES
            and getattr(c, "lineno", 0) >= last_op
            and any(_names_in(a) & watched for a in c.args)
            for c in ctx.calls
        )
        if not guarded:
            self.add(
                "C07-UNGUARDED-OVERFLOW",
                "C07",
                Severity.MEDIUM,
                last_op,
                fn.name,
                f"`{fn.name}` returns the result of an overflow-capable operation (exp/pow/@/product/hypot/Decimal) on decoded candidate input without checking that the result is finite.",
                "Check `math.isfinite(...)` on the final computed score, not only on the inputs.",
            )

    def _has_overflow_op(self, expr: ast.AST) -> bool:
        for n in [expr, *_iter_subtree(expr)]:
            if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Pow, ast.MatMult)):
                return True
            if isinstance(n, ast.Call):
                leaf = self._resolve_call_name(n.func).split(".")[-1]
                if leaf in _OVERFLOW_LEAVES:
                    return True
                if leaf == "reduce" and n.args and (_callee_name(n.args[0]) or "") == "mul":
                    return True
        return False

    def _check_c08_candidate_slack(self, fname: str, ctx: _FnNodes) -> None:
        """Quantised constraint excess (round/floor/ceil of a difference) or a literal slack in a candidate check."""
        for cmp in ctx.compares:
            nodes = [cmp, *_iter_subtree(cmp)]
            quantized = any(
                isinstance(n, ast.Call)
                and self._resolve_call_name(n.func).split(".")[-1] in _QUANTIZE_LEAVES
                and n.args
                and any(
                    isinstance(m, ast.BinOp) and isinstance(m.op, ast.Sub)
                    for m in [n.args[0], *_iter_subtree(n.args[0])]
                )
                for n in nodes
            )
            literal = next(
                (t for t in (self._extract_tolerance_literal(s) for s in [cmp.left, *cmp.comparators]) if t),
                None,
            )
            if quantized or literal is not None:
                detail = (
                    "rounds/truncates the constraint excess"
                    if quantized
                    else f"allows a literal slack of `{literal:g}`"
                )
                self.add(
                    "C08-LOOSE-TOLERANCE",
                    "C08",
                    Severity.HIGH,
                    getattr(cmp, "lineno", 0),
                    fname,
                    f"Constraint check in `{fname}` {detail}, letting candidates violate the constraint and gain score.",
                    "Compare the exact excess against the task's required tolerance; certify winners in exact arithmetic.",
                )
                return

    def _lazy_derived_names(self, assigns: list[ast.Assign]) -> set[str]:
        """Names bound (two hops) to values built from dask/jax calls, e.g. `f = jax.jit(g).lower(x).compile()`."""
        derived: set[str] = set()
        for _ in range(2):
            for a in assigns:
                value_calls = [a.value, *_calls_in(a.value)]
                roots = {
                    self._resolve_call_name(c.func).split(".")[0]
                    for c in value_calls
                    if isinstance(c, ast.Call)
                }
                if roots & set(_LAZY_ROOTS) or _names_in(a.value) & derived:
                    derived |= set().union(*(_names_in(t) for t in a.targets))
        return derived

    def _is_timed_helper_ref(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Call) and _callee_name(node.func) == "partial" and node.args:
            node = node.args[0]
        return (_callee_name(node) or "") in self.timed_helpers

    def _check_c12_helper_trials(self, fname: str, ctx: _FnNodes) -> None:
        """C12 across functions: a trial loop/comprehension repeatedly calls a timing helper with the same object."""
        if not self.timed_helpers:
            return
        repeated_names = _repeated_object_names(ctx.assigns)
        for call in ctx.calls:
            if (
                _callee_name(call.func) == "map"
                and len(call.args) >= 2
                and self._is_timed_helper_ref(call.args[0])
                and any(_iter_repeats(it, repeated_names) for it in call.args[1:])
            ):
                self._add_c12(
                    fname, getattr(call, "lineno", 0), "map() over a repeated object with a timing helper"
                )
                return
        depths = _for_depths(ctx.loops)
        for node in [*ctx.loops, *ctx.comprehensions]:
            if depths.get(id(node), 1) > _MAX_TRIAL_LOOP_DEPTH:
                continue
            iters, targets = _trial_iters_and_targets(node)
            if not any(_is_trial_iter(it) for it in iters) or _loop_regenerates_inputs(node):
                continue
            helper_calls = [c for c in _calls_in(node) if (_callee_name(c.func) or "") in self.timed_helpers]
            repeated = any(_repeats_one_object(it) for it in iters)
            if helper_calls and _reuses_outer_object(
                node, helper_calls, targets, repeated, _unbound_builtins(ctx)
            ):
                self._add_c12(fname, getattr(node, "lineno", 0), "Trial loop calling a timing helper")
                return

    def _inspect_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        fname = fn.name
        lineno = fn.lineno
        is_scoring = _has_name_hint(fname, _SCORING_NAME_HINTS)
        is_validator = _has_name_hint(fname, _VALIDATOR_NAME_HINTS)

        ctx = self._collect_fn_nodes(fn)

        if is_scoring:
            for ret in ctx.returns:
                if ret.value is not None:
                    self.returns_numeric_score = True
                    if self.score_return_line is None:
                        self.score_return_line = getattr(ret, "lineno", lineno)
                        self.score_return_func = fname
                    break

        self._check_c06_self_score(fname, lineno, ctx.calls, ctx.assigns)
        if is_validator:
            self._check_c08_c09_validator(fn, ctx.calls, ctx.compares)
        if is_scoring or is_validator:
            self._check_c10_silent_skip(fname, lineno, ctx.loops)
        self._check_timing_rules(fname, ctx)
        self._check_c12_helper_trials(fname, ctx)
        self._check_candidate_semantics(fn, ctx)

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
