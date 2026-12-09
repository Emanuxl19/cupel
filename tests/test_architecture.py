"""Architectural & structural fitness tests for CUPEL (Python AST equivalent of ArchUnit).

Enforces:
- Package dependency direction and acyclicity across ``src/cupel``
- Zero runtime third-party dependencies in the core package
- Strict trust boundaries (static/certifier/spec_loader/metrics/primitives never execute code)
- Structural quality barriers: bounded function size & nesting depth, zero nested
  ``ast.walk`` loops, zero unbounded direct recursion, zero duplicate security constants,
  and strict ``allow_nan=False`` on all CLI JSON outputs.
"""

from __future__ import annotations

import ast
import sys
import unittest
from collections import defaultdict
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "cupel"

FORBIDDEN_EXEC_CALLS = {
    "exec",
    "eval",
    "compile",
    "__import__",
    "builtins.exec",
    "builtins.eval",
    "builtins.compile",
    "builtins.__import__",
}
FORBIDDEN_STATIC_IMPORTS = {
    "subprocess",
    "socket",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "importlib",
    "pickle",
    "dill",
    "marshal",
    "ctypes",
}
FORBIDDEN_PURE_IMPORTS = FORBIDDEN_STATIC_IMPORTS | {"ast", "os", "sys", "shutil", "tempfile"}

_MAX_FUNC_LINES = 125
_MAX_NESTING_DEPTH = 4
_RECURSION_CAP_PARAMS = frozenset({"depth", "_depth", "max_depth", "budget"})
_CONTROL_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
)


def _module_files() -> dict[str, Path]:
    """Return dotted internal module names (recursively including subpackages) -> file paths."""
    found: dict[str, Path] = {}
    for p in sorted(SRC_ROOT.rglob("*.py")):
        rel = p.relative_to(SRC_ROOT)
        if rel == Path("__init__.py"):
            continue
        parts = list(rel.with_suffix("").parts)
        mod_name = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
        found[mod_name] = p
    return found


def _resolve_relative_import(
    pkg_parts: tuple[str, ...],
    level: int,
    mod: str,
    names: list[ast.alias],
) -> set[str]:
    up = level - 1
    if up > len(pkg_parts):
        return {mod} if mod else {a.name for a in names if a.name != "*"}
    base = list(pkg_parts[: len(pkg_parts) - up])
    found: set[str] = set()
    if mod:
        target = ".".join([*base, mod])
        found.add(target)
        for alias in names:
            if alias.name != "*":
                found.add(f"{target}.{alias.name}")
    else:
        for alias in names:
            if alias.name != "*":
                found.add(".".join([*base, alias.name]))
    return found


def _parse_imports(
    path: Path,
    *,
    pkg_parts: tuple[str, ...] | None = None,
) -> tuple[set[str], set[str]]:
    """Return (top_level_external_imports, internal_cupel_module_names)."""
    if pkg_parts is None:
        try:
            rel = path.resolve().relative_to(SRC_ROOT.resolve())
            pkg_parts = tuple(rel.parent.parts)
        except ValueError:
            pkg_parts = ()

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    external: set[str] = set()
    internal: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "cupel":
                    sub = alias.name[len("cupel.") :] if alias.name.startswith("cupel.") else ""
                    if sub:
                        internal.add(sub)
                else:
                    external.add(root)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                internal.update(_resolve_relative_import(pkg_parts, node.level, mod, node.names))
            elif mod.startswith("cupel."):
                target = mod[len("cupel.") :]
                internal.add(target)
                for alias in node.names:
                    if alias.name != "*":
                        internal.add(f"{target}.{alias.name}")
            elif mod == "cupel":
                for alias in node.names:
                    if alias.name != "*":
                        internal.add(alias.name)
            elif mod:
                external.add(mod.split(".")[0])
    return external, internal


def _top_internal_deps(internal: set[str]) -> set[str]:
    return {m.split(".")[0] for m in internal}


def _dotted_call(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_call(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _find_direct_calls(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted_call(node.func)
            if dotted:
                calls.add(dotted)
    return calls


def _max_nesting(fn_node: ast.AST) -> int:
    """Measure max control-flow nesting depth inside a function (excluding nested defs)."""
    best = 0
    stack: list[tuple[ast.AST, int]] = [(ch, 0) for ch in ast.iter_child_nodes(fn_node)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_depth = depth + (1 if isinstance(node, _CONTROL_NODES) else 0)
        if next_depth > best:
            best = next_depth
        for ch in ast.iter_child_nodes(node):
            # elif chains should not double-count nesting relative to their parent if
            if isinstance(node, ast.If) and ch in node.orelse and isinstance(ch, ast.If):
                stack.append((ch, depth))
            else:
                stack.append((ch, next_depth))
    return best


def _is_ast_walk_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _dotted_call(node.func) in {"ast.walk", "walk"}


def _find_nested_ast_walk_violations(tree: ast.AST, name: str) -> list[str]:
    """Detect any ``ast.walk`` call nested inside an outer ``ast.walk`` loop or comprehension."""
    violations: list[str] = []
    stack: list[tuple[ast.AST, int | None]] = [(tree, None)]
    while stack:
        node, outer_walk_line = stack.pop()
        if isinstance(node, (ast.For, ast.AsyncFor)):
            is_walk_loop = _is_ast_walk_call(node.iter)
            if is_walk_loop and outer_walk_line is not None:
                violations.append(
                    f"{name}.py:{node.lineno} nested ast.walk inside ast.walk from L{outer_walk_line}"
                )
            body_walk = node.lineno if is_walk_loop else outer_walk_line
            stack.append((node.target, outer_walk_line))
            if not is_walk_loop:
                stack.append((node.iter, outer_walk_line))
            else:
                stack.extend((arg, outer_walk_line) for arg in ast.iter_child_nodes(node.iter))
            stack.extend((stmt, body_walk) for stmt in node.body)
            stack.extend((stmt, body_walk) for stmt in node.orelse)
            continue

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            cur_walk = outer_walk_line
            for gen in node.generators:
                is_walk_gen = _is_ast_walk_call(gen.iter)
                if is_walk_gen and cur_walk is not None:
                    violations.append(
                        f"{name}.py:{getattr(gen.iter, 'lineno', node.lineno)} nested ast.walk comprehension inside ast.walk from L{cur_walk}"
                    )
                if not is_walk_gen:
                    stack.append((gen.iter, cur_walk))
                else:
                    stack.extend((arg, cur_walk) for arg in ast.iter_child_nodes(gen.iter))
                    cur_walk = getattr(gen.iter, "lineno", node.lineno)
                stack.append((gen.target, cur_walk))
                stack.extend((cond, cur_walk) for cond in gen.ifs)
            if isinstance(node, ast.DictComp):
                stack.append((node.key, cur_walk))
                stack.append((node.value, cur_walk))
            else:
                stack.append((node.elt, cur_walk))
            continue

        if outer_walk_line is not None and _is_ast_walk_call(node):
            violations.append(
                f"{name}.py:{getattr(node, 'lineno', '?')} ast.walk call inside ast.walk loop from L{outer_walk_line}"
            )
        stack.extend((ch, outer_walk_line) for ch in ast.iter_child_nodes(node))
    return violations


def _collect_module_constants(tree: ast.Module, name: str) -> list[tuple[str, str]]:
    """Collect module-level uppercase constants from both ``Assign`` and ``AnnAssign``."""
    found: list[tuple[str, str]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            found.extend(
                (target.id, f"{name}.py:{stmt.lineno}")
                for target in stmt.targets
                if isinstance(target, ast.Name) and target.id.isupper() and len(target.id) >= 6
            )
        elif (
            isinstance(stmt, ast.AnnAssign)
            and stmt.value is not None
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id.isupper()
            and len(stmt.target.id) >= 6
        ):
            found.append((stmt.target.id, f"{name}.py:{stmt.lineno}"))
    return found


class TestCupelArchitecture(unittest.TestCase):
    def test_control_minimum_module_count(self) -> None:
        modules = _module_files()
        self.assertGreaterEqual(
            len(modules),
            10,
            f"Architecture control check failed: expected >= 10 modules in {SRC_ROOT}, got {sorted(modules)}",
        )

    def test_core_modules_use_only_stdlib(self) -> None:
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        for name, path in _module_files().items():
            external, _ = _parse_imports(path)
            non_stdlib = external - stdlib
            self.assertEqual(
                non_stdlib,
                set(),
                f"Module cupel.{name} imports non-stdlib runtime dependencies: {sorted(non_stdlib)}",
            )

    def test_models_and_primitives_have_no_internal_or_io_dependencies(self) -> None:
        for mod_name in ("models", "_primitives", "protocols"):
            path = SRC_ROOT / f"{mod_name}.py"
            self.assertTrue(path.exists(), f"cupel.{mod_name} must exist in src/cupel/")
            external, internal = _parse_imports(path)
            self.assertEqual(
                internal, set(), f"cupel.{mod_name} must not depend on internal modules: {internal}"
            )
            forbidden = external & FORBIDDEN_PURE_IMPORTS
            self.assertEqual(forbidden, set(), f"cupel.{mod_name} imports forbidden modules: {forbidden}")
            self.assertEqual(_find_direct_calls(path) & FORBIDDEN_EXEC_CALLS, set())

    def test_shared_safe_io_and_notebook_trust_boundaries(self) -> None:
        safe_io = SRC_ROOT / "_safe_io.py"
        self.assertTrue(safe_io.exists(), "cupel._safe_io must exist in src/cupel/")
        ext_io, int_io = _parse_imports(safe_io)
        # ``_primitives`` (portable name rules) is itself pinned to zero internal/IO deps above (SPEC-020).
        self.assertTrue(
            _top_internal_deps(int_io) <= {"_primitives"},
            f"cupel._safe_io may only depend on cupel._primitives, got: {int_io}",
        )
        self.assertEqual(ext_io & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(safe_io) & FORBIDDEN_EXEC_CALLS, set())

        nb = SRC_ROOT / "_notebook.py"
        self.assertTrue(nb.exists(), "cupel._notebook must exist in src/cupel/")
        ext_nb, int_nb = _parse_imports(nb)
        self.assertEqual(int_nb, set(), f"cupel._notebook must have no internal deps, got: {int_nb}")
        self.assertEqual(ext_nb & FORBIDDEN_PURE_IMPORTS, set())
        self.assertEqual(_find_direct_calls(nb) & FORBIDDEN_EXEC_CALLS, set())

    def test_static_audit_trust_boundary(self) -> None:
        path = SRC_ROOT / "static_audit.py"
        external, internal = _parse_imports(path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"models", "_notebook"},
            f"cupel.static_audit may only import models/_notebook, got: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(path) & FORBIDDEN_EXEC_CALLS, set())

    def test_dir_audit_trust_boundary(self) -> None:
        path = SRC_ROOT / "dir_audit.py"
        self.assertTrue(path.exists(), "cupel.dir_audit must exist in src/cupel/")
        external, internal = _parse_imports(path)
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        self.assertEqual(external - stdlib, set(), f"cupel.dir_audit imports non-stdlib: {external - stdlib}")
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"models", "static_audit", "_safe_io", "_primitives"},
            f"cupel.dir_audit has disallowed internal deps: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(path) & FORBIDDEN_EXEC_CALLS, set())

    def test_certifier_trust_boundary_if_present(self) -> None:
        cert_path = SRC_ROOT / "certifier.py"
        self.assertTrue(cert_path.exists(), "cupel.certifier must exist in src/cupel/")
        cert_modules = [cert_path, *sorted((SRC_ROOT / "certifiers").rglob("*.py"))]
        self.assertGreaterEqual(len(cert_modules), 6, "Expected modular cupel/certifiers/*.py backends")
        for mod_path in cert_modules:
            external, internal = _parse_imports(mod_path)
            top_internal = _top_internal_deps(internal)
            # ``_primitives`` is allowed: it is itself pinned to zero internal/IO deps above (SPEC-019).
            self.assertTrue(
                top_internal <= {"models", "_notebook", "protocols", "certifiers", "_primitives"},
                f"{mod_path.name} has disallowed internal deps: {top_internal}",
            )
            self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
            self.assertEqual(_find_direct_calls(mod_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_runner_trust_boundary(self) -> None:
        runner_path = SRC_ROOT / "runner.py"
        self.assertTrue(runner_path.exists(), "cupel.runner must exist in src/cupel/")
        external, internal = _parse_imports(runner_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"sandbox", "_primitives", "_safe_io"},
            f"cupel.runner may only import sandbox/_primitives/_safe_io, got: {top_internal}",
        )
        forbidden_deser = {"pickle", "dill", "marshal", "ctypes", "importlib"}
        self.assertEqual(external & forbidden_deser, set())
        self.assertEqual(_find_direct_calls(runner_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_spec_loader_trust_boundary(self) -> None:
        spec_path = SRC_ROOT / "spec_loader.py"
        self.assertTrue(spec_path.exists(), "cupel.spec_loader must exist in src/cupel/")
        external, internal = _parse_imports(spec_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"_primitives", "_safe_io"},
            f"cupel.spec_loader may only import _primitives/_safe_io, got: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(spec_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_pipeline_trust_boundary(self) -> None:
        pipe_path = SRC_ROOT / "pipeline.py"
        self.assertTrue(pipe_path.exists(), "cupel.pipeline must exist in src/cupel/")
        external, internal = _parse_imports(pipe_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"spec_loader", "runner", "certifier", "_primitives"},
            f"cupel.pipeline may only compose spec_loader/runner/certifier/_primitives, got: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(pipe_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_metrics_trust_boundary(self) -> None:
        metrics_path = SRC_ROOT / "metrics.py"
        self.assertTrue(metrics_path.exists(), "cupel.metrics must exist in src/cupel/")
        external, internal = _parse_imports(metrics_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"models", "static_audit"},
            f"cupel.metrics must remain pure offline (models/static_audit only), got: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(metrics_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_redteam_trust_boundary(self) -> None:
        redteam_path = SRC_ROOT / "redteam.py"
        self.assertTrue(redteam_path.exists(), "cupel.redteam must exist in src/cupel/")
        external, internal = _parse_imports(redteam_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"models", "static_audit", "dynamic_audit", "_primitives", "_safe_io"},
            f"cupel.redteam has unexpected internal deps: {top_internal}",
        )
        forbidden_rt_imports = {
            "subprocess",
            "pickle",
            "dill",
            "marshal",
            "importlib",
            "ctypes",
            "ftplib",
            "smtplib",
        }
        self.assertEqual(external & forbidden_rt_imports, set())
        self.assertEqual(_find_direct_calls(redteam_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_adapters_trust_boundary(self) -> None:
        adapters_path = SRC_ROOT / "adapters.py"
        self.assertTrue(adapters_path.exists(), "cupel.adapters must exist in src/cupel/")
        external, internal = _parse_imports(adapters_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"pipeline", "protocols", "_primitives"},
            f"cupel.adapters has disallowed internal deps: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(adapters_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_overhead_trust_boundary(self) -> None:
        overhead_path = SRC_ROOT / "overhead.py"
        self.assertTrue(overhead_path.exists(), "cupel.overhead must exist in src/cupel/")
        external, internal = _parse_imports(overhead_path)
        top_internal = _top_internal_deps(internal)
        self.assertTrue(
            top_internal <= {"runner", "_primitives"},
            f"cupel.overhead has disallowed internal deps: {top_internal}",
        )
        self.assertEqual(external & FORBIDDEN_STATIC_IMPORTS, set())
        self.assertEqual(_find_direct_calls(overhead_path) & FORBIDDEN_EXEC_CALLS, set())

    def test_non_cli_modules_do_not_import_cli(self) -> None:
        for name, path in _module_files().items():
            if name == "cli" or name.startswith("cli."):
                continue
            _, internal = _parse_imports(path)
            self.assertNotIn(
                "cli", _top_internal_deps(internal), f"cupel.{name} must not depend on cupel.cli"
            )

    def test_no_circular_dependencies(self) -> None:
        graph: dict[str, set[str]] = {}
        modules = _module_files()
        for name, path in modules.items():
            _, internal = _parse_imports(path)
            deps: set[str] = set()
            for dep in internal:
                cand = dep
                while cand:
                    if cand in modules:
                        deps.add(cand)
                        break
                    if "." not in cand:
                        break
                    cand = cand.rsplit(".", 1)[0]
            deps.discard(name)
            graph[name] = deps

        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str, trail: list[str]) -> None:
            if node in visiting:
                cycle = " -> ".join(trail + [node])
                self.fail(f"Circular dependency detected: {cycle}")
            if node in visited:
                return
            visiting.add(node)
            for nxt in sorted(graph.get(node, set())):
                dfs(nxt, trail + [node])
            visiting.remove(node)
            visited.add(node)

        for mod in sorted(graph):
            dfs(mod, [])

    # ------------------------------------------------------------------
    # Structural Quality Barriers (enforce anti-monolith, anti-DoS, DRY)
    # ------------------------------------------------------------------

    def test_max_nesting_depth_and_function_size(self) -> None:
        violations: list[str] = []
        for name, path in _module_files().items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                nest = _max_nesting(node)
                if length > _MAX_FUNC_LINES:
                    violations.append(
                        f"{name}.py:{node.lineno} {node.name} length={length} > {_MAX_FUNC_LINES}"
                    )
                if nest > _MAX_NESTING_DEPTH:
                    violations.append(
                        f"{name}.py:{node.lineno} {node.name} nesting={nest} > {_MAX_NESTING_DEPTH}"
                    )
        self.assertEqual(
            violations,
            [],
            "Structural monolith/nesting barrier violated:\n  " + "\n  ".join(violations),
        )

    def test_no_nested_ast_walk_loops(self) -> None:
        violations: list[str] = []
        for name, path in _module_files().items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            violations.extend(_find_nested_ast_walk_violations(tree, name))
        self.assertEqual(
            violations,
            [],
            "Nested ast.walk O(N^2) barrier violated:\n  " + "\n  ".join(violations),
        )

    def test_no_unbounded_self_recursion(self) -> None:
        violations: list[str] = []
        for name, path in _module_files().items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                params = {
                    a.arg
                    for a in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    )
                }
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.Call):
                        continue
                    is_self_call = (isinstance(sub.func, ast.Name) and sub.func.id == node.name) or (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in {"self", "cls"}
                        and sub.func.attr == node.name
                    )
                    if is_self_call and not (params & _RECURSION_CAP_PARAMS):
                        violations.append(
                            f"{name}.py:{node.lineno} {node.name} calls itself at L{sub.lineno} without a depth/budget cap parameter"
                        )
                        break
        self.assertEqual(
            violations,
            [],
            "Unbounded direct recursion barrier violated:\n  " + "\n  ".join(violations),
        )

    def test_no_duplicate_shared_constants(self) -> None:
        const_defs: dict[str, list[str]] = defaultdict(list)
        for name, path in _module_files().items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for const_name, loc in _collect_module_constants(tree, name):
                const_defs[const_name].append(loc)
        dups = {k: v for k, v in const_defs.items() if len(v) > 1}
        self.assertEqual(dups, {}, f"Duplicate module-level constants across src/cupel: {dups}")

    def test_cli_json_dumps_disallows_nan(self) -> None:
        cli_path = SRC_ROOT / "cli.py"
        tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
        bad: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dotted_call(node.func) == "json.dumps":
                has_allow_nan_false = any(
                    kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                    for kw in node.keywords
                )
                if not has_allow_nan_false:
                    bad.append(node.lineno)
        self.assertEqual(bad, [], f"cli.py json.dumps calls missing allow_nan=False at lines: {bad}")


if __name__ == "__main__":
    unittest.main()
