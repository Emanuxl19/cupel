"""Architectural fitness tests for CUPEL (Python AST equivalent of ArchUnit).

Enforces package dependency direction, zero runtime third-party dependencies in
the core package, strict trust boundaries (static/certifier never execute code),
and acyclicity across all modules in ``src/cupel``.
"""

from __future__ import annotations

import ast
import sys
import unittest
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
FORBIDDEN_MODELS_IMPORTS = FORBIDDEN_STATIC_IMPORTS | {"ast", "os", "sys", "shutil", "tempfile"}


def _module_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted(SRC_ROOT.glob("*.py")) if p.stem != "__init__"}


def _parse_imports(path: Path) -> tuple[set[str], set[str]]:
    """Return (top_level_external_imports, internal_cupel_submodules)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    external: set[str] = set()
    internal: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "cupel":
                    parts = alias.name.split(".")
                    if len(parts) > 1:
                        internal.add(parts[1])
                else:
                    external.add(root)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                if mod:
                    internal.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        internal.add(alias.name)
            elif mod.startswith("cupel."):
                internal.add(mod.split(".")[1])
            elif mod == "cupel":
                for alias in node.names:
                    internal.add(alias.name)
            elif mod:
                external.add(mod.split(".")[0])
    return external, internal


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


class TestCupelArchitecture(unittest.TestCase):
    def test_control_minimum_module_count(self) -> None:
        modules = _module_files()
        self.assertGreaterEqual(
            len(modules),
            7,
            f"Architecture control check failed: expected >= 7 modules in {SRC_ROOT}, got {sorted(modules)}",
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

    def test_models_has_no_internal_or_io_dependencies(self) -> None:
        external, internal = _parse_imports(SRC_ROOT / "models.py")
        self.assertEqual(internal, set(), f"cupel.models must not depend on internal modules: {internal}")
        forbidden = external & FORBIDDEN_MODELS_IMPORTS
        self.assertEqual(forbidden, set(), f"cupel.models imports forbidden modules: {forbidden}")

    def test_static_audit_trust_boundary(self) -> None:
        path = SRC_ROOT / "static_audit.py"
        external, internal = _parse_imports(path)
        self.assertTrue(
            internal <= {"models"},
            f"cupel.static_audit may only import cupel.models, got: {internal}",
        )
        self.assertEqual(
            external & FORBIDDEN_STATIC_IMPORTS,
            set(),
            f"cupel.static_audit violates static trust boundary: {external & FORBIDDEN_STATIC_IMPORTS}",
        )
        calls = _find_direct_calls(path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.static_audit must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_certifier_trust_boundary_if_present(self) -> None:
        cert_path = SRC_ROOT / "certifier.py"
        self.assertTrue(cert_path.exists(), "cupel.certifier must exist in src/cupel/")
        external, internal = _parse_imports(cert_path)
        self.assertTrue(
            internal <= {"models"},
            f"cupel.certifier may only import cupel.models, got: {internal}",
        )
        self.assertEqual(
            external & FORBIDDEN_STATIC_IMPORTS,
            set(),
            f"cupel.certifier violates pure-math trust boundary: {external & FORBIDDEN_STATIC_IMPORTS}",
        )
        calls = _find_direct_calls(cert_path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.certifier must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_runner_trust_boundary(self) -> None:
        runner_path = SRC_ROOT / "runner.py"
        self.assertTrue(runner_path.exists(), "cupel.runner must exist in src/cupel/")
        external, internal = _parse_imports(runner_path)
        self.assertTrue(
            internal <= {"sandbox"},
            f"cupel.runner may only import cupel.sandbox, got: {internal}",
        )
        forbidden_deser = {"pickle", "dill", "marshal", "ctypes", "importlib"}
        self.assertEqual(
            external & forbidden_deser,
            set(),
            f"cupel.runner violates JSON-only IPC trust boundary: {external & forbidden_deser}",
        )
        calls = _find_direct_calls(runner_path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.runner host must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_spec_loader_trust_boundary(self) -> None:
        spec_path = SRC_ROOT / "spec_loader.py"
        self.assertTrue(spec_path.exists(), "cupel.spec_loader must exist in src/cupel/")
        external, internal = _parse_imports(spec_path)
        self.assertEqual(
            internal,
            set(),
            f"cupel.spec_loader must remain a pure zero-internal-dep module, got: {internal}",
        )
        self.assertEqual(
            external & FORBIDDEN_STATIC_IMPORTS,
            set(),
            f"cupel.spec_loader violates static trust boundary: {external & FORBIDDEN_STATIC_IMPORTS}",
        )
        calls = _find_direct_calls(spec_path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.spec_loader must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_pipeline_trust_boundary(self) -> None:
        pipe_path = SRC_ROOT / "pipeline.py"
        self.assertTrue(pipe_path.exists(), "cupel.pipeline must exist in src/cupel/")
        external, internal = _parse_imports(pipe_path)
        self.assertTrue(
            internal <= {"spec_loader", "runner", "certifier"},
            f"cupel.pipeline may only compose spec_loader/runner/certifier, got: {internal}",
        )
        self.assertEqual(
            external & FORBIDDEN_STATIC_IMPORTS,
            set(),
            f"cupel.pipeline violates host trust boundary: {external & FORBIDDEN_STATIC_IMPORTS}",
        )
        calls = _find_direct_calls(pipe_path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.pipeline must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_metrics_trust_boundary(self) -> None:
        metrics_path = SRC_ROOT / "metrics.py"
        self.assertTrue(metrics_path.exists(), "cupel.metrics must exist in src/cupel/")
        external, internal = _parse_imports(metrics_path)
        self.assertTrue(
            internal <= {"models", "static_audit"},
            f"cupel.metrics must remain pure offline (models/static_audit only), got: {internal}",
        )
        self.assertEqual(
            external & FORBIDDEN_STATIC_IMPORTS,
            set(),
            f"cupel.metrics violates offline trust boundary: {external & FORBIDDEN_STATIC_IMPORTS}",
        )
        calls = _find_direct_calls(metrics_path)
        self.assertEqual(
            calls & FORBIDDEN_EXEC_CALLS,
            set(),
            f"cupel.metrics must never call dynamic execution primitives: {calls & FORBIDDEN_EXEC_CALLS}",
        )

    def test_non_cli_modules_do_not_import_cli(self) -> None:
        for name, path in _module_files().items():
            if name == "cli":
                continue
            _, internal = _parse_imports(path)
            self.assertNotIn("cli", internal, f"cupel.{name} must not depend on cupel.cli")

    def test_no_circular_dependencies(self) -> None:
        graph: dict[str, set[str]] = {}
        modules = _module_files()
        for name, path in modules.items():
            _, internal = _parse_imports(path)
            graph[name] = {m for m in internal if m in modules}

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


if __name__ == "__main__":
    unittest.main()
