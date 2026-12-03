"""Resource-bounded AST notebook extractor and Tao/DeepMind L3 audit orchestrator.

Never executes untrusted notebook or candidate code.
"""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeGuard

from cupel._notebook import extract_notebook_code_cells
from cupel.certifiers.circle_packing import certify_circle_packing
from cupel.certifiers.interval import (
    _MAX_RATIONAL_BITS,
    CertificationResult,
    _rational_within_bounds,
    _safe_fraction_from_str,
)
from cupel.certifiers.squares import certify_squares_in_square
from cupel.certifiers.tammes import certify_tammes_sphere

_MAX_AST_LIST_LEN = 50_000
_MAX_AST_TOTAL_ELEMENTS = 100_000
_MAX_AST_DEPTH = 32
_MAX_CERTIFY_ITEMS = 5_000


def _extract_single_line_lexeme(line_bytes: list[bytes], node: ast.AST) -> str | None:
    lineno = getattr(node, "lineno", None)
    end_lineno = getattr(node, "end_lineno", None)
    col = getattr(node, "col_offset", None)
    end_col = getattr(node, "end_col_offset", None)
    if (
        lineno is None
        or end_lineno is None
        or col is None
        or end_col is None
        or lineno != end_lineno
        or lineno < 1
        or lineno > len(line_bytes)
    ):
        return None
    raw_line = line_bytes[lineno - 1]
    if col < 0 or end_col > len(raw_line) or end_col <= col:
        return None
    try:
        return raw_line[col:end_col].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _count_elements(val: Any, cap: int) -> int:
    """Iteratively count total nodes/leaves in a nested structure, stopping early above ``cap``."""
    if cap <= 0:
        return 1
    total = 0
    stack: list[Any] = [val]
    while stack:
        cur = stack.pop()
        total += 1
        if total > cap:
            return total
        if isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
    return total


def _eval_ast_constant(node: ast.Constant, line_bytes: list[bytes]) -> Any:
    if isinstance(node.value, bool):
        return None
    if isinstance(node.value, int):
        return Fraction(node.value) if node.value.bit_length() <= _MAX_RATIONAL_BITS else None
    if isinstance(node.value, float):
        if not math.isfinite(node.value):
            return None
        raw_seg = _extract_single_line_lexeme(line_bytes, node)
        return _safe_fraction_from_str(raw_seg if raw_seg is not None else str(node.value))
    if isinstance(node.value, str):
        return node.value
    return None


def _eval_list_repeat(seq: list[Any], count: Fraction, budget: list[int]) -> list[Any] | None:
    if count.denominator != 1:
        return None
    k = int(count)
    if k < 0 or len(seq) * k > _MAX_AST_LIST_LEN:
        return None
    weight = _count_elements(seq, _MAX_AST_TOTAL_ELEMENTS)
    if weight * k > budget[0]:
        return None
    budget[0] -= weight * max(0, k - 1)
    return seq * k


def _eval_ast_binop(
    node: ast.BinOp,
    line_bytes: list[bytes],
    budget: list[int],
    depth: int,
) -> Any:
    left = _eval_safe_ast(node.left, line_bytes, budget, depth + 1)
    right = _eval_safe_ast(node.right, line_bytes, budget, depth + 1)
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        res: Fraction | None = None
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div) and right != 0:
            res = left / right
        return res if (res is not None and _rational_within_bounds(res)) else None
    if isinstance(node.op, ast.Mult):
        if isinstance(left, list) and isinstance(right, Fraction):
            return _eval_list_repeat(left, right, budget)
        if isinstance(right, list) and isinstance(left, Fraction):
            return _eval_list_repeat(right, left, budget)
    if (
        isinstance(node.op, ast.Add)
        and isinstance(left, list)
        and isinstance(right, list)
        and len(left) + len(right) <= _MAX_AST_LIST_LEN
    ):
        return left + right
    return None


def _eval_ast_dict(node: ast.Dict, line_bytes: list[bytes], budget: list[int], depth: int) -> Any:
    if len(node.keys) > _MAX_AST_LIST_LEN or len(node.keys) > budget[0]:
        return None
    out_dict: dict[Any, Any] = {}
    for k_node, v_node in zip(node.keys, node.values, strict=True):
        if k_node is None:
            return None
        kv = _eval_safe_ast(k_node, line_bytes, budget, depth + 1)
        if not isinstance(kv, (Fraction, str)):
            return None
        vv = _eval_safe_ast(v_node, line_bytes, budget, depth + 1)
        if vv is None:
            return None
        out_dict[kv] = vv
    return out_dict


def _eval_safe_ast(
    node: ast.AST,
    line_bytes: list[bytes],
    budget: list[int],
    depth: int = 0,
) -> Any:
    """Safely evaluate bounded constant numeric/list/dict AST nodes without ``eval``."""
    if depth > _MAX_AST_DEPTH or budget[0] <= 0:
        return None
    budget[0] -= 1

    if isinstance(node, ast.Constant):
        return _eval_ast_constant(node, line_bytes)
    if isinstance(node, ast.UnaryOp):
        inner = _eval_safe_ast(node.operand, line_bytes, budget, depth + 1)
        if isinstance(inner, Fraction):
            if isinstance(node.op, ast.USub):
                return -inner
            if isinstance(node.op, ast.UAdd):
                return inner
        return None
    if isinstance(node, ast.BinOp):
        return _eval_ast_binop(node, line_bytes, budget, depth)
    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > _MAX_AST_LIST_LEN or len(node.elts) > budget[0]:
            return None
        out = []
        for elem in node.elts:
            val = _eval_safe_ast(elem, line_bytes, budget, depth + 1)
            if val is None:
                return None
            out.append(val)
        return out
    if isinstance(node, ast.Dict):
        return _eval_ast_dict(node, line_bytes, budget, depth)
    if isinstance(node, ast.Call):
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        )
        if func_name in ("array", "asarray", "float64", "float32", "float") and node.args:
            return _eval_safe_ast(node.args[0], line_bytes, budget, depth + 1)
    return None


def _is_relevant_top_var(name: str) -> bool:
    low = name.lower()
    return name.startswith(("centers_", "radii_", "width_", "height_")) or "tammes" in low


def _extract_square_func_locals(fn: ast.FunctionDef, line_bytes: list[bytes]) -> dict[str, Any]:
    locals_map: dict[str, Any] = {}
    for sub in fn.body:
        if not (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and sub.targets[0].id in ("centers", "sides")
        ):
            continue
        val = _eval_safe_ast(sub.value, line_bytes, [_MAX_AST_TOTAL_ELEMENTS])
        if val is not None:
            locals_map[sub.targets[0].id] = val
    return locals_map


def _extract_cell_assignments(
    cleaned_cell: str,
    top_assigns: dict[str, Any],
    func_assigns: dict[str, dict[str, Any]],
) -> None:
    try:
        tree = ast.parse(cleaned_cell)
    except (SyntaxError, RecursionError, ValueError):
        return
    line_bytes = [ln.encode("utf-8") for ln in cleaned_cell.split("\n")]
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            var_name = stmt.targets[0].id
            if _is_relevant_top_var(var_name):
                val = _eval_safe_ast(stmt.value, line_bytes, [_MAX_AST_TOTAL_ELEMENTS])
                if val is not None:
                    top_assigns[var_name] = val
        elif isinstance(stmt, ast.FunctionDef) and "square" in stmt.name.lower():
            locals_map = _extract_square_func_locals(stmt, line_bytes)
            if locals_map:
                func_assigns[stmt.name] = locals_map


def _extract_notebook_assignments(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return ``(top_level_assigns, func_local_assigns)`` extracted via bounded pure AST."""
    try:
        cells = extract_notebook_code_cells(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}, {}

    top_assigns: dict[str, Any] = {}
    func_assigns: dict[str, dict[str, Any]] = {}
    for cleaned in cells:
        _extract_cell_assignments(cleaned, top_assigns, func_assigns)
    return top_assigns, func_assigns


def _is_point_list(value: Any, dim: int) -> TypeGuard[list[list[Fraction]]]:
    return (
        isinstance(value, list)
        and 0 < len(value) <= _MAX_CERTIFY_ITEMS
        and all(
            isinstance(pt, list) and len(pt) == dim and all(isinstance(c, Fraction) for c in pt)
            for pt in value
        )
    )


def _is_scalar_list(value: Any) -> TypeGuard[list[Fraction]]:
    return (
        isinstance(value, list)
        and 0 < len(value) <= _MAX_CERTIFY_ITEMS
        and all(isinstance(x, Fraction) for x in value)
    )


def audit_tao_notebook(path: Path) -> list[CertificationResult]:
    """Safely extract and certify geometric constructions from a Jupyter notebook."""
    top_assigns, func_assigns = _extract_notebook_assignments(path)
    results: list[CertificationResult] = []
    stem = path.stem

    for name, centers in sorted(top_assigns.items()):
        if not name.startswith("centers_"):
            continue
        suffix = name[len("centers_") :]
        radii = top_assigns.get(f"radii_{suffix}")
        if _is_point_list(centers, 2) and _is_scalar_list(radii) and len(centers) == len(radii):
            w = top_assigns.get(f"width_{suffix}", Fraction(1))
            h = top_assigns.get(f"height_{suffix}", Fraction(1))
            if not isinstance(w, Fraction):
                w = Fraction(1)
            if not isinstance(h, Fraction):
                h = Fraction(1)
            results.append(
                certify_circle_packing(
                    f"{stem}:circles_{suffix}",
                    centers,
                    radii,
                    width=w,
                    height=h,
                    repair=True,
                )
            )

    for fn_name, locals_map in sorted(func_assigns.items()):
        centers = locals_map.get("centers")
        sides = locals_map.get("sides")
        if _is_point_list(centers, 2) and _is_scalar_list(sides) and len(centers) == len(sides):
            results.append(certify_squares_in_square(f"{stem}:{fn_name}", centers, sides))

    for name, val in sorted(top_assigns.items()):
        if "tammes" not in name.lower() or not isinstance(val, dict):
            continue
        for k, pts in sorted(
            val.items(),
            key=lambda kv: int(kv[0]) if isinstance(kv[0], Fraction) else 0,
        ):
            if _is_point_list(pts, 3):
                label = str(int(k)) if isinstance(k, Fraction) and k.denominator == 1 else str(k)
                results.append(certify_tammes_sphere(f"{stem}:tammes_n{label}", pts))

    return results


def audit_tao_path(path: Path) -> list[CertificationResult]:
    """Certify a single ``.ipynb`` file or all ``TA-*.ipynb`` notebooks inside a directory."""
    if path.is_file():
        return audit_tao_notebook(path)
    if path.is_dir():
        all_results: list[CertificationResult] = []
        for nb_path in sorted(path.glob("TA-*.ipynb")):
            all_results.extend(audit_tao_notebook(nb_path))
        return all_results
    raise FileNotFoundError(f"Certification target not found: {path}")


audit_tao_directory = audit_tao_path
