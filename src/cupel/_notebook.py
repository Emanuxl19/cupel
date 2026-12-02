"""Pure stdlib Jupyter notebook (``.ipynb``) code-cell extractor for CUPEL."""

from __future__ import annotations

import json


def _sanitize_cell_lines(lines: list[str]) -> str:
    cleaned: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("%", "!", "?")):
            cleaned.append(f"# [ipython-magic] {line.rstrip()}")
        else:
            cleaned.append(line.rstrip("\r\n"))
    return "\n".join(cleaned)


def extract_notebook_code_cells(raw_text: str) -> list[str]:
    """Parse ``raw_text`` as a Jupyter notebook and return sanitized Python code cells."""
    nb = json.loads(raw_text)
    if not isinstance(nb, dict):
        raise ValueError("Notebook root must be a JSON object.")
    raw_cells = nb.get("cells", [])
    if not isinstance(raw_cells, list):
        raise ValueError("Notebook 'cells' field must be a list.")

    cells_out: list[str] = []
    for cell in raw_cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, str):
            lines = src.splitlines()
        elif isinstance(src, list):
            lines = [line for line in src if isinstance(line, str)]
        else:
            continue
        cells_out.append(_sanitize_cell_lines(lines))
    return cells_out
