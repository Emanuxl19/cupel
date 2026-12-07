"""Stdlib-only smoke test for an installed ``cupel-guard`` release wheel (SPEC-021).

Runs the installed ``cupel-guard`` console script through ``--version``, then
``init`` -> ``validate-spec`` -> ``evaluate`` for all three built-in templates
(``circle-packing``, ``cap-set``, ``matmul-tensor``) in an isolated temporary
directory and asserts strict certified scores, ordered bounds, and finite fitness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import sysconfig
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

# Exact rational sum of the 26 binary64 radii emitted by the circle-packing seed template:
# cols = ceil(sqrt(26)) = 6, rows = ceil(26 / 6) = 5 -> radius = 0.99 * min(1/12, 1/10) = 0.99 * (1.0 / 12).
_CIRCLE_PACKING_EXACT_SUM = Fraction(0.99 * (1.0 / 12)) * 26
_CAP_SET_EXPECTED_SCORE = 256.0
_MATMUL_EXPECTED_SCORE = 8.0
_MATMUL_EXPECTED_FITNESS = 1.0 / 9.0


def _fraction_to_float_lo(value: Fraction) -> float:
    approx = float(value)
    return math.nextafter(approx, -math.inf) if Fraction(approx) > value else approx


def _fraction_to_float_hi(value: Fraction) -> float:
    approx = float(value)
    return math.nextafter(approx, math.inf) if Fraction(approx) < value else approx


def _resolve_cli_command(use_python_module: bool) -> list[str]:
    if use_python_module:
        return [sys.executable, "-m", "cupel.cli"]
    names = ("cupel-guard.exe", "cupel-guard") if os.name == "nt" else ("cupel-guard",)
    candidate_dirs: list[Path] = []
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        candidate_dirs.append(Path(scripts_dir))
    # Preserve symlinked POSIX virtualenv paths: do NOT call .resolve() on sys.executable.
    exe_parent = Path(sys.executable).parent
    if exe_parent not in candidate_dirs:
        candidate_dirs.append(exe_parent)
    for directory in candidate_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return [str(candidate)]
    raise RuntimeError(
        f"Installed console script 'cupel-guard' not found in {[str(d) for d in candidate_dirs]}"
    )


def _clean_env(use_python_module: bool) -> dict[str, str]:
    env = dict(os.environ)
    if not use_python_module:
        env.pop("PYTHONPATH", None)
    else:
        raw_pp = env.get("PYTHONPATH", "")
        if raw_pp:
            resolved = [str(Path(part).resolve()) for part in raw_pp.split(os.pathsep) if part]
            env["PYTHONPATH"] = os.pathsep.join(resolved)
    env["PYTHONUTF8"] = "1"
    return env


def _run_cli(cmd_prefix: list[str], args: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    proc = subprocess.run(
        [*cmd_prefix, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join([*cmd_prefix, *args])}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def _assert_installed_outside_source_tree() -> None:
    import cupel

    pkg_path = Path(cupel.__file__).resolve()
    repo_src = (Path(__file__).resolve().parent.parent / "src").resolve()
    if repo_src in pkg_path.parents:
        raise RuntimeError(f"Expected installed wheel, but cupel was imported from source tree: {pkg_path}")
    if not (pkg_path.parent / "py.typed").is_file():
        raise RuntimeError(f"Installed wheel is missing py.typed marker next to {pkg_path}")


def _strict_finite_float(value: Any, *, field: str, label: str) -> float:
    if type(value) not in (int, float):
        raise AssertionError(f"{label}: {field} must be int/float (not bool/str), got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise AssertionError(f"{label}: {field} must be finite, got {value!r}")
    return out


def _assert_certified_eval(
    payload: dict[str, Any],
    *,
    label: str,
    expected_score: float | None = None,
    expected_exact: Fraction | None = None,
    exact_singleton: bool = False,
    expected_fitness: float,
) -> float:
    if not isinstance(payload, dict):
        raise AssertionError(f"{label}: payload must be a JSON object, got {type(payload).__name__}")
    if payload.get("ok") is not True:
        raise AssertionError(f"{label}: expected ok=True, got {payload!r}")
    if payload.get("certified_valid") is not True:
        raise AssertionError(f"{label}: expected certified_valid=True, got {payload!r}")
    if payload.get("repaired") is not False:
        raise AssertionError(f"{label}: expected repaired=False, got {payload!r}")
    if payload.get("rejection_reason") is not None:
        raise AssertionError(f"{label}: expected rejection_reason=None, got {payload!r}")
    if payload.get("violations") != []:
        raise AssertionError(f"{label}: expected empty violations, got {payload.get('violations')!r}")

    score = _strict_finite_float(payload.get("score"), field="score", label=label)
    lo = _strict_finite_float(payload.get("score_lower_bound"), field="score_lower_bound", label=label)
    hi = _strict_finite_float(payload.get("score_upper_bound"), field="score_upper_bound", label=label)
    if not (lo <= score <= hi):
        raise AssertionError(
            f"{label}: unordered or out-of-range bounds [{lo!r}, {hi!r}] for score {score!r}"
        )

    if exact_singleton:
        if expected_score is None:
            raise AssertionError(f"{label}: exact_singleton requires expected_score")
        if not (lo == score == hi == expected_score):
            raise AssertionError(
                f"{label}: expected exact singleton {expected_score!r}, got score={score!r}, bounds=[{lo!r}, {hi!r}]"
            )
    else:
        if expected_exact is None:
            raise AssertionError(f"{label}: non-singleton check requires expected_exact")
        req_lo = _fraction_to_float_lo(expected_exact)
        req_hi = _fraction_to_float_hi(expected_exact)
        if not (Fraction(lo) <= expected_exact <= Fraction(hi)):
            raise AssertionError(f"{label}: exact sum {float(expected_exact)!r} outside [{lo!r}, {hi!r}]")
        max_width = 4.0 * math.ulp(max(abs(req_hi), 1.0))
        if (hi - lo) > max_width:
            raise AssertionError(
                f"{label}: interval [{lo!r}, {hi!r}] wider than tight ULP bound ({max_width!r})"
            )
        if not (req_lo - max_width <= score <= req_hi + max_width):
            raise AssertionError(f"{label}: score {score!r} outside tight bracket [{req_lo!r}, {req_hi!r}]")

    metrics = payload.get("openevolve_metrics")
    if not isinstance(metrics, dict):
        raise AssertionError(f"{label}: openevolve_metrics must be a dict, got {metrics!r}")
    cert_metric = _strict_finite_float(
        metrics.get("certified"), field="openevolve_metrics.certified", label=label
    )
    if cert_metric != 1.0:
        raise AssertionError(f"{label}: expected openevolve_metrics.certified == 1.0, got {cert_metric!r}")
    fitness = _strict_finite_float(
        metrics.get("combined_score"), field="openevolve_metrics.combined_score", label=label
    )
    fit_tol = 4.0 * math.ulp(max(abs(expected_fitness), 1.0))
    if abs(fitness - expected_fitness) > fit_tol:
        raise AssertionError(f"{label}: expected combined_score {expected_fitness!r}, got {fitness!r}")
    return score


def _verify_template(
    cmd_prefix: list[str],
    *,
    tmp_root: Path,
    env: dict[str, str],
    dirname: str,
    template: str,
    init_extra: list[str],
    expected_score: float | None = None,
    expected_exact: Fraction | None = None,
    exact_singleton: bool = False,
    expected_fitness: float,
) -> float:
    target = tmp_root / dirname
    _run_cli(cmd_prefix, ["init", str(target), "--template", template, *init_extra], cwd=tmp_root, env=env)
    _run_cli(cmd_prefix, ["validate-spec", str(target / "problem.toml")], cwd=tmp_root, env=env)
    out = _run_cli(
        cmd_prefix,
        ["evaluate", str(target / "seed.py"), "--spec", str(target / "problem.toml"), "--format", "json"],
        cwd=tmp_root,
        env=env,
    )
    payload = json.loads(out)
    return _assert_certified_eval(
        payload,
        label=template,
        expected_score=expected_score,
        expected_exact=expected_exact,
        exact_singleton=exact_singleton,
        expected_fitness=expected_fitness,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test an installed cupel-guard release wheel.")
    parser.add_argument("--expected-version", required=True, help="Expected package version (e.g. 0.4.0)")
    parser.add_argument(
        "--use-python-module",
        action="store_true",
        help="Invoke `python -m cupel.cli` (for in-repo unit tests) instead of the installed console script.",
    )
    args = parser.parse_args(argv)

    if not args.use_python_module:
        _assert_installed_outside_source_tree()

    cmd_prefix = _resolve_cli_command(args.use_python_module)
    env = _clean_env(args.use_python_module)

    with tempfile.TemporaryDirectory(prefix="cupel_release_smoke_", ignore_cleanup_errors=True) as tmp:
        tmp_root = Path(tmp)
        version_out = _run_cli(cmd_prefix, ["--version"], cwd=tmp_root, env=env).strip()
        expected_line = f"cupel-guard {args.expected_version}"
        if version_out != expected_line:
            raise AssertionError(f"Expected --version output {expected_line!r}, got {version_out!r}")

        cp_score = _verify_template(
            cmd_prefix,
            tmp_root=tmp_root,
            env=env,
            dirname="packing",
            template="circle-packing",
            init_extra=["--items", "26"],
            expected_exact=_CIRCLE_PACKING_EXACT_SUM,
            exact_singleton=False,
            expected_fitness=float(_CIRCLE_PACKING_EXACT_SUM),
        )
        cs_score = _verify_template(
            cmd_prefix,
            tmp_root=tmp_root,
            env=env,
            dirname="capset",
            template="cap-set",
            init_extra=["--dimension", "8"],
            expected_score=_CAP_SET_EXPECTED_SCORE,
            exact_singleton=True,
            expected_fitness=_CAP_SET_EXPECTED_SCORE,
        )
        mm_score = _verify_template(
            cmd_prefix,
            tmp_root=tmp_root,
            env=env,
            dirname="matmul",
            template="matmul-tensor",
            init_extra=["--n", "2", "--m", "2", "--p", "2"],
            expected_score=_MATMUL_EXPECTED_SCORE,
            exact_singleton=True,
            expected_fitness=_MATMUL_EXPECTED_FITNESS,
        )

    print(
        f"SMOKE RELEASE PASS ({version_out}): "
        f"circle-packing={cp_score:.6f}, cap-set={cs_score:.0f}, matmul-tensor={mm_score:.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
