"""Run Python only after the suite policy passes, so no test module is imported before it is checked.

Automation starts unittest only through this wrapper:

    python scripts/guarded_tests.py -- -m unittest discover -s tests -v
    python scripts/guarded_tests.py -- -m coverage run --branch --source=src/cupel -m unittest discover -s tests -v

It runs ``tests/suite_policy.py`` (which reads files as text and never imports a test module) in its own isolated
process (``-I``: neither ``tests/`` nor the environment can put modules in front of the ones it imports) and
requires both exit status 0 and its completion line. Only then does it run ``python <args after -->`` with the same
interpreter, in the checked checkout (working directory, and ``PYTHONPATH`` set to its ``src`` only: an inherited
search path could import test modules the policy never read), with the automation marker of ``cupel.metrics``
switched on, so the library refuses every confirmation of a blind measurement before any prompt; it returns that
exit status. The child's standard input is ``DEVNULL``, so no test and no process it starts can reach a person's
terminal through it. A failing policy's exit status is returned as is (1 when it exited 0 without completing).
Arguments that name a path the policy does not read are refused with exit 2 before anything runs, so one checkout
cannot be checked while other tests are discovered: every value is resolved against the checkout as the child would
resolve it (absolute, ``..`` climbs, Windows rooted ``\\x`` and drive-relative ``D:x``) and must stay inside it,
outside its top-level hidden directories and outside ``src/`` (except in a coverage ``--source=``, ``--include=`` or
``--omit=``), as an argument, as ``--opt=value`` and as a value attached to a short option (``-s../b``, ``-vs\\b``;
any tail of a short-option argument is read as a path, a stated over-block).
``--repo-root DIR`` checks and runs in another checkout (the wrapper's own tests use synthetic checkouts).

The wrapper itself is started by an ordinary interpreter: a ``PYTHONPATH`` pointing at ``tests/`` could shadow the
few standard modules it imports before the isolated policy runs. CI and the quality gate set ``PYTHONPATH`` to
``src`` only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_POLICY = _ROOT / "tests" / "suite_policy.py"
_COMPLETED = "suite policy: OK"


def _run_policy(root: Path) -> int:
    proc = subprocess.run(
        [sys.executable, "-I", str(_POLICY), "--repo-root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode == 0 and proc.stdout.splitlines()[-1:] != [_COMPLETED]:
        return 1
    return proc.returncode


def _path_values(arg: str) -> list[str]:
    """The values in ``arg`` that may be paths: the argument, a ``--opt=value``, or any tail of a short option."""
    if arg.startswith("--"):
        return [arg.split("=", 1)[1]] if "=" in arg else []
    if arg.startswith("-"):
        return [arg[i:] for i in range(2, len(arg))]
    return [arg]


# Coverage options that name library code to measure, not tests to import.
_SOURCE_OPTIONS = ("--source=", "--include=", "--omit=")


def _refused_path(root: Path, value: str, *, source: bool = False) -> str | None:
    """Why ``value`` may not be a path for the child, or None: it is resolved against the checkout (so rooted Windows
    paths such as ``\\Users\\b`` and drive-relative ones are read as the child would read them) and must stay in it,
    outside the top-level directories the policy does not read as tests: hidden ones (``.venv``, ``.cupel_cache``,
    ``.agents``) and ``src/`` (allowed only in a ``source`` value, a coverage ``--source=``/``--include=``/``--omit=``).
    """
    if not value:
        return None
    try:
        resolved = (root / value).resolve()
    except (OSError, ValueError):
        return "cannot be resolved"
    if resolved == root:
        return None
    if root not in resolved.parents:
        return "lies outside the checked checkout"
    parts = resolved.relative_to(root).parts
    top = parts[0] if resolved.is_dir() or len(parts) > 1 else ""
    if top.startswith("."):
        return "lies in a hidden directory the suite policy does not read"
    if top == "src" and not source:
        return "lies in src/, which the suite policy does not read as tests"
    return None


def _refused_paths(root: Path, args: list[str]) -> list[str]:
    """Arguments naming a refused path in any form ``_path_values`` reads, with the reason."""
    refused = []
    for arg in args:
        source = arg.startswith(_SOURCE_OPTIONS)
        reasons = [r for value in _path_values(arg) if (r := _refused_path(root, value, source=source))]
        if reasons:
            refused.append(f"{arg!r} {reasons[0]}")
    return refused


def _child_env(root: Path) -> dict[str, str]:
    return dict(os.environ, PYTHONPATH=str(root / "src"), CUPEL_AUTOMATION="1")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args or args.index("--") == len(args) - 1:
        print("usage: guarded_tests.py [--repo-root DIR] -- PYTHON_ARGS...", file=sys.stderr)
        return 2
    split = args.index("--")
    parser = argparse.ArgumentParser(prog="guarded_tests.py")
    parser.add_argument("--repo-root", default=None)
    opts = parser.parse_args(args[:split])
    root = Path(opts.repo_root).resolve() if opts.repo_root is not None else _ROOT
    child = args[split + 1 :]
    refused = _refused_paths(root, child)
    if refused:
        print(f"guarded_tests: in checkout {root}: {'; '.join(refused)}; nothing was run", file=sys.stderr)
        return 2
    status = _run_policy(root)
    if status != 0:
        print("guarded_tests: the suite policy failed, so no test module was imported", file=sys.stderr)
        return status
    # No standard input: the library then refuses to confirm a blind measurement in the child and every process it
    # starts (they inherit it), without a prompt, even when the wrapper is started from a person's terminal.
    return subprocess.run(
        [sys.executable, *child], cwd=root, env=_child_env(root), stdin=subprocess.DEVNULL, check=False
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
