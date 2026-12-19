<#
.SYNOPSIS
    CUPEL Deterministic Quality Gate (G1-G4).
.DESCRIPTION
    Executes lint, formatting, static type-checking, unit + architecture tests
    with line/branch coverage ratchet, and formal regression benchmark.
    Returns non-zero on any failure. Runs locally at zero cost via uv.
#>
[CmdletBinding()]
param(
    [double]$MinLineCoverage = 90.0,
    [double]$MinBranchCoverage = 81.0,
    [switch]$SkipFormatCheck
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:PYTHONPATH = "src"
# Automation marker: the library refuses to confirm a blind measurement here and in children. Restored in finally.
$PreviousAutomation = $env:CUPEL_AUTOMATION
$env:CUPEL_AUTOMATION = "1"
try {

function Invoke-Gate {
    param(
        [string]$Title,
        [scriptblock]$Action
    )
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " GATE: $Title" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Title (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[PASS] $Title" -ForegroundColor Green
}

# G1a: Ruff lint
Invoke-Gate "G1a - Ruff Lint (src, tests)" {
    uvx --quiet ruff check src tests scripts
}

# G1b: Ruff format check
if (-not $SkipFormatCheck) {
    Invoke-Gate "G1b - Ruff Format Check" {
        uvx --quiet ruff format --check src tests scripts
    }
}

# G1c: Mypy type check
Invoke-Gate "G1c - Mypy Static Type Check (src/cupel)" {
    uv run --no-project --python 3.13 --with mypy mypy --ignore-missing-imports --check-untyped-defs --warn-unused-ignores src/cupel
}

# G2 + G3: Unit tests + Architecture tests + Line & Branch Coverage Ratchet
Invoke-Gate "G2/G3 - Unit Tests + Architecture Fitness + Coverage Ratchet (Lines >= $MinLineCoverage%, Branches >= $MinBranchCoverage%)" {
    uv run --no-project --python 3.13 --with coverage python -m coverage erase
    uv run --no-project --python 3.13 --with coverage python scripts/guarded_tests.py -- -m coverage run --branch --source=src/cupel -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run --no-project --python 3.13 --with coverage python -m coverage report -m
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    New-Item -ItemType Directory -Force -Path ".cupel_cache" | Out-Null
    uv run --no-project --python 3.13 --with coverage python -m coverage json -o .cupel_cache/coverage.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $covCheck = @"
import json, sys
data = json.load(open('.cupel_cache/coverage.json', encoding='utf-8'))
t = data['totals']
stmts = t['num_statements']
covered_lines = t['covered_lines']
branches = t['num_branches']
covered_branches = t['covered_branches']
line_pct = (covered_lines / stmts * 100.0) if stmts else 100.0
branch_pct = (covered_branches / branches * 100.0) if branches else 100.0
min_line = float(sys.argv[1])
min_branch = float(sys.argv[2])
print(f'RATCHET CHECK -> Lines: {line_pct:.2f}% (min {min_line:.2f}%) | Branches: {branch_pct:.2f}% (min {min_branch:.2f}%)')
if line_pct < min_line or branch_pct < min_branch:
    sys.exit(1)
"@
    $covCheck | uv run --no-project --python 3.13 python - $MinLineCoverage $MinBranchCoverage
}

# G4: Formal regression + synthetic holdout benchmarks + reference problem.toml validation
Invoke-Gate "G4 - CUPEL Formal Benchmarks & Spec Validation" {
    uv run --no-project --python 3.13 python -m cupel.cli benchmark corpus/regression-v0.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-project --python 3.13 python -m cupel.cli benchmark corpus/holdout-v0.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-project --python 3.13 python -m cupel.cli benchmark corpus/exploit-corpus-v1.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-project --python 3.13 python -m cupel.cli benchmark corpus/blind-holdout-v2.json
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-project --python 3.13 python scripts/check_preregistration.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-project --python 3.13 python -m cupel.cli validate-spec docs/problem-spec-v0.toml
}

Write-Host ""
Write-Host "ALL QUALITY GATES PASSED (G1-G4)" -ForegroundColor Green
exit 0
} finally {
    $env:CUPEL_AUTOMATION = $PreviousAutomation
}
