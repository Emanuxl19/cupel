#!/usr/bin/env bash
# Holdout v3 authoring: one isolated Codex run per batch, memories off, user config ignored, read-only sandbox.
set -u
cd "$(dirname "$0")"
unset ORCA_AGENT_HOOK_PORT ORCA_AGENT_HOOK_TOKEN ORCA_PANE_KEY ORCA_AGENT_HOOK_ENDPOINT
run() {
  b=$1
  { echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; codex --version; } > "meta_$b.txt"
  codex exec --ignore-user-config --ephemeral -c features.memories=false \
    -m gpt-6.2-sol -c model_reasoning_effort=medium \
    --sandbox read-only --skip-git-repo-check -C "batch_$b" \
    -o "out_$b.json" - < "prompt_$b.md" > "log_$b.txt" 2>&1
  echo "exit=$? end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "meta_$b.txt"
}
run A & run B & run C &
wait
