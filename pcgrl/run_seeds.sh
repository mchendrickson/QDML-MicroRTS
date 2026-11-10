#!/usr/bin/env bash
# Train with seeds 0-9 one after another, logging to wandb. Run from the repository root:
#
#   pcgrl/run_seeds.sh
#   pcgrl/run_seeds.sh --representation utility   # extra flags are passed to every run
#
# Runs are sequential because each one already uses every CPU core for games. A failed seed doesn't stop the rest.
set -u
cd "$(dirname "$0")/.."

failed=()
for seed in $(seq 0 9); do
    echo "=== seed $seed ==="
    uv run python -m pcgrl.train --logger wandb --seed "$seed" "$@" || failed+=("$seed")
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed seeds: ${failed[*]}"
    exit 1
fi
echo "All seeds done"
