#!/bin/sh
# Run every method for one seed: sh launch.sh <seed>
cd "$(dirname "$0")/../../../.." || exit 1
mkdir -p experiments/active_learning_tile_moves/work
for method in random gfn_lcb gfn_al gfn_rand ppo_al ppo_lcb; do
  uv run python -u scripts/run_active_learning.py "$1" "$method" --radius 4 --ppo-entropy 0.3
done >> "experiments/active_learning_tile_moves/work/al4_s$1.log" 2>&1
