#!/bin/sh
# Run every arm of al4 for one seed: sh launch.sh <seed>
cd "$(dirname "$0")/../../code" || exit 1
mkdir -p ../work
export PPO_ENT=0.3
for arm in random gfn_lcb gfn_al gfn_rand ppo_al ppo_lcb; do
  ../../../.venv/bin/python -u al4.py "$1" "$arm" 4
done >> "../work/al4_s$1.log" 2>&1
