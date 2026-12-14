"""Run one method of the active learning experiment from the baseline layout.

    python scripts/run_active_learning.py <seed> <method> [--radius 4]

Methods: ``random``, or ``gfn`` / ``ppo`` followed by ``_al``, ``_lcb`` or ``_rand``.
See ``experiments/active_learning_tile_moves/README.md``.
"""

import argparse
import json
import os
import warnings
from pathlib import Path

EXP = Path(__file__).resolve().parents[1] / "experiments/active_learning_tile_moves"


def main() -> None:
    """Parse the arguments, run the method and save its records."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("method")
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--ppo-entropy", type=float, default=0.01)
    p.add_argument("--inputs", type=Path, default=EXP / "inputs")
    p.add_argument("--results", type=Path, default=EXP / "results")
    p.add_argument("--work", type=Path, default=EXP / "work")
    p.add_argument(
        "--osiris",
        type=Path,
        default=Path(os.environ.get("OSIRIS_ROOT", "~/Downloads/osiris")),
    )
    p.add_argument(
        "--pdk", type=Path, default=Path(os.environ.get("PDK_ROOT", EXP / "pdk"))
    )
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    import torch

    from ams_gfn.active_learning.loop import run
    from ams_gfn.active_learning.simulator import OsirisSimulator

    torch.set_num_threads(2)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    sim = OsirisSimulator(
        inputs_dir=args.inputs.resolve(),
        osiris_root=args.osiris.expanduser().resolve(),
        pdk_root=args.pdk.expanduser().resolve(),
        cache_path=work / "real.jsonl",
        runs_dir=Path(os.environ.get("AL_RUNS", work / "runs")).resolve(),
        saved=[args.results / "real.jsonl", args.results / "real_al4.jsonl"],
    )
    recs = run(sim, args.method, args.seed, args.radius, args.ppo_entropy, work)
    out = work / f"res4_{args.method}_{args.seed}_r{args.radius}.json"
    out.write_text(json.dumps(recs))


if __name__ == "__main__":
    main()
