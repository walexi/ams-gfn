# Active learning on tile moves with real simulation

## Objective

Starting from the OSIRIS baseline layout of `miller_ota_422`, find modified
layouts with a lower PEX score, simulating as few layouts as possible. A sampler
proposes modifications (move a component around its baseline position, or
mirror it). A GP fitted on the layouts simulated so far is the reward and picks
which proposals to simulate. Each picked layout is re-routed with OSIRIS,
checked with LVS, extracted and simulated.

Compared: random search, PPO and GFlowNet, with three rules to pick the layouts
to simulate among the proposals (most uncertain, lower confidence bound, random).
This is Section 4.2 and Table 2 of the report.

## Runs

From the repository root, for seeds 0, 1 and 2:

```bash
sh experiments/active_learning_tile_moves/results/al4/launch.sh <seed>
```

which runs each method in turn:

```bash
uv run python scripts/run_active_learning.py <seed> <method> --radius 4 --ppo-entropy 0.3
```

with `<method>` in `random`, `gfn_lcb`, `gfn_al`, `gfn_rand`, `ppo_al`, `ppo_lcb`.

- Date: 2026-12-11, on a laptop (Apple M3, macOS, CPU only, 2 PyTorch threads).
  Simulations ran in Docker (`osi-lvs`, `osi-sim`, and OSIRIS's
  `schematic2layout` in `ubuntu:22.04`).
- Code: the runs were made before the code was committed. That code was
  committed in `da32102` (PR #29), then moved from `experiments/` to
  `src/ams_gfn/active_learning/` in `c9e023a`. Rerunning `random`, `ppo_lcb` and
  `gfn_lcb` with seed 0 after the move gives the same records as before the
  move, for every round.
- Outputs: `experiments/active_learning_tile_moves/results/al4/`: one
  `res4_<method>_<seed>_r4.json` per run (one record per round; the method is the
  `arm` field) and one log per seed (`al4_s<seed>.log`).
- Simulated layouts: `results/real_al4.jsonl` (1574 layouts simulated in these
  runs) and `results/real.jsonl` (1786 from earlier tests). 3234 distinct layouts
  in total, so a rerun with the same seeds simulates nothing new.

## Shared configuration

- Circuit: `miller_ota_422`, 11 components (C0, R0, M0 to M6, M8, M10). Baseline:
  one OSIRIS run, committed in `experiments/active_learning_tile_moves/inputs/`.
  The OSIRIS checkout and PDK versions were not recorded.
- Baseline: log10 PEX per band (low / mid / high) = −2.713 / −2.058 / −0.657,
  mean −1.810. Area 36.12 × 50.82 µm = 1835.6 µm².
- Environment (`BaselineMovesEnv`): each step picks a component that has not
  moved yet, a cell of a 9 × 9 window around its baseline position (radius 4,
  steps of 860 × 840 nm, so up to 3.44 µm in x and 3.36 µm in y), and one of 4
  mirrorings; or stops. Components cannot overlap.
- Score of a layout: mean over the 3 bands of its log10 PEX minus the
  baseline's. Layouts that fail LVS get no score.
- GP: `GPSurrogate(n_targets=1)`, RBF kernel, BoTorch lengthscale prior. Inputs:
  displacement of each component's centre from the baseline (µm, 22 values) and
  its mirroring relative to the baseline (22 values). Refitted from scratch each
  round.
- Loop: 20 random layouts are simulated first (round 0, the same for every
  method with a given seed). Then 4 rounds: the sampler proposes 200 layouts and
  the 20 best by the selection rule that were never simulated are simulated.
  100 layouts per run.
- Selection rules: `_lcb` lowest mean − 1.0 × std; `_al` highest std; `_rand` in
  sampling order. `random` samples 200 random layouts per round.
- Random layouts: each component moves with probability 1/2, to a uniformly
  chosen free cell and mirroring.
- GFlowNet: trajectory balance, `PlacementPolicy` (64 hidden units, 16
  convolution channels, 2 graph layers), Adam lr 1e-3 (log Z lr × 50), batch 32,
  10% random actions, 1500 training steps in the first round then 800 per round.
  Reward exp(−8 × normalised GP mean), plus a prior so that each component moves
  with probability 1/2 (otherwise layouts with many moved components win by
  their number).
- PPO: same environment and policy network plus a value head, rewarded by the
  normalised GP mean only; clip 0.2, γ = 0.99, entropy weight 0.3, 3 epochs per
  batch of 32, same numbers of steps as the GFlowNet.
- GP evaluation: 60 random layouts (seed 777, the same for every run), of which
  45 pass LVS. `mae` and `rho` are the GP's error and Spearman correlation on
  these 45.
- Seeds: `torch.manual_seed(seed)`, `np.random.seed(seed)` and a NumPy generator
  seeded `1000 + seed`.
- Software: Python 3.13.1, PyTorch 2.15.0, BoTorch 0.18.1, GPyTorch 1.15.2,
  `gflownet` library at rev `621617801e63c5c24aba63baa82987133cbe0239`.

## Status and results

All 18 runs (6 methods × 3 seeds) completed. Values are recomputed from the
files in `results/al4/` (mean ± standard deviation over the 3 seeds).

| Sampler | Selection | Best PEX change (%) | Last round (%) | Pass LVS / 100 | Distinct / 200 |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | – | −0.01 ± 0.26 | +2.38 | 72 | – |
| PPO | Most uncertain | −0.26 ± 0.28 | +0.38 | 76 | 1 / 189 / 2 |
| PPO | LCB | −0.15 ± 0.11 | +0.26 | 69 | 15 / 184 / 11 |
| GFlowNet | Random | −0.31 ± 0.15 | +0.44 | 72 | 200 |
| GFlowNet | Most uncertain | −0.37 ± 0.15 | +0.89 | 78 | 200 |
| GFlowNet | LCB | **−0.63 ± 0.13** | **+0.13** | **81** | 200 |

- Best PEX change: PEX of the best layout found, relative to the baseline, as
  the geometric mean over the 3 bands: `(10 ** best − 1) × 100`.
- Last round: same, for the mean over the layouts of round 4 that pass LVS.
- Pass LVS: over the 100 simulated layouts, including the 20 of round 0.
- Distinct: distinct layouts among the 200 proposals of round 4, per seed.

GFlowNet + LCB finds the best layouts on average (−0.73, −0.67 and −0.49 % for
seeds 0, 1, 2), and the best of all methods in seeds 0 and 1; in seed 2, GFlowNet
+ most uncertain does better (−0.54 %). It also has the best last round and the
most layouts passing LVS. All GFlowNet runs keep 200
distinct proposals, while PPO collapses to a few layouts in 2 of 3 seeds. The
improvements are small: the best layouts are within 1 % of the baseline's PEX.

The GP's rank correlation on the held-out layouts at the end is about 0.78 when
trained on random or GFlowNet layouts, and about 0.66 on PPO's, probably
because PPO's layouts are less varied.

## notes

- PPO collapse: when fewer than 20 of the proposals are new, the run samples
  again with 20% random actions until it has 20 new layouts. This happened in
  every PPO run: 60, 14 and 19 of the 80 layouts of rounds 1 to 4 for `ppo_al`
  (seeds 0, 1, 2), 33, 14 and 38 for `ppo_lcb`. PPO's results therefore partly
  come from these random actions.
- Area is not part of the score. The best layouts are larger than the baseline:
  for GFlowNet + LCB, 2389, 2110 and 2044 µm² against 1835.6 µm².
- 3 seeds only, and one circuit. LCB's lead over the other GFlowNet selection
  rules (0.26 and 0.32 points) is about 2 standard deviations.
- Time per run, without simulation: about 25 minutes for GFlowNet, 7 for PPO,
  seconds for random. Simulating a new layout took a median of 8 s.
