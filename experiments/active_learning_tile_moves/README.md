# Active learning on tile moves (`miller_ota_422`)

Starting from the OSIRIS baseline layout, a sampler proposes small modifications
(move a component by up to 3.4 µm in x and y, mirror it). A GP fitted on
simulated layouts gives the reward and picks which proposals to simulate.
Random search, GFlowNet and PPO, 100 simulated layouts per run, seeds 0-2.

The code is in `src/ams_gfn/active_learning/` and runs with
`scripts/run_active_learning.py`:

- `loop.py`: the active learning loop. It uses the project's GFlowNet
  (`src/ams_gfn/gflownet/baseline_moves.py`, `PlacementPolicy`, `gflownet` library)
  and PPO on the same environment.
- `simulator.py`, `spice.py`: move tiles, route, LVS, extract, simulate

This folder records the experiment:

- `results/al4/`: logs and metrics per method, seed and round (`res4_<method>_<seed>_r4.json`)
- `results/real_al4.jsonl`: the layouts simulated in this run
- `results/real.jsonl`: layouts simulated in earlier tests
- `inputs/`: OSIRIS template, baseline simulation, Docker and simulation files

Methods: `random`, or `gfn` / `ppo` followed by `_al` (most uncertain), `_lcb`
(lower confidence bound) or `_rand` (random pick). In the result files, the
method is the `arm` field.

Metrics: `best` and `mean_batch` are the mean log10 PEX over the 3 bands minus the
baseline's, so negative is better. They only count layouts that pass LVS.
`mae` and `rho` are the GP's error and rank correlation on 45 held-out layouts.

## Inputs

Everything in `inputs/` comes from one OSIRIS run on `miller_ota_422`, the
baseline. An OSIRIS run takes a circuit from its netlist to a simulated layout:

| Step | What happens | Output in `inputs/template/` |
|---|---|---|
| 1. Schematic | Read the netlist | `miller_ota_422.sp`, `1_topology/` |
| 2. Primitives | Draw each transistor and capacitor as a cell | `2_primitives/` |
| 3. Placement | Place the 11 cells | `3_pnr/__placer_dump__.json` |
| 4. Routing | Draw the wires between the cells | `3_pnr/`, `MILLER_OTA_422_0.gds` |
| 5. LVS | Check that the layout matches the netlist | |
| 6. PEX | Extract the wire parasitics and simulate | `../simout_post.out` |

`simout_pre.out` is the simulation without parasitics. Comparing it with
`simout_post.out` gives the baseline PEX.

The experiment changes only step 3. For each new layout, it copies `template/`,
moves or mirrors cells (their `oX, oY, sX, sY` in `__placer_dump__.json`), then
redoes steps 4 to 6 with `2_reroute_lvs.sh` and the scripts in `flow/` (copied
from OSIRIS's `2_flow/1_lvs`). The cells themselves (`*.gds.json`) are never
changed.

`mid.lib.spice` and the Dockerfiles are ours, to run LVS and the simulation in
Docker.

## Running it

You need:

- A container with the EDA tools for routing, LVS and simulation (magic,
  netgen, ngspice). We use Docker, with two images built from `inputs/`:
  `docker build -t osi-lvs -f Dockerfile.lvs .` then
  `docker build -t osi-sim -f Dockerfile.sim .`
  Another runtime (Podman, Apptainer on a cluster) works too, if you change the
  `docker run` calls in `inputs/2_reroute_lvs.sh`, `inputs/schematic2layout_small`
  and `src/ams_gfn/active_learning/simulator.py`. The
  container is only needed for layouts that are not already in
  `results/real*.jsonl`.
- OSIRIS, in `~/Downloads/osiris`, or set `OSIRIS_ROOT` (or `--osiris`)
- the Sky130 PDK, in `pdk/` (not in git), or set `PDK_ROOT` (or `--pdk`). Put
  `inputs/mid.lib.spice` in its `sky130A/libs.tech/ngspice/`.

Then run every method for one seed:

    sh experiments/active_learning_tile_moves/results/al4/launch.sh 0

or a single method, from the repository root:

    uv run python scripts/run_active_learning.py <seed> <method> --radius 4 --ppo-entropy 0.3

The results in `results/al4/` were run with `--ppo-entropy 0.3`.

Layouts in `results/real.jsonl` and `results/real_al4.jsonl` are not simulated
again. New results go to `work/` (not in git); each new layout takes about 6 MB there.
