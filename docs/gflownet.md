# GFlowNet placement

The GFlowNet learns to **place the devices of a circuit on a grid** so that the
final layout is good. It is built on the
[`gflownet`](https://github.com/alexhernandezgarcia/gflownet) library:

- **The library** provides the generic parts: sampling, the losses (trajectory
  balance, etc.), the replay buffer and the training loop.
- **This repo** provides the placement-specific parts: the environment, the
  policy model and the reward (proxy).

| Module | Library base class | What it does |
|---|---|---|
| `ams_gfn.gflownet.env.PlacementEnv` | `GFlowNetEnv` | The rules: states, actions, what is allowed, parents |
| `ams_gfn.gflownet.policy.PlacementPolicy` | `Policy` | The model that decides each action (`type: placement`) |
| `ams_gfn.gflownet.proxy.HPWLProxy` | `Proxy` | Temporary reward: short wires = good |
| `ams_gfn.gflownet.proxy.OsirisSurrogateProxy` | `Proxy` | Real reward: route, then predict PEX (router not built yet) |

## The big picture

```
GFlowNet places all devices                  (env + policy)
        ↓
1. export the placement as JSON              (env.to_placement_dict / to_circuit_graph)
        ↓
2. router draws the wires                    ← OsirisRouter (not built yet)
        ↓
3. surrogate predicts the PEX score          ← surrogate GNN (issues #1, #2)
        ↓
4. turn it into an energy, then a reward     (OsirisSurrogateProxy)
```

Until steps 2 and 3 exist, training uses `HPWLProxy`, which skips them and
scores the placement by wirelength directly.

## How one device is placed

Each device is placed in **three small steps** (the TSDD's factorised policy):

```
1. choose a device        (0, d, 0)    e.g. "M3"
        ↓
2. choose a grid cell     (1, x, y)    its top-left corner, e.g. (4, 7)
        ↓
3. choose an orientation  (2, d, o)    N, FN, FS or S, then the device is placed
```

This repeats until every device is placed. Then the **EOS** action
`(-1, -1, -1)` ends the trajectory.

Only valid actions are allowed (the env "masks" the others): a device can never
overlap another one or stick out of the grid. If at some point no remaining
device fits anywhere (a **dead end**), EOS is allowed early, and the reward
punishes it (`HPWLProxy` adds a penalty per unplaced device,
`OsirisSurrogateProxy` gives `unroutable_energy`).

### What the state looks like

The state is one list of numbers:

```
[stage, device, x, y,   x_0, y_0, o_0,   x_1, y_1, o_1,   ...]
 └── current step ──┘   └ device 0 ┘     └ device 1 ┘
```

- `stage`: which of the 3 steps comes next.
- `device, x, y`: what has been chosen so far for the device being placed.
- Then `x, y, orientation` for every device; `-1` means not placed yet.

## What the policy sees

At each step the policy gets:

- **The occupancy grid:** which cells are already taken.
- **The partner map:** where the already-placed devices that share a wire (net)
  with the current device are. Stronger connections are brighter. This is what
  lets the policy put connected devices close together.
- **Per-device features:** size, placed or not, position, orientation, and
  which device is being placed. A small graph network combines them using the
  circuit's connections.
- **Which step** we are at, and the chosen cell.

The policy has the three models of issue #5, plus a score for EOS:

- `DeviceModel`: which device next (or `device_model: uniform` to pick at random)
- `SpatialModel`: one score per grid cell (where to put it)
- `OrientationModel`: which orientation

## Placement order

**How connected are two devices?** Every net (wire) of k devices adds 1/(k−1)
to each pair it connects. So a 2-device net counts fully, and a big net
(like a bias line to many devices) counts less per pair.

**Which device goes first?** With `fixed_order: true`, the order is fixed in
advance:

- `order: connectivity` (default): start with the most-connected device, then
  always take the unplaced device most connected to the ones already placed.
- `order: given`: just use the device list order.

**Why connectivity order?** Good layouts keep connected devices close (shorter
wires, fewer parasitics). If a device comes after its partners, the policy can
see them on the partner map and place it next to them. With a random order, a
device might come before all its partners, so there is nothing to place it
near. Starting with the most-connected device also puts the "hub" of the
circuit down while the grid is still empty.

**Backward policy:** with a fixed order, each state has exactly one previous
state, so `P_B = 1`. With `fixed_order: false` the policy also learns the
order; a state with `t` placed devices then has `t` possible previous states,
and the uniform backward policy (`policy.backward: null`) gives `P_B = 1/t`.

## The reward

### Exporting a finished placement

- `env.placement_by_device(state)`: a simple dict,
  e.g. `{"M1": (2, 3, 0), "M2": (7, 3, 1)}`. Handy for printing.
- `env.to_placement_dict(state)`: the same in µm, as JSON, for the router.
- `env.to_circuit_graph(state)`: the placement **plus the connections** (which
  nets join which devices), as JSON.

### `OsirisSurrogateProxy` (the real reward, later)

For each finished placement:

1. Send the JSON to the **router** (`router.route()`). If it can't be routed,
   the placement gets `unroutable_energy` (a bad score).
2. Send the routed layouts to the **surrogate** (`scorer.score()`). It predicts
   the PEX score for 3 frequency bands, as `log10` values, e.g. `[-3, -2, -1]`.
   This is the same format as the dataset target `y`.
3. **Energy** = the average of the 3 values (here `-2`). Lower is better; it is
   usually between -10 and 0.
4. The library turns the energy into a reward: `R = alpha * exp(beta * energy)`,
   with a negative `beta`.

**Pick `beta` around -1 to -5.** Training itself is safe (it uses
`log R = log(alpha) + beta * energy`), but the plain reward `exp(beta * energy)`
becomes infinite in float32 once `beta * energy` goes above ~88 (for example
`beta = -10` with an energy of `-10` gives `exp(100)`).

### What is still missing: the router

`routing.OsirisRouter` is only a placeholder for now. The OSIRIS router
(`schematic2layout`) does not take absolute positions: it takes **moves**
(`dx, dy` in nm) of each tile from the original OSIRIS layout. So our placement
has to be converted into moves from that baseline first. `schematic2layout` is
a Linux program: run it on the cluster

## Using a real circuit

`CircuitSpec.from_circuit(circuit, cell_um)` turns a parsed `ams_gfn.data`
`Circuit` into what the env needs:

- device sizes from `bw` / `bh` (µm, converted to grid cells with `cell_um`)
- nets from each component's `terminals` (supply nets like VDD/GND and nets
  with a single device are dropped)

A circuit parsed from SPICE only has no sizes: use one built with its GDSII
layout, or pass `default_size_um`. Then:

```python
spec = CircuitSpec.from_circuit(circuit, cell_um=1.0)
env = PlacementEnv(**spec.env_kwargs(), height=80, width=80)
```

## Running training

The library's `train.py` and its Hydra configs are not part of the installed
package, so run from a checkout of the library (at the commit pinned in
`pyproject.toml`), with this repo installed in the same environment, and tell
Hydra where our configs are:

```bash
git clone https://github.com/alexhernandezgarcia/gflownet.git
cd gflownet
git checkout 621617801e63c5c24aba63baa82987133cbe0239
uv run --project /path/to/ams-gfn python train.py \
  "hydra.searchpath=[file:///path/to/ams-gfn/configs/gflownet]" \
  +experiments=ams/miller_ota
```

Our configs in `configs/gflownet/`:

| File | What it sets |
|---|---|
| `env/ams_placement.yaml` | the env: circuit, grid size, spacing, order |
| `policy/ams_placement.yaml` | the policy model size |
| `proxy/ams_hpwl.yaml` | the reward (wirelength for now), `alpha`, `beta` |
| `experiments/ams/miller_ota.yaml` | picks the three above + training settings |

## Dependencies

The library pins `torch==2.5.1` and `numpy<2`, which have no Python 3.13 wheels
on macOS, so `pyproject.toml` overrides both (`[tool.uv] override-dependencies`).
The library's own Tetris tests pass with torch 2.9 and numpy 2, and this repo's
tests pass with the versions now locked (torch 2.15, numpy 2.5).
