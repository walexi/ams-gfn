# Architecture

The intended package boundaries are:

- `src/ams_gfn/data/`: source-data parsing, typed circuit representations,
  circuit construction, PyG conversion, dataset processing, and dataloaders;
- `src/ams_gfn/gflownet/`: environments, transitions, policies, and sampling;
- `src/ams_gfn/active_learning/`: surrogate models, acquisition functions, and
  query loops;
- `src/ams_gfn/models/`: reusable model definitions;
- `src/ams_gfn/objectives/`: rewards and constraints;
- `configs/`: Hydra configuration;
- `tests/`: unit and integration tests.

Keep experiment entry points thin and place reusable behavior in the package.

## Implemented data pipeline

The current data path is:

```text
SPICE netlist ──┐
                ├──> Circuit builder ──> typed Circuit ──> PyG HeteroData
GDSII layout ───┘                                      │
                                                       └──> Dataset ──> DataLoaders
```

The SPICE and GDSII parsers produce the inputs used by
`data.builders.circuit.build_circuit`. The circuit builder combines topology,
device properties, placement, routing geometry, and proximity information.
`data.converters.pyg.CircuitHeteroDataConverter` represents components and nets
as node types and uses `connects_to`, `connected_by`, and `near` relationships.

`data.datasets.OsirisCircuitDataset` reads an OSIRIS parquet summary and creates
train, validation, and test `CircuitGraphDataset` instances. Splits use separate
random seeds and can be filtered by circuit family. The resulting datasets are
passed to `data.dataloaders.create_dataloaders`, which shuffles only the training
loader. Dataset initialization requires a component-model vocabulary YAML file;
its path is resolved relative to the configured OSIRIS source directory.
The summary includes `circuit_family` for stratification and
`netlist_member`, `layout_member`, and `pex_score` for graph processing.
`CircuitGraphDataset` checks that the latter three columns exist. It takes the
third column (index 2) of each `pex_score` matrix as the graph-level `y` target,
representing RMSE in volts for the low, mid, and high frequency bands.

The circuit builder resolves each component terminal against the full net
collection and creates one pin connection for each terminal whose net exists.
GDSII matching ranks eligible devices by terminal-net geometry overlap and how
well MOS cell style markers (`DCL` and `4T`) match the parsed component
topology. For OSIRIS MOS cells named with `_Xn_Ym_` dimensions, each subcell
contributes `2 * n * m` fingers. Subcell finger counts are accumulated until
the SPICE component's finger count is satisfied.

### PyG feature contract

`CircuitHeteroDataConverter` uses a stable feature order for downstream model
compatibility:

- Component nodes: `width`, `length`, `nf`, `m`, `log1p(value)`, `x`, `y`,
  `x_reflection`, `bw`, `bh`, `split_count`, `sin(angle)`, and `cos(angle)`.
  The component store also contains `model` and `device_type` categorical
  tensors. `model` uses the configured vocabulary and `device_type` uses
  `DeviceType` enum values; both are `torch.long`. At placement, the first
  seven features are not stage-masked; actually missing values still follow the
  missing-value policy. Later layout features are stage-masked. Orientation
  angles are degrees and are converted to radians before evaluating the sine
  and cosine features.
- Net nodes: `is_port`, `li1`, `met1`, `met2`, `met3`, `met4`, `met5`,
  `via_count`, `span_x`, `span_y`, `log1p(r)`, and `log1p(c)`. `is_port` is
  not stage-masked at placement; missing values still follow the
  missing-value policy. Routing features are masked at that stage.
- Component-to-net edges: pin `x` and `y` offsets, plus a categorical
  `terminal_id`. The reverse `connected_by` relation mirrors these values.
- Component proximity edges: `log1p` Euclidean distance between component
  centres.

Missing values are handled by the configured `MissingValuePolicy`. When masks
are enabled, each mask follows the same feature or edge-attribute order as its
corresponding tensor.
