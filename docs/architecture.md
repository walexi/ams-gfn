# Architecture

The intended package boundaries are:

- `src/ams_gfn/data/`: source-data parsing, typed circuit representations,
  circuit construction, PyG conversion, dataset processing, and dataloaders;
- `src/ams_gfn/gflownet/`: environments, transitions, policies, and sampling;
- `src/ams_gfn/active_learning/`: acquisition functions and query loops;
- `src/ams_gfn/models/`: reusable model definitions, including the surrogate;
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
The summary uses `circuit_family` for stratified splitting and includes
`netlist_member`, `layout_member`, and `pex_score` for graph processing.
`CircuitGraphDataset` validates that the latter three columns exist. It takes
column index 2 from each `pex_score` matrix as the graph-level `y` target:
RMSE in volts for the low, mid, and high frequency bands.

### PyG feature contract

`CircuitHeteroDataConverter` uses a stable feature order for downstream model
compatibility:

- Component nodes: `width`, `length`, `nf`, `m`, `log1p(value)`, `x`, `y`,
  `x_reflection`, `bw`, `bh`, `split_count`, `sin(angle)`, and `cos(angle)`.
  The component store also contains `model` and `device_type` categorical
  tensors. `model` uses the configured vocabulary and `device_type` uses
  `DeviceType` enum values; both are `torch.long`.
- Net nodes: `li1`, `met1`, `met2`, `met3`, `met4`, `met5`, `via_count`,
  `span_x`, `span_y`, `log1p(r)`, and `log1p(c)`.
- Component-to-net edges: pin `x` and `y` offsets, plus a categorical
  `terminal_id`. The reverse `connected_by` relation mirrors these values.
- Component proximity edges: `log1p` Euclidean distance between component
  centres.

Missing values are handled by the configured `MissingValuePolicy`. When masks
are enabled, each mask follows the same feature or edge-attribute order as its
corresponding tensor.
