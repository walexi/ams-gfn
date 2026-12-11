# Architecture

The project separates experiment orchestration from reusable package code:

- `scripts/train_model.py`: Hydra application entry point;
- `src/ams_gfn/training/`: pipeline factory and Lightning Fabric trainer;
- `src/ams_gfn/utils/`: project logging and W&B logger helpers;
- `src/ams_gfn/data/`: source-data parsing, typed circuit representations,
  circuit construction, PyG conversion, dataset processing, and dataloaders;
- `src/ams_gfn/gflownet/`: environments, transitions, policies, and sampling;
- `src/ams_gfn/active_learning/`: acquisition functions and query loops;
- `src/ams_gfn/models/`: reusable model definitions, including the surrogate;
- `scripts/train_model.py`: Hydra application entry point;
- `src/ams_gfn/training/`: pipeline factory and Lightning Fabric trainer;
- `src/ams_gfn/utils/`: project logging and W&B logger helpers;
- `src/ams_gfn/objectives/`: rewards and constraints;
- `configs/`: Hydra configuration groups;
- `tests/`: unit and integration tests.

Keep experiment entry points focused on lifecycle and configuration selection;
place reusable training, data processing, and experiment logic in the package.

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
RMSE in volts for the low, mid, and high frequency bands. The dataset applies
`log1p` to these values. By default, `OsirisCircuitDataset` fits a shared
per-band `TargetScaler` on training targets only and standardizes the targets
returned by all three splits. Set `data.scale_target: false` to disable this
standardization while retaining the `log1p` transform.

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

## Training flow

```text
Hydra config ──> scripts/train_model.py ──> TrainingFactory
                                               │
                          dataset ──> dataloaders ──> model
                                               │
                                  Trainer + selected logger
                                               │
                            train / validate / checkpoint / test
```

`TrainingFactory` uses Hydra to instantiate the configured dataset, model, and
trainer. It creates named dataloaders from the dataset using the configured
batch size and worker count, then supplies the selected experiment logger to
the trainer.

`Trainer` uses Lightning Fabric for distributed/device setup, builds metrics,
optimizers, and schedulers from Hydra configurations, records hyperparameters
with the selected logger, and emits batch and epoch metrics. The entry point
finalizes the logger after training. Epoch checkpoints include model, optimizer,
scheduler, scaler, epoch, and global-step state; `best_model.ckpt` contains the
restored best model weights and scaler state.

The logger choice is composed from `configs/logger/`: `debug` writes locally
with `CSVLogger`, while `online` uses Hydra to instantiate the configured
Weights & Biases Fabric logger. Training and validation can log per-batch loss
and epoch-aggregated combined loss. Losses use standardized `log1p` targets.
Training and validation MAE/RMSE are reported after undoing standardization,
still in `log1p` space. Test MAE/RMSE and the W&B `test/predictions` table use
original PEX units after applying `expm1`. The `data` and `model` configuration
groups must provide valid targets and settings for a runnable experiment.
