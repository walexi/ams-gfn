# Configuration

Hydra configuration files live under `configs/`. The defaults in
[`configs/config.yaml`](../configs/config.yaml) compose data, logger, training,
and model groups. Keep reusable values in these groups and use command-line
overrides for experiment-specific settings.

## Training entry point

Run the training script with the desired logger choice:

```bash
uv run python scripts/train_model.py logger=debug
uv run python scripts/train_model.py logger=online
```

Additional settings can be overridden with Hydra's `key=value` syntax:

```bash
uv run python scripts/train_model.py logger=debug training.max_epochs=20
```

The configured data and model groups must define valid Hydra targets and paths
for the selected dataset and model. The default configuration names
`data=osiris_dataset`, `model=pex_gnn`, and `training=proxy_config`.

## Logger configuration

Logger choices are defined in `configs/logger/`.

- `debug` creates a local `CSVLogger` using `results` and optional `name`.
- `online` uses the `logger` target in its config to instantiate a
  Weights & Biases Fabric logger. Set its project, entity, group, output
  directory, and model-logging option in `configs/logger/online.yaml`.

For online runs, provide W&B credentials through the environment rather than
committing them to config files. The trainer records its hyperparameters and
metrics through the selected logger.

## Training configuration

[`configs/training/proxy_config.yaml`](../configs/training/proxy_config.yaml)
contains Lightning Fabric settings, metric definitions, optimizer and
scheduler Hydra targets, loop limits, checkpoint directory, and test options.
Metrics, optimizers, and schedulers are instantiated by `Trainer`; model and
dataset instances are constructed by `TrainingFactory`.

`training.scale_target` is interpolated from `data.scale_target`. When enabled,
the dataset applies `log1p` to PEX targets, fits the per-band mean and standard
deviation on the training split only, then applies that fitted scaler to train,
validation, and test targets. Losses are computed in standardized target space.
The scaler state is included in resumable and best-model checkpoints. Disable
standardization with `data.scale_target: false`; targets remain in `log1p` space.

Each invocation writes to a timestamped Hydra run directory. With
`training.resume_from_checkpoint: true`, the trainer searches
`training.resume_checkpoint_dir` for the newest `epoch-*.ckpt` from a previous
run. Set `training.ckpt_path` to an explicit checkpoint file or directory to
override automatic discovery. New epoch and best-model checkpoints are saved
under the current run's `checkpoint_dir`.

Record command-line overrides with experiment artifacts. At minimum, preserve
the selected configuration, random seed, Git commit, Python version, data
version, and checkpoint location for every reported result.

## OSIRIS data configuration

The OSIRIS dataset configuration is stored in
[`configs/data/osiris_dataset.yaml`](../configs/data/osiris_dataset.yaml):

```yaml
root: /network/projects/amsgfn
src: $root/osiris
summary_filename: osiris.parquet
components_model_vocab_filename: components_model_vocab.yaml
```

`summary_filename` identifies the parquet summary table. It must provide
`circuit_family` for stratified splitting and, for graph processing,
`netlist_member`, `layout_member`, and `pex_score`. The member columns locate
the SPICE and GDSII inputs. `pex_score` is a matrix whose third column
(index 2) provides the graph-level target: RMSE in volts for the low, mid, and
high frequency bands. `CircuitGraphDataset` raises `ValueError` if any of its
three graph-processing columns is absent.

`components_model_vocab_filename` is required and identifies a YAML mapping
from component model names to integer vocabulary indices. The file is resolved
relative to `src`. `missing_value_policy` accepts `mask`, `zero`, or `error`;
`include_masks` controls whether missing-value masks are stored in graphs.
`scale_target` controls target standardization and defaults to `true` in the
provided config. Training and validation metrics are reported in `log1p` space;
test metrics and the W&B prediction table are converted back to RMSE units.

The dataset API uses `test_fraction`, `validation_fraction`, `split_seed`, and
`validation_seed` to create reproducible splits. Variants sharing
`netlist_member` stay in the same partition. The optional `limit` and
`circuit_family` settings are useful for debugging or selecting a subset of
OSIRIS; keep the split seeds fixed when comparing runs.

Circuit graphs are stored under each split's `processed/` directory. Each graph
file is named from a hash of its table row ID, so an ID missing from disk triggers
processing for that row. Set `data.force_reload: true` to rebuild every split;
with it false, existing ID-keyed graph files can be reused. An ID does not encode
source-file or preprocessing changes, so use forced reload when those change.

Per-circuit parsing and conversion messages are logged at DEBUG. The training
script enables project DEBUG logging when `logger: debug` is selected. In other
logger modes, enable these messages with `hydra.verbose=ams_gfn.data`.

For four-GPU training, request enough Slurm CPUs for four training processes
and their data-loader workers; `training.num_workers` is **per GPU**, not per
job. Benchmark worker counts against the CPUs and storage available.

The data pipeline can be initialized directly from Python:

```python
from ams_gfn.data import OsirisCircuitDataset

datasets = OsirisCircuitDataset(
    root="/network/projects/amsgfn",
    src="$root/osiris",
    summary_filename="osiris.parquet",
    components_model_vocab_filename="components_model_vocab.yaml",
)
```

The vocabulary is used by
`CircuitHeteroDataConverter` to populate
`graph["component"].model`. The same component store contains
`graph["component"].device_type`, encoded with the stable `DeviceType` enum.

For application code that needs to read a YAML file directly, use
`ams_gfn.utils.yaml.load_yaml`. It uses `yaml.safe_load`, requires a mapping at
the document root, and raises clear errors for missing, malformed, or
non-mapping files:

```python
from ams_gfn.utils.yaml import load_yaml

config = load_yaml("configs/data/osiris_dataset.yaml")
```