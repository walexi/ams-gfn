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
uv run python scripts/train_model.py logger=debug training.max_steps=20
```

The configured data and model groups must define valid Hydra targets and paths
for the selected dataset and model. The default configuration names
`data=osiris_dataset`, `model=proxy_gnn`, and `training=proxy_config`.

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

Record command-line overrides with experiment artifacts. At minimum, preserve
the selected configuration, random seed, Git commit, Python version, data
version, and checkpoint location for every reported result.
