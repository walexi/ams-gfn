# Getting started

See the root [README](../README.md) for installation and basic commands.

For development, install the locked environment and Git hooks:

```bash
uv sync --dev
uv run pre-commit install
```

Run the complete local validation suite with:

```bash
uv run pre-commit run --all-files
uv run pytest --cov=ams_gfn --cov-report=term-missing
uv run mypy src tests
```

## Run a training job

The Hydra entry point is [`scripts/train_model.py`](../scripts/train_model.py).
Before running it, make sure the selected data and model configuration groups
contain valid Hydra targets and paths.

Use local CSV output while developing:

```bash
uv run python scripts/train_model.py logger=debug
```

Select the online Weights & Biases logger for experiment tracking:

```bash
uv run python scripts/train_model.py logger=online
```

Configure logger settings in `configs/logger/`. Keep W&B credentials in
environment variables; configure the project, entity, group, and output
directory in `configs/logger/online.yaml`. Training and model settings can be
overridden with Hydra syntax, for example
`training.max_steps=20`; see [configuration.md](configuration.md).

The trainer logs its configured hyperparameters and training metrics, then the
entry point finalizes the selected logger. Checkpoints are written to the
configured training checkpoint directory.

## Running data-pipeline tests

The parser and circuit-builder tests use the sample files documented in
[`tests/data/README.md`](../tests/data/README.md). Ensure the SPICE and GDSII
samples are present before running the data tests:

```bash
uv run pytest tests/data tests/test_smoke.py
```

The OSIRIS dataset pipeline expects a parquet summary and referenced SPICE and
GDSII files. Configure their location with `root`, `src`, and
`summary_filename` as well as the required
`components_model_vocab_filename` as described in
[`configuration.md`](configuration.md).
## Run a training job

The Hydra entry point is [`scripts/train_model.py`](../scripts/train_model.py).
Before running it, make sure the selected data and model configuration groups
contain valid Hydra targets and paths.

Use local CSV output while developing:

```bash
uv run python scripts/train_model.py logger=debug
```

Select the online Weights & Biases logger for experiment tracking:

```bash
uv run python scripts/train_model.py logger=online
```

Configure logger settings in `configs/logger/`. Keep W&B credentials in
environment variables; configure the project, entity, group, and output
directory in `configs/logger/online.yaml`. Training and model settings can be
overridden with Hydra syntax, for example
`training.max_steps=20`; see [configuration.md](configuration.md).

The trainer logs its configured hyperparameters and training metrics, then the
entry point finalizes the selected logger. Checkpoints are written to the
configured training checkpoint directory.

## Running data-pipeline tests

The parser and circuit-builder tests use the sample files documented in
[`tests/data/README.md`](../tests/data/README.md). Ensure the SPICE and GDSII
samples are present before running the data tests:

```bash
uv run pytest tests/data tests/test_smoke.py
```

The OSIRIS dataset pipeline expects a parquet summary and referenced SPICE and
GDSII files. Configure their location with `root`, `src`, and
`summary_filename` as well as the required
`components_model_vocab_filename` as described in
[`configuration.md`](configuration.md).
