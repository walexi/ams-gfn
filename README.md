# AMS-GFN

[![CI](https://github.com/walexi/ams-gfn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/walexi/ams-gfn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/github/license/walexi/ams-gfn)](LICENSE)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](.pre-commit-config.yaml)

AMS-GFN is a Python project for exploring GFlowNet-based active learning for AMS
layout design. The project uses [uv](https://docs.astral.sh/uv/) for dependency
and environment management, Hydra for configuration, Ruff for code quality, and
pytest for testing.

## Requirements

- Python 3.13 or newer
- uv
- Git

## Setup

Clone the repository and enter the project directory:

```bash
git clone git@github.com:walexi/ams-gfn.git
cd ams-gfn
```

Create the virtual environment and install the locked dependencies:

```bash
uv sync --dev
```

Run commands through uv so they use the project environment:

```bash
uv run python --version
```

## Running a training job

The Hydra training entry point is `scripts/train_model.py`. It composes data,
model, training, and logger configurations, then builds the training pipeline
and calls the configured trainer.

Select local CSV logging for a debug run:

```bash
uv run python scripts/train_model.py logger=debug
```

For an online Weights & Biases run, select `logger=online` and configure the
project and entity in `configs/logger/online.yaml`:

```bash
uv run python scripts/train_model.py logger=online
```

The trainer records its hyperparameters and metrics through the selected
logger, which is finalized when the run completes. The online logger requires
valid W&B credentials in the environment.
The data and model groups selected by `configs/config.yaml` must also contain
valid Hydra targets and dataset paths before starting a run.

Hydra configuration files are stored in `configs/`; pass additional overrides
using the standard `key=value` syntax, for example:

```bash
uv run python scripts/train_model.py logger=debug training.max_steps=20
```

The training factory instantiates the configured dataset and model, builds
train/validation/test dataloaders, and creates the trainer. The trainer uses
Lightning Fabric, Hydra-instantiated metrics/optimizer/scheduler configurations,
and saves checkpoints to the configured `training.checkpoint_dir`.

## Testing

Run the test suite with:

```bash
uv run pytest
```

The tests are located in `tests/` and are configured through `pyproject.toml`.

## Formatting and linting

Check formatting and linting manually:

```bash
uv run ruff format --check .
uv run ruff check .
```

Apply formatting and automatically fix supported lint issues:

```bash
uv run ruff format .
uv run ruff check --fix .
```

## Pre-commit hooks

Install the Git hook once per local clone:

```bash
uv run pre-commit install
```

The hook checks staged Python files before each commit. Run it manually across
the whole repository with:

```bash
uv run pre-commit run --all-files
```

## Continuous integration

GitHub Actions runs on every push to every branch and on pull requests. It
installs dependencies with uv, runs the pre-commit checks, executes pytest with
coverage, and runs mypy type checks.
The workflow is defined in `.github/workflows/ci.yml`.

## Project layout

```text
ams-gfn/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   ├── experiment_report.md
│   │   └── feature_request.md
│   ├── CODEOWNERS
│   ├── dependabot.yml
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml
├── configs/
│   ├── config.yaml                 # Hydra defaults and run directory
│   ├── logger/                     # Local CSV and online W&B logger choices
│   └── training/                   # Trainer, metric, optimizer, scheduler settings
├── docs/                           # Development and publication documentation
│   ├── architecture.md
│   ├── configuration.md
│   ├── experiments.md
│   ├── getting-started.md
│   └── publication-checklist.md
├── experiments/
│   └── README.md                   # Experiment and reproducibility guidance
├── src/ams_gfn/                    # Reusable project package
│   ├── active_learning/
│   ├── data/
│   ├── gflownet/
│   ├── models/
│   ├── objectives/
│   ├── training/                   # Training factory and Lightning Fabric trainer
│   └── utils/
│       ├── logging.py              # Centralized project logging configuration
│       └── wandb.py                # Experiment logger creation and metric forwarding
├── scripts/
│   └── train_model.py              # Hydra training entry point
├── tests/
│   ├── training/                   # Training factory and trainer tests
│   ├── utils/
│   │   ├── test_logging.py         # Logging configuration tests
│   │   └── test_wandb.py           # Experiment logger tests
│   └── test_smoke.py
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── AUTHORS.md
├── CITATION.cff                   # Software citation metadata
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml                  # Project and tool configuration
├── README.md
├── SECURITY.md
└── uv.lock                         # Locked dependency versions
```

Generated files such as `.venv/`, `__pycache__/`, `.pytest_cache/`, and Ruff
caches should remain untracked.

## Research and public-release practices

This project is being developed as research software and may support a future
publication. Reproducibility requirements and experiment guidance are in
[`docs/experiments.md`](docs/experiments.md). Before a public release, use the
[`docs/publication-checklist.md`](docs/publication-checklist.md) and update
[`CITATION.cff`](CITATION.cff) with the final authors, repository URL, release
version, and DOI if available.

Please review the MIT license in [`LICENSE`](LICENSE) with your supervisor or
institution before publishing the repository. Confirm that all code, data,
dependencies, and generated artifacts have compatible redistribution rights.

Additional project policies are documented in:

- [`CONTRIBUTING.md`](CONTRIBUTING.md)
- [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- [`SECURITY.md`](SECURITY.md)
- [`AUTHORS.md`](AUTHORS.md)

---
