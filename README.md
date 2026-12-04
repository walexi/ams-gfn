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
valid W&B credentials in the environment. The data and model groups selected by
`configs/config.yaml` must also contain valid Hydra targets and dataset paths
before starting a run.

Hydra configuration files are stored in `configs/`; pass additional overrides
using the standard `key=value` syntax, for example:

```bash
uv run python scripts/train_model.py logger=debug training.max_steps=20
```

The training factory instantiates the configured dataset and model, builds
train/validation/test dataloaders, and creates the trainer. The trainer uses
Lightning Fabric, Hydra-instantiated metrics/optimizer/scheduler configurations,
and saves checkpoints to the configured `training.checkpoint_dir`.

### Data pipeline

The data pipeline can be used independently through its Python API. It reads an
OSIRIS parquet summary, creates deterministic train/validation/test splits,
builds circuits from SPICE and GDSII files, converts them to PyG heterogeneous
graphs, and creates dataloaders. `components_model_vocab_filename` is required;
it identifies a YAML mapping from component model names to integer vocabulary
indices, resolved relative to the configured OSIRIS `src` directory.

For example, the vocabulary YAML can contain:

```yaml
sky130_fd_pr__nfet_01v8: 0
sky130_fd_pr__pfet_01v8: 1
```

```python
from ams_gfn.data import OsirisCircuitDataset
from ams_gfn.data.dataloaders import create_dataloaders

datasets = OsirisCircuitDataset(
    root="/network/projects/amsgfn",
    src="$root/osiris",
    summary_filename="osiris.parquet",
    components_model_vocab_filename="components_model_vocab.yaml",
    test_fraction=0.2,
    validation_fraction=0.1,
    split_seed=42,
    validation_seed=43,
)

dataloaders = create_dataloaders(datasets, batch_size=32, num_workers=2)
```

The pipeline parses SPICE and GDSII inputs, builds typed circuits, converts
them to PyG `HeteroData`, processes graph samples, and creates data splits:
The current branch provides the reusable data components; a model-training
entry point will consume these dataloaders separately.

`components_model_vocab_filename` is required. It identifies a YAML mapping
from component model names to integer vocabulary indices, resolved relative to
the configured `src` directory. The resulting component graph store includes
`model` and `device_type` integer tensors in addition to the continuous `x`
features. For example:

```yaml
sky130_fd_pr__nfet_01v8: 0
sky130_fd_pr__pfet_01v8: 1
```

The OSIRIS summary parquet uses `circuit_family` for stratified splitting.
Each graph row must also include `netlist_member`, `layout_member`, and
`pex_score`. The file-member columns locate the SPICE netlist and GDSII layout.
`pex_score` is a matrix whose third column (index 2) supplies the graph-level
`y` target: RMSE in volts for the low, mid, and high frequency bands. The graph
dataset raises a `ValueError` if any of its three required columns are absent.

Configuration files can be loaded by application code with the safe utility:

```python
from ams_gfn.utils.yaml import load_yaml

config = load_yaml("configs/data/osiris_dataset.yaml")
```

The loader accepts only standard YAML values and requires the document root to
be a mapping. It does not construct arbitrary Python objects.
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
valid W&B credentials in the environment. The data and model groups selected by
`configs/config.yaml` must also contain valid Hydra targets and dataset paths
before starting a run.

Hydra configuration files are stored in `configs/`; pass additional overrides
using the standard `key=value` syntax, for example:

```bash
uv run python scripts/train_model.py logger=debug training.max_steps=20
```

The training factory instantiates the configured dataset and model, builds
train/validation/test dataloaders, and creates the trainer. The trainer uses
Lightning Fabric, Hydra-instantiated metrics/optimizer/scheduler configurations,
and saves checkpoints to the configured `training.checkpoint_dir`.

### Data pipeline

The data pipeline can be used independently through its Python API. It reads an
OSIRIS parquet summary, creates deterministic train/validation/test splits,
builds circuits from SPICE and GDSII files, converts them to PyG heterogeneous
graphs, and creates dataloaders.

The dataset requires `components_model_vocab_filename`, a YAML mapping of
component model names to integer indices. Its path is resolved relative to the
configured OSIRIS `src` directory. For example:

```yaml
sky130_fd_pr__nfet_01v8: 0
sky130_fd_pr__pfet_01v8: 1
```

```python
from ams_gfn.data import OsirisCircuitDataset
from ams_gfn.data.dataloaders import create_dataloaders

datasets = OsirisCircuitDataset(
    root="/network/projects/amsgfn",
    src="$root/osiris",
    summary_filename="osiris.parquet",
    components_model_vocab_filename="components_model_vocab.yaml",
    test_fraction=0.2,
    validation_fraction=0.1,
    split_seed=42,
    validation_seed=43,
)

dataloaders = create_dataloaders(datasets, batch_size=32, num_workers=2)
```

The data pipeline can also be used independently of the training entry point.
It reads an OSIRIS parquet summary, creates deterministic train/validation/test
splits, builds circuits from referenced SPICE and GDSII files, converts them
to PyTorch Geometric heterogeneous graphs, and creates PyG dataloaders.

Select local CSV logging for a debug run:

```bash
uv run python scripts/train_model.py logger=debug
```

### Data pipeline

The implemented pipeline is organized as follows:

1. `parsers/spice.py` parses the source netlist into typed circuit objects.
2. `parsers/gdsii.py` extracts placement, routing, and layout geometry.
3. `builders/circuit.py` combines the parsed data into an enriched `Circuit`.
4. `converters/pyg.py` converts components and nets into PyG `HeteroData`.
5. `datasets.py` processes graph samples and creates deterministic data splits.
6. `dataloaders.py` creates shuffled training and sequential validation/test
   loaders.

The graph contains component and net nodes with `connects_to`, `connected_by`,
and `near` edge types. Component nodes include categorical `model` and
`device_type` tensors (`torch.long`); model indices use the supplied vocabulary
and device types use the stable `DeviceType` enum. Component features in `x`
are `width`, `length`, `nf`, `m`, `log1p(value)`, `x`, `y`, `x_reflection`,
`bw`, `bh`, `split_count`, `sin(angle)`, and `cos(angle)`. Net features include
routed-layer areas, via count, routing spans, and log-scaled electrical values.
Connection edges contain pin offsets and `terminal_id`; proximity edges
contain log-scaled centre distance. Feature ordering is stable for model
compatibility, and missing-value masks follow the same order as their
corresponding features.

Application code can load YAML configuration files with
`ams_gfn.utils.yaml.load_yaml`. It uses `yaml.safe_load`, requires the document
root to be a mapping, and does not construct arbitrary Python objects:

```python
from ams_gfn.utils.yaml import load_yaml

config = load_yaml("configs/data/osiris_dataset.yaml")
```
The circuit builder resolves each component terminal against the complete net
collection and creates one pin connection for each terminal whose net exists.
GDSII device matching uses device type, terminal-net geometry overlap, and
whether MOS cell style markers (`DCL` and `4T`) match diode-connected and
four-terminal topology. OSIRIS MOS subcells named with `_Xn_Ym_` dimensions
contribute `2 * n * m` fingers; subcell finger counts are accumulated until the
SPICE component's finger count is met.

The converter keeps a stable feature order for downstream models:

- Component features: `width`, `length`, `nf`, `m`, `log1p(value)`, `x`, `y`,
  `x_reflection`, `bw`, `bh`, `split_count`, `sin(angle)`, and `cos(angle)`.
  At placement, the first seven are not stage-masked; actually missing values
  still follow the missing-value policy. Later layout features are stage-masked.
  Orientation angles are degrees and are converted to radians before
  calculating sine and cosine.
- Net features: `is_port`, `li1`, `met1`, `met2`, `met3`, `met4`, `met5`,
  `via_count`, `span_x`, `span_y`, `log1p(r)`, and `log1p(c)`. `is_port` is
  not stage-masked at placement; missing values still follow the missing-value
  policy. The remaining features are routing data.
- Connection edges: pin offsets and `terminal_id`, mirrored on the reverse
  `connected_by` relation.
- Proximity edges: log-scaled centre distance.

Missing-value masks follow the same ordering as their corresponding features
and edge attributes.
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
│   ├── data/
│   │   ├── components_model_vocab.yaml
│   │   └── osiris_dataset.yaml     # OSIRIS dataset configuration
│   ├── logger/
│   │   ├── debug.yaml              # Local CSV logging
│   │   └── online.yaml             # Weights & Biases logging
│   ├── model/
│   │   └── proxy_gnn.yaml
│   └── training/
│       └── proxy_config.yaml        # Trainer, metrics, optimizer, scheduler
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
│   │   └── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── builders/
│   │   │   ├── __init__.py
│   │   │   └── circuit.py          # Build circuits from SPICE and GDSII data
│   │   ├── converters/
│   │   │   ├── json.py
│   │   │   └── pyg.py              # Convert circuits to PyG HeteroData
│   │   ├── dataloaders.py          # Create train/validation/test loaders
│   │   ├── datasets.py             # Load and split OSIRIS data
│   │   ├── enum.py
│   │   ├── parsers/
│   │   │   ├── __init__.py
│   │   │   ├── gdsii.py            # Parse GDSII layout data
│   │   │   └── spice.py            # Parse SPICE netlists
│   │   └── types.py                # Typed circuit representations
│   ├── gflownet/
│   │   └── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── surrogate.py            # PEX surrogate GNN and its training loop
│   ├── objectives/
│   │   └── __init__.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── factory.py              # Construct configured training components
│   │   └── trainer.py              # Lightning Fabric training and evaluation
│   └── utils/
│       ├── __init__.py
│       ├── logging.py              # Centralized project logging configuration
│       ├── wandb.py                # Experiment logger creation and metric forwarding
│       └── yaml.py                 # Safe YAML configuration loading
├── scripts/
│   └── train_model.py              # Hydra training entry point
├── tests/
│   ├── data/
│   │   ├── converters/
│   │   │   ├── test_pyg.py
│   │   │   └── test_pyg_masking.py
│   │   ├── samples/
│   │   │   ├── gdsii/miller_ota_3.gds
│   │   │   └── spice/miller_ota_3.sp
│   │   ├── README.md
│   │   ├── conftest.py
│   │   ├── test_circuit_builder.py
│   │   ├── test_dataloaders.py
│   │   ├── test_datasets.py
│   │   ├── test_gdsii_parser.py
│   │   ├── test_netlist_parser.py
│   │   └── test_types.py
│   ├── training/                   # Training factory and trainer tests
│   │   ├── test_factory.py
│   │   └── test_trainer.py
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
