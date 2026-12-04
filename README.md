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

## Running the project

The data pipeline is available as a Python API. It reads an OSIRIS parquet
summary, splits it into train/validation/test tables, builds circuits from the
referenced SPICE and GDSII files, converts them to PyTorch Geometric
heterogeneous graphs, and creates PyG dataloaders.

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

dataloaders = create_dataloaders(
    datasets,
    batch_size=32,
    num_workers=2,
)
```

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

Hydra configuration files are stored in `configs/`. Add experiment-specific
values to `configs/config.yaml` and pass overrides to a Hydra entry point with
the usual `key=value` syntax. For example:

```bash
uv run python path/to/your_script.py learning_rate=0.001
```

### Data pipeline

The implemented pipeline is organized as follows:

1. `parsers/spice.py` parses the source netlist into typed circuit objects.
2. `parsers/gdsii.py` extracts placement, routing, and layout geometry.
3. `builders/circuit.py` combines the parsed data into an enriched `Circuit`.
4. `converters/pyg.py` converts components and nets into a PyG `HeteroData`
   graph, including missing-value masks for placement-only data.
5. `datasets.py` processes graph samples and creates deterministic data splits.
6. `dataloaders.py` creates shuffled training and sequential validation/test
   loaders.

The graph contains component and net nodes with the following edge types:
`connects_to`, `connected_by`, and `near`.

Component nodes also expose categorical `model` and `device_type` tensors,
encoded as `torch.long`. Model values use the supplied vocabulary and device
types use the stable `DeviceType` enum values.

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
│   ├── config.yaml                  # Hydra configuration
│   └── data/
│       └── osiris_dataset.yaml     # OSIRIS dataset configuration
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
│   └── utils/
│       ├── __init__.py
│       ├── logging.py              # Centralized project logging configuration
│       └── yaml.py                 # Safe YAML configuration loading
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
│   ├── utils/
│   │   └── test_logging.py         # Logging configuration tests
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

_This README was autogenerated by Codex._
