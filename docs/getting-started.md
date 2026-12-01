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
