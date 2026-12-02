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
