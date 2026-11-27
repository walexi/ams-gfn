# Contributing

Thanks for contributing to AMS-GFN.

## Development setup

Install Python 3.13 and uv, then install the development environment:

```bash
uv sync --dev
uv run pre-commit install
```

## Before opening a pull request

Run the same checks used by CI:

```bash
uv run pre-commit run --all-files
uv run pytest --cov=ams_gfn --cov-report=term-missing
uv run mypy src tests
```

Keep pull requests focused, explain the motivation, and include tests for
behavioral changes. Update the README or `docs/` when user-facing behavior,
configuration, or experiment procedures change.

## Experiments

Record the configuration, random seed, data version, Git commit, environment,
and output location for reproducible experiments. Do not commit datasets,
checkpoints, credentials, or generated result directories.

## Commit and pull-request expectations

- Use clear, imperative commit messages.
- Keep formatting and linting clean.
- Describe validation performed in the pull request.
- Request review from the relevant code owner when ownership is configured.
