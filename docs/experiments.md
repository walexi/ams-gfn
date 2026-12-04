# Experiments and reproducibility

Each experiment should record:

- the objective and hypothesis;
- the Hydra configuration and command-line overrides;
- random seeds;
- the Git commit and Python/package versions;
- dataset identity and preprocessing;
- metrics, plots, logs, and checkpoint locations.

The Hydra training entry point is `scripts/train_model.py`. Record its exact
command and overrides, including the logger choice (`logger=debug` for local
CSV output or `logger=online` for Weights & Biases). The trainer records its
hyperparameters in the selected experiment logger; for online runs, also retain
the W&B project, group, run name, and run URL with the experiment record.

Large data, checkpoints, and generated results are intentionally excluded from
Git. Use an external artifact store or a data-versioning tool such as DVC,
MLflow, or Weights & Biases when the project selects one.
