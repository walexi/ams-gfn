# Experiments and reproducibility

Each experiment should record:

- the objective and hypothesis;
- the Hydra configuration and command-line overrides;
- random seeds;
- the Git commit and Python/package versions;
- dataset identity and preprocessing;
- metrics, plots, logs, and checkpoint locations.

Large data, checkpoints, and generated results are intentionally excluded from
Git. Use an external artifact store or a data-versioning tool such as DVC,
MLflow, or Weights & Biases when the project selects one.
