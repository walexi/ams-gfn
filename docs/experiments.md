# Experiments and reproducibility

Each experiment should record:

- the objective and hypothesis;
- the Hydra configuration and command-line overrides;
- random seeds;
- the Git commit and Python/package versions;
- dataset identity and preprocessing;
- fixed `split_seed`, `validation_seed`, `force_reload`, and `missing_value_policy`;
- target transform and `scale_target` setting, including the scaler fit split;
- metrics, plots, logs, and checkpoint locations.

The Hydra training entry point is `scripts/train_model.py`. Record its exact
command and overrides, including the logger choice (`logger=debug` for local
CSV output or `logger=online` for Weights & Biases), split seeds, model seed,
`per_band_loss_weight`, and checkpoint selection mode. Fixed split seeds keep
train, validation, and test membership comparable across runs. The trainer
records hyperparameters and metrics in the selected experiment logger; for
online runs, also retain the W&B project, group, run name, and run URL.
Record metric units as well: training/validation metrics are in `log1p` target
space after undoing standardization, while test metrics and logged prediction
tables are converted back to original PEX units.

Large data, checkpoints, and generated results are intentionally excluded from
Git. Use an external artifact store or a data-versioning tool such as DVC,
MLflow, or Weights & Biases when the project selects one.
