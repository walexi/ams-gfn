# Experiments

Use this directory for experiment notes and reproducibility metadata.

Generated logs, checkpoints, and results are ignored by Git. Every experiment
note should identify its configuration, overrides, random seed, Git commit,
dataset version, and artifact locations. For target-scaling experiments, also
record the target transform, `scale_target` setting, which split fitted the
scaler, and the units used for each reported metric. The current pipeline uses
`log1p` targets, fits the scaler on training data only, and reports test metrics
in the original PEX units.
