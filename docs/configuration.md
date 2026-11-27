# Configuration

Hydra configuration files live under `configs/`. Keep reusable defaults in
`configs/config.yaml` and place experiment-specific configurations in clearly
named subdirectories.

Record command-line overrides with experiment artifacts. At minimum, preserve
the selected configuration, random seed, Git commit, Python version, and data
version for every reported result.
