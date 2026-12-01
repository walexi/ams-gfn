# Configuration

Hydra configuration files live under `configs/`. Keep reusable defaults in
`configs/config.yaml` and place experiment-specific configurations in clearly
named subdirectories.

Record command-line overrides with experiment artifacts. At minimum, preserve
the selected configuration, random seed, Git commit, Python version, and data
version for every reported result.

## OSIRIS data configuration

The OSIRIS dataset configuration is stored in
[`configs/data/osiris_dataset.yaml`](../configs/data/osiris_dataset.yaml):

```yaml
root: /network/projects/amsgfn
src: $root/osiris
summary_filename: osiris.parquet
```

`summary_filename` identifies the parquet summary table. Each row must provide
the circuit family and the paths used by the graph dataset to locate its SPICE
and GDSII files. The dataset API uses `test_fraction`, `validation_fraction`,
`split_seed`, and `validation_seed` to create reproducible splits. The optional
`limit` and `circuit_family` settings are useful for debugging or selecting a
subset of OSIRIS.

The data pipeline can be initialized directly from Python:

```python
from ams_gfn.data import OsirisCircuitDataset

datasets = OsirisCircuitDataset(
    root="/network/projects/amsgfn",
    src="$root/osiris",
    summary_filename="osiris.parquet",
)
```
