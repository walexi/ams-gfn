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
components_model_vocab_filename: components_model_vocab.yaml
```

`summary_filename` identifies the parquet summary table. Each row must include
`circuit_family`, `netlist_member`, `layout_member`, and `pex_score`.
`circuit_family` is used for splitting and optional filtering; the member
columns identify the SPICE and GDSII input files. `pex_score` is a score matrix
whose third column (index 2) provides the graph-level target: RMSE in volts for
the low, mid, and high frequency bands. The graph dataset validates that
`netlist_member`, `layout_member`, and `pex_score` are present.

`components_model_vocab_filename` is required and identifies a YAML mapping
from component model names to integer vocabulary indices. The file is resolved
relative to `src`.

The dataset API uses `test_fraction`, `validation_fraction`, `split_seed`, and
`validation_seed` to create reproducible splits. The optional `limit` and
`circuit_family` settings are useful for debugging or selecting a subset of
OSIRIS.

The data pipeline can be initialized directly from Python:

```python
from ams_gfn.data import OsirisCircuitDataset

datasets = OsirisCircuitDataset(
    root="/network/projects/amsgfn",
    src="$root/osiris",
    summary_filename="osiris.parquet",
    components_model_vocab_filename="components_model_vocab.yaml",
)
```

The vocabulary is used by
`CircuitHeteroDataConverter` to populate
`graph["component"].model`. The same component store contains
`graph["component"].device_type`, encoded with the stable `DeviceType` enum.

For application code that needs to read a YAML file directly, use
`ams_gfn.utils.yaml.load_yaml`. It uses `yaml.safe_load`, requires a mapping at
the document root, and raises clear errors for missing, malformed, or
non-mapping files:

```python
from ams_gfn.utils.yaml import load_yaml

config = load_yaml("configs/data/osiris_dataset.yaml")
```
