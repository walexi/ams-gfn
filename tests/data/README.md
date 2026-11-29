# Data test samples

The parser and circuit-builder tests use representative files from
`Osiris_Dataset`:

- `samples/spice/miller_ota_3.sp` — pre-layout SPICE netlist.
- `samples/gdsii/miller_ota_3.gds` — GDSII layout sample.

Before running the data tests, make sure these sample files are present in
the folders above. If the samples are not included in a checkout, copy a
compatible SPICE file into `tests/data/samples/spice/` and a compatible GDSII
file into `tests/data/samples/gdsii/`. The fixtures skip sample-dependent
tests with an explanatory message when a required file is missing.

Run the tests from the repository root with:

```bash
uv run pytest tests/data tests/test_smoke.py
```
