# Data test samples

The parser and circuit-builder tests use representative files from
`Osiris_Dataset`:

- `samples/spice/miller_ota_3.sp` — pre-layout SPICE netlist.
- `samples/gdsii/miller_ota_3.gds` — GDSII layout sample.

Before running the data tests, verify that these files are present in the
folders above. They are included in the repository on this branch. If a
checkout does not contain them, copy a compatible SPICE file into
`tests/data/samples/spice/` and a compatible GDSII file into
`tests/data/samples/gdsii/`. The fixtures skip sample-dependent tests with an
explanatory message when a required file is missing.

Run the tests from the repository root with:

```bash
uv run pytest tests/data tests/test_smoke.py
```
