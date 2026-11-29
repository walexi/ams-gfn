"""Shared fixtures for data parser and builder tests."""

from pathlib import Path

import pytest

SAMPLES_DIR = Path(__file__).parent / "samples"
SPICE_SAMPLE = SAMPLES_DIR / "spice" / "miller_ota_3.sp"
GDSII_SAMPLE = SAMPLES_DIR / "gdsii" / "miller_ota_3.gds"


def _require_sample(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(
            f"Missing test sample {path}. Copy the required sample files into "
            "tests/data/samples/spice and tests/data/samples/gdsii; see "
            "tests/data/README.md."
        )
    return path


@pytest.fixture
def spice_sample() -> Path:
    """Return the checked-in sample SPICE netlist."""
    return _require_sample(SPICE_SAMPLE)


@pytest.fixture
def gdsii_sample() -> Path:
    """Return the checked-in sample GDSII layout."""
    return _require_sample(GDSII_SAMPLE)
