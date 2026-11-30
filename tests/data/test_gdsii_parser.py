"""Tests for the GDSII parser."""

from pathlib import Path

import pytest

from ams_gfn.data import DeviceType, OrientationType
from ams_gfn.data.parsers.gdsii import parse_gdsii


def test_parse_gdsii_reads_sample(gdsii_sample: Path) -> None:
    """Parse the checked-in GDSII sample into devices and net geometry."""
    devices, net_geometry, metadata = parse_gdsii(gdsii_sample)

    assert devices
    assert net_geometry
    assert len(metadata) == 3
    assert metadata[2] > 0
    assert all({"cell_name", "type_id", "bbox"} <= device.keys() for device in devices)
    assert all(isinstance(device["type_id"], DeviceType) for device in devices)
    assert all(isinstance(device["orientation"], OrientationType) for device in devices)


def test_parse_gdsii_rejects_missing_file(tmp_path: Path) -> None:
    """Raise an error when the requested GDSII file is absent."""
    with pytest.raises(FileNotFoundError):
        parse_gdsii(tmp_path / "missing.gds")
