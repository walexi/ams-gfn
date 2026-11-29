"""Tests for the SPICE netlist parser."""

from pathlib import Path

import pytest

from ams_gfn.data.parsers.spice import parse_eng_value, parse_netlist


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1k", 1e3), ("2.5u", 2.5e-6), ("10meg", 10e6), ("bad", 0.0)],
)
def test_parse_eng_value(text: str, expected: float) -> None:
    """Convert an engineering-suffix value to its numeric representation."""
    assert parse_eng_value(text) == pytest.approx(expected)


def test_parse_netlist_reads_sample(spice_sample: Path) -> None:
    """Parse the checked-in SPICE sample into an immutable circuit."""
    circuit = parse_netlist(spice_sample)

    assert circuit.name == "miller_ota_3"
    assert len(circuit.components) == 11
    assert {component.name for component in circuit.components} >= {"M0", "C0", "R0"}
    assert {net.name for net in circuit.nets} >= {"INM", "INP", "VDD", "GND"}
    assert len(circuit.pin_connections) == 5


def test_parse_netlist_rejects_missing_file(tmp_path: Path) -> None:
    """Raise an error when the requested SPICE file is absent."""
    with pytest.raises(FileNotFoundError):
        parse_netlist(tmp_path / "missing.sp")
