"""Tests for the immutable circuit builder."""

from pathlib import Path

from ams_gfn.data import CircuitStage, Orientation, TerminalType
from ams_gfn.data.builders import build_circuit


def test_build_circuit_from_samples(spice_sample: Path, gdsii_sample: Path) -> None:
    """Build an enriched circuit from the sample SPICE and GDSII files."""
    circuit = build_circuit(spice_sample, gdsii_sample)

    assert circuit.name == "miller_ota_3"
    assert circuit.stage is CircuitStage.ROUTING
    assert circuit.components
    assert circuit.nets
    assert all(
        component.bw is None or component.bw >= 0 for component in circuit.components
    )
    assert all(net.is_port in (0.0, 1.0) for net in circuit.nets)
    assert all(connection.pin in circuit.nets for connection in circuit.pin_connections)
    assert all(
        connection.component in circuit.components
        for connection in circuit.pin_connections
    )
    assert all(
        component.orientation is None or isinstance(component.orientation, Orientation)
        for component in circuit.components
    )
    assert any(component.orientation is not None for component in circuit.components)
    assert all(
        connection.terminal is None or isinstance(connection.terminal, TerminalType)
        for connection in circuit.pin_connections
    )
