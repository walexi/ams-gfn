"""Tests for the immutable circuit builder."""

import logging
from pathlib import Path

import pytest
from klayout import db

from ams_gfn.data import CircuitStage, Orientation, TerminalType
from ams_gfn.data.builders import build_circuit
from ams_gfn.data.builders.circuit import _choose_gds_devices
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import DeviceType
from ams_gfn.data.types import Component


def test_choose_gds_devices_prefers_finger_count_that_fits() -> None:
    """Avoid consuming a larger cell when a candidate fits the finger demand."""
    component = Component(
        name="M1",
        device_type=DeviceType.NFET,
        model="nfet",
        terminals={"D": "d", "G": "g", "S": "s", "B": "b"},
        width=1.0,
        length=1.0,
        nf=2.0,
        m=1.0,
        value=0.0,
    )
    net_geometry = {"d": {"region": db.Region(db.Box(0, 0, 10, 10))}}
    gds_devices = [
        {
            "type_id": DeviceType.NFET,
            "bbox": db.Box(0, 0, 10, 10),
            "cell_name": "NMOS_4T",
            "sub_nf": 4,
        },
        {
            "type_id": DeviceType.NFET,
            "bbox": db.Box(20, 20, 30, 30),
            "cell_name": "NMOS_4T",
            "sub_nf": 2,
        },
    ]

    chosen = _choose_gds_devices(component, gds_devices, net_geometry, set())

    assert [index for index, _ in chosen] == [1]


def test_choose_gds_devices_prefers_exact_finger_count() -> None:
    """Preserve smaller cells when a larger exact-fit cell is available."""
    component = Component(
        name="M1",
        device_type=DeviceType.NFET,
        model="nfet",
        terminals={"D": "d", "G": "g", "S": "s", "B": "b"},
        width=1.0,
        length=1.0,
        nf=4.0,
        m=1.0,
        value=0.0,
    )
    net_geometry = {"d": {"region": db.Region(db.Box(0, 0, 10, 10))}}
    gds_devices = [
        {
            "type_id": DeviceType.NFET,
            "bbox": db.Box(0, 0, 10, 10),
            "cell_name": "NMOS_4T",
            "sub_nf": 2,
        },
        {
            "type_id": DeviceType.NFET,
            "bbox": db.Box(20, 20, 30, 30),
            "cell_name": "NMOS_4T",
            "sub_nf": 4,
        },
    ]

    chosen = _choose_gds_devices(component, gds_devices, net_geometry, set())

    assert [index for index, _ in chosen] == [1]


def test_build_circuit_from_samples(spice_sample: Path, gdsii_sample: Path) -> None:
    """Build an enriched circuit from the sample SPICE and GDSII files."""
    circuit = build_circuit(spice_sample, gdsii_sample)

    assert circuit.name == "miller_ota_3"
    assert circuit.stage is CircuitStage.ROUTING
    assert circuit.components
    assert circuit.nets
    assert all(component.x is not None for component in circuit.components)
    expected_connection_count = sum(
        len(component.terminals) for component in circuit.components
    )
    assert len(circuit.pin_connections) == expected_connection_count
    assert all(
        connection.component is not None and connection.terminal is not None
        for connection in circuit.pin_connections
    )
    expected_connections = {
        (component.name, TerminalType[terminal])
        for component in circuit.components
        for terminal in component.terminals
    }
    actual_connections = {
        (connection.component.name, connection.terminal)
        for connection in circuit.pin_connections
        if connection.component is not None and connection.terminal is not None
    }
    assert actual_connections == expected_connections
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


def test_per_circuit_messages_are_debug(
    spice_sample: Path, gdsii_sample: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep repetitive parsing and conversion logs available only at debug level."""
    caplog.set_level(logging.DEBUG, logger="ams_gfn.data")
    circuit = build_circuit(spice_sample, gdsii_sample)
    CircuitHeteroDataConverter({}).convert(circuit)

    messages = (
        "Building circuit from SPICE=",
        "Parsed SPICE circuit ",
        "Reading GDSII file:",
        "Parsed GDSII file ",
        "Built circuit ",
        "Converting circuit ",
    )
    for message in messages:
        matching = [
            record for record in caplog.records if record.message.startswith(message)
        ]
        assert matching and all(record.levelno == logging.DEBUG for record in matching)
