"""Tests for immutable circuit data types."""

from dataclasses import FrozenInstanceError

import pytest

from ams_gfn.data import (
    Circuit,
    CircuitStage,
    Component,
    DeviceType,
    Net,
    Orientation,
    OrientationType,
    PinConnection,
    TerminalType,
)


def test_circuit_stage_identifies_available_layout_data() -> None:
    """Represent placement-only and routed circuits with explicit stages."""
    assert CircuitStage.PLACEMENT.value == "placement"
    assert CircuitStage.ROUTING.value == "routing"

    placement_circuit = Circuit(
        name="placement",
        components=(),
        nets=(),
        stage=CircuitStage.PLACEMENT,
    )
    routed_circuit = Circuit(
        name="routed",
        components=(),
        nets=(),
        stage=CircuitStage.ROUTING,
    )

    assert placement_circuit.stage is CircuitStage.PLACEMENT
    assert routed_circuit.stage is CircuitStage.ROUTING


def test_orientation_type_preserves_rotation_and_reflection() -> None:
    """Keep reflected and non-reflected orientations distinct."""
    assert OrientationType.R0 != OrientationType.MX
    assert OrientationType.R90 != OrientationType.MXR90
    assert OrientationType.R0.angle == 0
    assert OrientationType.MX.angle == 0
    assert not OrientationType.R0.x_reflection
    assert OrientationType.MX.x_reflection

    assert OrientationType.from_layout(0, False) is OrientationType.R0
    assert OrientationType.from_layout(0, True) is OrientationType.MX
    assert OrientationType.from_layout(90, True) is OrientationType.MXR90

    with pytest.raises(ValueError, match="Unsupported Manhattan orientation"):
        OrientationType.from_layout(45, False)


def test_orientation_supports_arbitrary_layout_angles() -> None:
    """Preserve non-Manhattan layout rotations without quantization."""
    orientation = Orientation.from_layout(362.0, True)

    assert orientation.angle == 2.0
    assert orientation.x_reflection


def test_component_freezes_terminal_mapping() -> None:
    """Prevent mutation of a component's terminal mapping."""
    component = Component(
        name="M0",
        device_type=DeviceType.NFET,
        model="nfet",
        terminals={"D": "net_d"},
        width=2.0,
        length=0.15,
        nf=2.0,
        m=1.0,
        value=0.0,
    )

    assert component.terminals["D"] == "net_d"
    with pytest.raises(TypeError):
        component.terminals["D"] = "other"  # type: ignore[index]


def test_domain_objects_are_frozen_and_slotted() -> None:
    """Reject mutation and undeclared attributes on domain objects."""
    net = Net("VDD")
    component = Component(
        "R0",
        DeviceType.RESISTOR,
        "resistor",
        {"P": "VDD"},
        0,
        0,
        1,
        1,
        10,
    )
    connection = PinConnection(pin=net, component=component, terminal=TerminalType.P)
    circuit = Circuit(
        "test",
        (component,),
        (net,),
        (connection,),
        stage=CircuitStage.PLACEMENT,
    )

    assert circuit.pin_connections == (connection,)
    assert circuit.stage is CircuitStage.PLACEMENT
    with pytest.raises(FrozenInstanceError):
        net.name = "GND"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        component.extra = 1  # type: ignore[attr-defined]
