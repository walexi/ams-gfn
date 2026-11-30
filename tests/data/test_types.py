"""Tests for immutable circuit data types."""

from dataclasses import FrozenInstanceError

import pytest

from ams_gfn.data import (
    Circuit,
    CircuitStage,
    Component,
    Net,
    PinConnection,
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


def test_component_freezes_terminal_mapping() -> None:
    """Prevent mutation of a component's terminal mapping."""
    component = Component(
        name="M0",
        device_type=1.0,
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
    component = Component("R0", 4.0, "resistor", {"P": "VDD"}, 0, 0, 1, 1, 10)
    connection = PinConnection(pin=net, component=component, terminal="P")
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
