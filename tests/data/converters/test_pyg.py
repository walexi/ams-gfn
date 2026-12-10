"""Tests for converting circuits into PyTorch Geometric heterogeneous graphs."""

from dataclasses import replace

import pytest
import torch
from torch_geometric.data import HeteroData

from ams_gfn.data import (
    Circuit,
    CircuitStage,
    Component,
    Net,
    Orientation,
    PinConnection,
    TerminalType,
)
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import DeviceType

COMPONENTS_MODEL_VOCAB = {
    "resistor": 0,
    "sky130_fd_pr__pfet_01v8": 1,
    "sky130_fd_pr__nfet_01v8": 2,
}


@pytest.fixture
def sample_circuit() -> Circuit:
    """Return a small circuit covering component, net, and proximity edges."""
    vdd = Net("VDD", is_port=1.0)
    out = Net("OUT", span_x=2.0, span_y=1.0)
    component_a = Component(
        name="M0",
        device_type=DeviceType.NFET,
        model="sky130_fd_pr__nfet_01v8",
        terminals={"D": "OUT", "G": "VDD"},
        width=1.0,
        length=0.15,
        nf=2.0,
        m=1.0,
        value=0.0,
        x=1.0,
        y=2.0,
    )
    component_b = Component(
        name="R0",
        device_type=DeviceType.RESISTOR,
        model="resistor",
        terminals={"P": "OUT", "N": "VDD"},
        width=0.0,
        length=0.0,
        nf=1.0,
        m=1.0,
        value=10.0,
        x=1.5,
        y=2.0,
    )
    component_a = replace(component_a, near=component_b)

    return Circuit(
        name="sample",
        components=(component_a, component_b),
        nets=(vdd, out),
        pin_connections=(
            PinConnection(pin=out, component=component_a, terminal=TerminalType.D),
            PinConnection(pin=vdd, component=component_a, terminal=TerminalType.G),
            PinConnection(pin=out, component=component_b, terminal=TerminalType.P),
            PinConnection(pin=vdd, component=component_b, terminal=TerminalType.N),
        ),
    )


def test_convert_returns_heterogeneous_data(sample_circuit: Circuit) -> None:
    """Convert a Circuit into a PyG HeteroData object."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)

    assert isinstance(graph, HeteroData)
    assert set(graph.node_types) == {"component", "net"}
    assert {
        ("component", "connects_to", "net"),
        ("net", "connected_by", "component"),
        ("component", "near", "component"),
    } <= set(graph.edge_types)


def test_convert_creates_one_node_per_domain_object(
    sample_circuit: Circuit,
) -> None:
    """Create one component node and one net node for each domain object."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)

    assert graph["component"].num_nodes == len(sample_circuit.components)
    assert graph["net"].num_nodes == len(sample_circuit.nets)
    assert graph["component"].x.shape[0] == len(sample_circuit.components)
    assert graph["net"].x.shape[0] == len(sample_circuit.nets)


def test_convert_encodes_component_model_and_device_type(
    sample_circuit: Circuit,
) -> None:
    """Store component model and device type encodings on the component nodes."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)
    component_store = graph["component"]

    assert component_store.model.dtype == torch.long
    assert component_store.device_type.dtype == torch.long
    assert component_store.model.tolist() == [2, 0]
    assert component_store.device_type.tolist() == [
        int(DeviceType.NFET),
        int(DeviceType.RESISTOR),
    ]


def test_convert_creates_forward_and_reverse_connection_edges(
    sample_circuit: Circuit,
) -> None:
    """Represent every component-net connection in both graph directions."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)
    forward = graph["component", "connects_to", "net"].edge_index
    reverse = graph["net", "connected_by", "component"].edge_index

    assert forward.shape == (2, len(sample_circuit.pin_connections))
    assert reverse.shape == (2, len(sample_circuit.pin_connections))
    assert torch.equal(forward, reverse.flip(0))


def test_convert_encodes_connection_terminal_types(sample_circuit: Circuit) -> None:
    """Store terminal enums as integer edge attributes."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)
    terminal_ids = graph["component", "connects_to", "net"].terminal_id

    assert terminal_ids.dtype == torch.long
    assert terminal_ids.tolist() == [
        int(TerminalType.D),
        int(TerminalType.G),
        int(TerminalType.P),
        int(TerminalType.N),
    ]


@pytest.mark.parametrize("missing_field", ["component", "terminal"])
def test_convert_rejects_incomplete_pin_connections(
    sample_circuit: Circuit, missing_field: str
) -> None:
    """Reject pin connections missing a component or terminal."""
    original = sample_circuit.pin_connections[0]
    connection = (
        replace(original, component=None)
        if missing_field == "component"
        else replace(original, terminal=None)
    )
    circuit = replace(sample_circuit, pin_connections=(connection,))

    with pytest.raises(ValueError, match=f"Pin connection has no {missing_field}"):
        CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(circuit)


def test_convert_creates_proximity_edges(sample_circuit: Circuit) -> None:
    """Represent each declared component proximity relationship as an edge."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)
    near_edges = graph["component", "near", "component"].edge_index

    assert near_edges.shape == (2, 1)
    assert near_edges.tolist() == [[0], [1]]


def test_convert_uses_float_node_features(sample_circuit: Circuit) -> None:
    """Expose component and net encodings as model-ready floating-point tensors."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)

    assert graph["component"].x.dtype.is_floating_point
    assert graph["net"].x.dtype.is_floating_point
    assert graph["component"].x.ndim == 2
    assert graph["net"].x.ndim == 2


def test_convert_includes_missing_value_masks(sample_circuit: Circuit) -> None:
    """Expose masks for node and edge features by default."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(sample_circuit)

    assert len(graph["component"].x_mask) == len(sample_circuit.components)
    assert len(graph["net"].x_mask) == len(sample_circuit.nets)
    assert len(graph["component", "connects_to", "net"].edge_attr_mask) == len(
        sample_circuit.pin_connections
    )


def test_convert_preserves_placement_features_during_placement(
    sample_circuit: Circuit,
) -> None:
    """Keep the first seven component features available at placement stage."""
    placement_circuit = replace(sample_circuit, stage=CircuitStage.PLACEMENT)
    component_store = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(
        placement_circuit
    )["component"]

    assert not component_store.x_mask[:, :7].any()
    assert component_store.x_mask[:, 7:].all()
    assert torch.equal(
        component_store.x[:, 5:7],
        torch.tensor([[1.0, 2.0], [1.5, 2.0]]),
    )


def test_convert_preserves_net_port_feature_during_placement(
    sample_circuit: Circuit,
) -> None:
    """Keep the net port indicator while masking routing features."""
    placement_circuit = replace(sample_circuit, stage=CircuitStage.PLACEMENT)
    net_store = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(
        placement_circuit
    )["net"]

    assert net_store.x[:, 0].tolist() == [1.0, 0.0]
    assert net_store.x_mask[:, 0].tolist() == [False, True]
    assert net_store.x_mask[:, 1:].all()


def test_convert_masks_net_routing_features_without_components() -> None:
    """Mask net routing features at placement even when the circuit has no devices."""
    circuit = Circuit(
        name="net-only",
        components=(),
        nets=(Net("VDD", is_port=1.0, li1=5.0),),
        stage=CircuitStage.PLACEMENT,
    )
    net_store = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(circuit)[
        "net"
    ]

    assert net_store.x[0, 0].item() == 1.0
    assert not net_store.x_mask[0, 0]
    assert net_store.x_mask[0, 1:].all()


@pytest.mark.parametrize(
    ("angle", "expected"),
    [(90.0, [1.0, 0.0]), (180.0, [0.0, -1.0])],
)
def test_convert_calculates_orientation_features_from_degrees(
    sample_circuit: Circuit,
    angle: float,
    expected: list[float],
) -> None:
    """Calculate sine and cosine after converting layout angles to radians."""
    component = replace(sample_circuit.components[0], orientation=Orientation(angle))
    circuit = replace(
        sample_circuit,
        components=(component, *sample_circuit.components[1:]),
    )
    component_features = (
        CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB)
        .convert(circuit)["component"]
        .x[0, 11:13]
    )

    torch.testing.assert_close(
        component_features,
        torch.tensor(expected),
        atol=1e-6,
        rtol=0.0,
    )


def test_convert_empty_circuit_has_valid_empty_stores() -> None:
    """Convert an empty circuit without creating invalid edge tensors."""
    graph = CircuitHeteroDataConverter(COMPONENTS_MODEL_VOCAB).convert(
        Circuit(name="empty", components=(), nets=())
    )

    assert graph["component"].num_nodes == 0
    assert graph["net"].num_nodes == 0
    assert graph["component", "connects_to", "net"].edge_index.shape == (2, 0)
    assert graph["net", "connected_by", "component"].edge_index.shape == (2, 0)
    assert graph["component", "near", "component"].edge_index.shape == (2, 0)
