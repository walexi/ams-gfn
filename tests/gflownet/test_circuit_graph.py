"""The env's link to the data pipeline: ``types.Circuit`` and the policy's GNN.

The env keeps a ``Circuit`` (``ams_gfn.data.types``), returns it updated with
the placement (``to_circuit``) and gives the policy the circuit as a PyG graph
(``circuit_graph``), which ``CircuitGraphEncoder`` encodes.
"""

import pytest
import torch

pytest.importorskip("gflownet")

from omegaconf import OmegaConf

from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import CircuitStage, DeviceType, Orientation, TerminalType
from ams_gfn.data.types import Circuit, Component, Net, PinConnection
from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.policy import PlacementPolicy


def place(env: PlacementEnv, component: int, x: int, y: int, o: int = 0) -> None:
    """Choose, position and orient one component."""
    for action in [(0, component, 0), (1, x, y), (2, component, o)]:
        _, _, ok = env.step(action)
        assert ok


def small_circuit() -> Circuit:
    """A parsed-looking 3-transistor circuit with a supply net."""

    def fet(name: str, device_type: DeviceType, model: str, terms: dict) -> Component:
        return Component(
            name=name,
            device_type=device_type,
            model=model,
            terminals=terms,
            width=1.0,
            length=0.15,
            nf=2.0,
            m=1.0,
            value=0.0,
            bw=0.4,
            bh=0.2,
        )

    m1 = fet("M1", DeviceType.NFET, "nfet_01v8", {"D": "out", "G": "in", "S": "vss"})
    m2 = fet("M2", DeviceType.PFET, "pfet_01v8", {"D": "out", "G": "in", "S": "vdd"})
    m3 = fet("M3", DeviceType.NFET, "nfet_01v8", {"D": "vss", "G": "out", "S": "vss"})
    nets = {name: Net(name) for name in ("out", "in", "vss", "vdd")}
    pins = tuple(
        PinConnection(pin=nets[net], component=comp, terminal=TerminalType[term])
        for comp in (m1, m2, m3)
        for term, net in comp.terminals.items()
    )
    return Circuit("inv", (m1, m2, m3), tuple(nets.values()), pins)


def policy_for(env: PlacementEnv) -> PlacementPolicy:
    """A small placement policy for ``env``."""
    cfg = OmegaConf.create({"type": "placement", "n_hid": 16, "conv_channels": 4})
    return PlacementPolicy(cfg, env, "cpu", 32)


def test_to_circuit_writes_the_placement(make_env):
    """Placed components get centre, orientation and size; unplaced stay None."""
    env = make_env(height=10, width=10, cell_um=1.0)
    place(env, 0, 2, 3, o=1)  # M1, 3 x 2 cells, orientation MY
    circuit = env.to_circuit()
    assert isinstance(circuit, Circuit)
    assert circuit.stage == CircuitStage.PLACEMENT
    m1, m2 = circuit.components[:2]
    # Centre (3.5, 4) in cells, relative to the grid centre (5, 5), y up.
    assert (m1.x, m1.y) == (-1.5, 1.0)
    assert (m1.bw, m1.bh) == (3.0, 2.0)
    assert m1.orientation == Orientation(180, x_reflection=True)
    assert m2.x is None and m2.orientation is None
    # The pin connections point at the updated components.
    assert any(p.component is m1 for p in circuit.pin_connections)


def test_to_circuit_converts_with_the_data_pipeline(make_env):
    """The updated circuit goes through the data pipeline's converter."""
    env = make_env(height=12, width=12)
    state, _ = env.trajectory_random()
    circuit = env.to_circuit(state)
    graph = CircuitHeteroDataConverter({}).convert(circuit)
    assert graph["component"].num_nodes == env.n_components


def test_circuit_graph_matches_the_netlist(make_env):
    """One node per component and net, one pin edge per (component, net)."""
    env = make_env()
    graph = env.circuit_graph()
    assert graph["component"].num_nodes == env.n_components
    assert graph["net"].num_nodes == len(env.circuit.nets)
    n_pins = sum(len(set(net.components)) for net in env.circuit.nets)
    assert graph["component", "connects_to", "net"].edge_index.shape == (2, n_pins)


def test_from_circuit_keeps_the_parsed_circuit():
    """from_circuit uses the real circuit (types, models, supply nets) for the GNN."""
    vocab = {"nfet_01v8": 1, "pfet_01v8": 2}
    env = PlacementEnv.from_circuit(
        small_circuit(),
        cell_um=0.1,
        height=8,
        width=8,
        components_model_vocab=vocab,
    )
    # Supplies are not placement nets, but they stay in the circuit graph.
    assert [net.name for net in env.circuit.nets] == ["out", "in"]
    graph = env.circuit_graph()
    assert graph["net"].num_nodes == 4
    assert graph["component"].model.tolist() == [1, 2, 1]
    assert env.num_component_models == 3

    policy = policy_for(env)
    logits = policy(env.states2policy([env.state]))
    assert logits.shape == (1, env.action_space_dim)


def test_circuit_must_match_components(make_env):
    """A circuit with other components than the env is rejected."""
    with pytest.raises(ValueError, match="must match"):
        make_env(circuit=small_circuit())


def test_graph_encoder_batches_like_single_states(make_env):
    """Encoding states together gives the same as encoding them one by one."""
    env = make_env(height=10, width=10)
    encoder = policy_for(env).model.encoder
    states = [list(env.state)]
    place(env, 0, 0, 0)
    states.append(list(env.state))
    place(env, 1, 5, 5, o=2)
    states.append(list(env.state))

    x = env.states2policy(states)
    together = encoder(x)
    for b in range(len(states)):
        alone = encoder(x[b : b + 1])
        assert torch.allclose(together["h"][b], alone["h"][0], atol=1e-5)
        assert torch.allclose(together["z"][b], alone["z"][0], atol=1e-5)
    # The placement changes the graph embedding.
    assert not torch.allclose(together["z"][0], together["z"][2])


def test_circuit_graph_rebuilds_missing_pin_connections():
    """Pin connections come from the netlist terminals, even if the parse lost some."""
    circuit = small_circuit()
    lossy = Circuit(circuit.name, circuit.components, circuit.nets, ())
    env = PlacementEnv.from_circuit(lossy, cell_um=0.1, height=8, width=8)
    edges = env.circuit_graph()["component", "connects_to", "net"]
    assert edges.edge_index.shape == (2, 9)  # 3 transistors x (D, G, S)
    assert set(edges.terminal_id.tolist()) == {
        TerminalType.D,
        TerminalType.G,
        TerminalType.S,
    }
