"""End-of-trajectory outputs and circuit import for issue #5."""

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("gflownet")

from omegaconf import OmegaConf

from ams_gfn.data.enum import OrientationType
from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.policy import PlacementPolicy
from ams_gfn.gflownet.proxy import OsirisSurrogateProxy
from ams_gfn.gflownet.spec import CircuitSpec, NetSpec


def complete_state(env: PlacementEnv) -> list[int]:
    """Run a random trajectory and return its complete final state."""
    state, _ = env.trajectory_random()
    assert env.is_complete(state)
    return state


def test_placement_by_component(make_env):
    """placement_by_component maps component names to (x, y, OrientationType)."""
    env = make_env()
    for action in [(0, 0, 0), (1, 2, 3), (2, 0, 1)]:
        env.step(action)
    # Orientation index 1 is the second default orientation, MY.
    assert env.placement_by_component() == {"M1": (2, 3, OrientationType.MY)}
    placed = env.to_placement_dict()["components"][0]
    assert placed["orientation"] == "MY"
    assert placed["target_x_um"] == pytest.approx(-0.15)
    assert placed["target_y_um"] == pytest.approx(0.1)


def test_orientations_accept_names_ints_and_enums(make_env):
    """Orientations can be given as names, ints or OrientationType."""
    env = make_env(orientations=["r0", 6, OrientationType.MX])
    assert env.orientations == (
        OrientationType.R0,
        OrientationType.MY,
        OrientationType.MX,
    )
    assert env.n_orientations == 3


def test_circuit_graph_is_json_and_reflects_placement(make_env):
    """to_circuit_graph is JSON-serialisable and shows the placement."""
    env = make_env(height=12, width=12)
    state = complete_state(env)
    graph = env.to_circuit_graph(state)
    json.dumps(graph)  #
    assert [d["name"] for d in graph["components"]] == [f"M{i}" for i in range(1, 9)]
    assert all(d["placed"] for d in graph["components"])
    assert graph["nets"][0] == {"name": "net0", "components": ["M1", "M2", "M5"]}

    empty = env.to_circuit_graph(env.source)
    assert not any(d["placed"] for d in empty["components"])
    assert "x_um" not in empty["components"][0]


def test_exports_accept_decoded_proxy_rows(make_env):
    """Exports give the same result from a state or a decoded proxy row."""
    env = make_env(height=12, width=12)
    state = complete_state(env)
    row = env.states2proxy([state])[0].flatten().tolist()
    placements = env.decode_placements(row)
    assert env.to_placement_dict(placements=placements) == env.to_placement_dict(state)


def component(name, terminals, bw=1.0, bh=0.5):
    """Fake Component with only the fields CircuitSpec.from_circuit reads."""
    return SimpleNamespace(name=name, terminals=terminals, bw=bw, bh=bh)


def test_from_circuit_builds_nets_from_terminals():
    """from_circuit builds signal nets from terminals and drops supplies."""
    circuit = SimpleNamespace(
        name="ota",
        components=[
            component("M1", {"D": "n1", "G": "vinn", "S": "tail", "B": "VSS"}),
            component("M2", {"D": "n2", "G": "vinp", "S": "tail", "B": "VSS"}),
            component("M3", {"D": "n1", "G": "n1", "S": "vdd", "B": "vdd"}),
            component("M5", {"D": "tail", "G": "ibias", "S": "vss", "B": "vss"}),
        ],
    )
    spec = CircuitSpec.from_circuit(circuit, cell_um=0.25)
    # Supplies dropped (case-insensitive), single-component nets dropped,
    # first-appearance order, each component listed once per net.
    assert spec.nets == (NetSpec("n1", (0, 2)), NetSpec("tail", (0, 1, 3)))
    assert spec.components[0].width == 4 and spec.components[0].height == 2

    env = PlacementEnv(**spec.env_kwargs(), height=10, width=10)
    assert env.to_circuit_graph()["nets"][1] == {
        "name": "tail",
        "components": ["M1", "M2", "M5"],
    }


def test_from_circuit_requires_sizes():
    """Components without a layout size need default_size_um."""
    circuit = SimpleNamespace(
        name="spice_only",
        components=[component("M1", {"D": "a"}, bw=0.0, bh=0.0)],
    )
    with pytest.raises(ValueError, match="no layout size"):
        CircuitSpec.from_circuit(circuit, cell_um=0.1)
    spec = CircuitSpec.from_circuit(circuit, cell_um=0.1, default_size_um=(0.3, 0.2))
    assert (spec.components[0].width, spec.components[0].height) == (3, 2)


def test_circuit_spec_validates_nets():
    """Nets with unknown component indices are rejected; plain lists get names."""
    comps = [
        {"name": "A", "width": 1, "height": 1},
        {"name": "B", "width": 1, "height": 1},
    ]
    with pytest.raises(ValueError):
        CircuitSpec.build("c", comps, [(0, 3)])
    with pytest.raises(ValueError):
        CircuitSpec.build("c", comps, [{"name": "x", "components": [0, 5]}])
    spec = CircuitSpec.build(
        "c", comps, [(0, 1), {"name": "vin", "components": [1, 0]}]
    )
    assert spec.nets == (NetSpec("net0", (0, 1)), NetSpec("vin", (1, 0)))


class FakeRouter:
    """Unroutable when component M1 sits in column 0; records what it received."""

    def __init__(self):
        """Start with no recorded placements."""
        self.payloads = []

    def route(self, placement):
        """Record the placement; unroutable if M1 is in column 0."""
        self.payloads.append(placement)
        m1 = next(d for d in placement["components"] if d["name"] == "M1")
        return None if m1["x_um"] == 0 else {"routed": placement["circuit"]}


class FakeScorer:
    """Gives every routed layout log10 PEX values -3, -2, -1 (mean -2)."""

    def score(self, layouts):
        """Return one row of 3 band values per layout."""
        return torch.tensor([[-3.0, -2.0, -1.0]]).repeat(len(layouts), 1)


def make_proxy(env, export="placement"):
    """Build an OsirisSurrogateProxy with the fake router and scorer."""
    proxy = OsirisSurrogateProxy(
        router=FakeRouter(),
        scorer=FakeScorer(),
        export=export,
        unroutable_energy=10.0,
        device="cpu",
        float_precision=32,
        reward_function="exponential",
        reward_function_kwargs={"beta": -1.0, "alpha": 1.0},
    )
    proxy.setup(env)
    return proxy


def place_all(env, xs):
    """Place component d at (xs[d], 0) for every component; return the state."""
    for d, x in enumerate(xs):
        for action in [(0, d, 0), (1, x, 0), (2, d, 0)]:
            assert env.step(action)[2]
    return list(env.state)


@pytest.mark.parametrize("export", ["placement", "circuit_graph"])
def test_osiris_surrogate_proxy(make_env, export):
    """Routable -> scorer energy; unroutable or dead end -> unroutable_energy."""
    components = [{"name": f"M{i}", "width": 2, "height": 1} for i in (1, 2)]
    env = make_env(components=components, nets=[(0, 1)], height=4, width=8)
    routable = place_all(env, [2, 5])
    env.reset()
    unroutable = place_all(env, [0, 5])
    env.reset()
    dead_end = env.source  # nothing placed

    proxy = make_proxy(env, export)
    energy = proxy(env.states2proxy([routable, unroutable, dead_end]))
    # Routable: mean of the 3 bands; unroutable and dead end: unroutable_energy.
    assert energy.tolist() == pytest.approx([-2.0, 10.0, 10.0])
    # The dead end is never sent to the router.
    assert len(proxy.router.payloads) == 2
    assert ("nets" in proxy.router.payloads[0]) == (export == "circuit_graph")


def test_osiris_surrogate_proxy_rejects_unknown_export(make_env):
    """An unknown export format raises ValueError."""
    with pytest.raises(ValueError):
        make_proxy(make_env(), export="gds")


def test_uniform_component_model(make_env):
    """component_model=uniform gives all component logits 0."""
    env = make_env(fixed_order=False)
    cfg = OmegaConf.create(
        {
            "type": "placement",
            "n_hid": 16,
            "conv_channels": 4,
            "component_model": "uniform",
        }
    )
    policy = PlacementPolicy(cfg, env, "cpu", 32)
    logits = policy(env.states2policy([env.state]))
    assert torch.all(logits[0, : env.n_components] == 0)
