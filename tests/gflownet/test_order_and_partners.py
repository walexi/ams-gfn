"""Connectivity-based placement order, net-partner map, and policy structure."""

import numpy as np
import pytest
import torch

pytest.importorskip("gflownet")

from omegaconf import OmegaConf

from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.policy import (
    ComponentModel,
    OrientationModel,
    PlacementPolicy,
    SpatialModel,
)


def place(env: PlacementEnv, component: int, x: int, y: int, o: int = 0) -> None:
    """Run one full macro-step and check every sub-step is valid."""
    for action in [(0, component, 0), (1, x, y), (2, component, o)]:
        assert env.step(action)[2], action


# order
def test_connectivity_matrix_uses_clique_weights(make_env):
    """A net of k components adds 1/(k-1) to each pair; the matrix is symmetric."""
    env = make_env(
        components=[{"name": n, "width": 1, "height": 1} for n in "ABCD"],
        nets=[(0, 1, 2), (0, 1)],
    )
    w = env.connectivity
    assert w[0, 1] == pytest.approx(0.5 + 1.0)  # 3-pin net (1/2) + 2-pin net (1)
    assert w[0, 2] == pytest.approx(0.5)
    assert w[3].sum() == 0  # D is unconnected
    assert np.allclose(w, w.T)


def test_connectivity_order_follows_net_partners(make_env):
    """Each component in the order is connected to an earlier one."""
    env = make_env(order="connectivity")
    assert sorted(env.order) == list(range(env.n_components))
    # Every component after the first is connected to an earlier one (the toy OTA's
    # signal graph is connected).
    for k, d in enumerate(env.order[1:], start=1):
        assert env.connectivity[d, env.order[:k]].sum() > 0
    # Deterministic.
    assert make_env(order="connectivity").order == env.order


def test_connectivity_order_example(make_env):
    # A chain A-B-C-D plus an isolated E. B and C have the highest degree; B
    # wins on lower index. A and C are equally linked to B, and C wins on its
    # higher degree. A and D are then tied (one link each), A wins on index.
    # The isolated E comes last.
    """The connectivity order on a small chain, including the tie-breaks."""
    env = make_env(
        components=[{"name": n, "width": 1, "height": 1} for n in "ABCDE"],
        nets=[(0, 1), (1, 2), (2, 3)],
        order="connectivity",
    )
    assert env.order == [1, 2, 0, 3, 4]


def test_fixed_order_uses_connectivity_order(make_env):
    """With a fixed order, components must be chosen in connectivity order."""
    env = make_env(order="connectivity")
    first, second = env.order[:2]
    assert set(env.get_valid_actions()) == {(0, first, 0)}
    place(env, first, 0, 0)
    assert set(env.get_valid_actions()) == {(0, second, 0)}
    place(env, second, 5, 5)
    # Only the last component in the order can be un-placed.
    _, actions = env.get_parents()
    assert actions == [(2, second, 0)]


def test_given_order(make_env):
    """order=given keeps the component list order; unknown orders raise."""
    assert make_env(order="given").order == list(range(8))
    with pytest.raises(ValueError):
        make_env(order="random")


# partner map
def test_partner_map_marks_placed_net_partners(make_env):
    """The partner map draws placed partners, weighted by connection strength."""
    components = [{"name": n, "width": 2, "height": 1} for n in "ABC"]
    # A-B share two nets, A-C one: B is A's strongest partner.
    env = make_env(
        components=components,
        nets=[(0, 1), (0, 1), (0, 2)],
        height=4,
        width=8,
        fixed_order=False,
    )
    place(env, 1, 0, 0)  # B
    place(env, 2, 4, 0)  # C
    assert not env.partner_map().any()  # no component chosen yet
    env.step((0, 0, 0))  # choose A
    grid = env.partner_map()
    assert grid[0, 0:2].tolist() == [1.0, 1.0]  # B, strongest -> 1
    assert grid[0, 4:6].tolist() == pytest.approx([0.5, 0.5])  # C, half as strong
    assert grid.sum() == pytest.approx(2 * 1.0 + 2 * 0.5)


def test_partner_map_is_a_policy_input_channel(make_env):
    """The partner map is the second grid channel of states2policy."""
    env = make_env()
    place(env, 0, 0, 0)
    env.step((0, 1, 0))  # component 1 shares net (0, 1, 4) with component 0
    H, W = env.height, env.width
    x = env.states2policy([env.state])[0]
    partners = x[H * W : 2 * H * W].reshape(H, W)
    assert torch.equal(partners, torch.as_tensor(env.partner_map()))
    assert partners[0, 0] > 0


# policy structure
def test_policy_has_the_three_issue_models(make_env):
    """The policy has component, spatial and orientation models of the right shapes."""
    env = make_env()
    cfg = OmegaConf.create({"type": "placement", "n_hid": 16, "conv_channels": 4})
    net = PlacementPolicy(cfg, env, "cpu", 32).model
    assert isinstance(net.component_model, ComponentModel)
    assert isinstance(net.spatial_model, SpatialModel)
    assert isinstance(net.orientation_model, OrientationModel)

    e = net.encoder(env.states2policy([env.state]))
    assert net.spatial_model(e["fmap"], e["z"], e["h_selected"]).shape == (
        1,
        env.height,
        env.width,
    )
    assert net.orientation_model(e["h"], e["z"], e["pos"]).shape == (
        1,
        env.n_components,
        env.n_orientations,
    )
