"""Tests for PlacementEnv: masks, steps, parents, EOS and policy inputs."""

import math

import pytest

pytest.importorskip("gflownet")

from ams_gfn.gflownet.env import PlacementEnv, Stage


def place(env: PlacementEnv, component: int, x: int, y: int, o: int) -> None:
    """Run one full macro-step on ``env`` and check every sub-step is valid."""
    for action in [(0, component, 0), (1, x, y), (2, component, o)]:
        _, _, valid = env.step(action)
        assert valid, action


def valid(env: PlacementEnv) -> set:
    """Return the env's currently valid actions as a set."""
    return set(env.get_valid_actions())


def test_source(make_env):
    """The source state is empty: nothing placed, no parents."""
    env = make_env()
    assert env.state[0] == Stage.COMPONENT
    assert not env.placed_mask().any()
    assert not env.occupancy().any()
    assert env.get_parents() == ([], [])


def test_fixed_order_allows_only_next_component(make_env):
    """With a fixed order, only the next component in the order can be chosen."""
    env = make_env(fixed_order=True)
    assert valid(env) == {(0, 0, 0)}
    place(env, 0, 0, 0, 0)
    assert valid(env) == {(0, 1, 0)}


def test_learned_order_allows_any_unplaced_component(make_env):
    """With a learned order, any unplaced component can be chosen."""
    env = make_env(fixed_order=False)
    place(env, 3, 0, 0, 0)
    assert valid(env) == {(0, d, 0) for d in range(8) if d != 3}


def test_position_mask_respects_boundary_and_rotation(make_env):
    """Positions keep the component inside the grid, per orientation."""
    env = make_env(orientations=("R0", "R90"))  # R90 swaps width and height
    env.step((0, 0, 0))  # component 0 is 3 wide x 2 tall
    positions = {(a[1], a[2]) for a in valid(env)}
    # Unrotated fits up to x=7, y=8; rotated (2 x 3) up to x=8, y=7.
    assert (7, 8) in positions and (8, 7) in positions
    assert (8, 8) not in positions
    assert (0, 9) not in positions and (9, 0) not in positions
    env.step((1, 7, 8))
    assert valid(env) == {(2, 0, 0)}  # only the unrotated footprint fits there


def test_spacing(make_env):
    """With spacing=1, a component cannot touch an already placed one."""
    env = make_env(spacing=1)
    place(env, 0, 0, 0, 0)  # covers x 0..2, y 0..1
    env.step((0, 1, 0))
    positions = {(a[1], a[2]) for a in valid(env)}
    assert (3, 0) not in positions  # touching
    assert (4, 0) in positions  # one free column
    assert (0, 2) not in positions
    assert (0, 3) in positions


def test_invalid_action_is_rejected(make_env):
    """An invalid action is refused and leaves the state unchanged."""
    env = make_env()
    state = list(env.state)
    _, _, ok = env.step((0, 5, 0))  # fixed order: only component 0
    assert not ok
    assert env.state == state


def test_full_trajectory_and_eos(make_env):
    # 20x20 is large enough that 8 components of 3x2 (spacing 1) always fit,
    # whatever the random placement.
    """A random trajectory places every component without overlap, then EOS."""
    env = make_env(height=20, width=20, spacing=1)
    state, actions = env.trajectory_random()
    assert env.done
    assert actions[-1] == env.eos
    assert len(actions) == 3 * 8 + 1
    assert env.is_complete(state)
    assert env.occupancy(state).sum() == 8 * 3 * 2  # no overlaps
    out = env.to_placement_dict(state)
    assert [d["name"] for d in out["components"]] == [f"M{i}" for i in range(1, 9)]


def test_dead_end_allows_only_eos(make_env):
    """When no component fits anymore, EOS is the only valid action."""
    env = make_env(height=2, width=6)
    place(env, 0, 0, 0, 0)
    place(env, 1, 3, 0, 0)
    assert valid(env) == {env.eos}
    env.step(env.eos)
    assert env.done and not env.is_complete()


def test_parents(make_env):
    """Fixed order: one parent. Learned order: one parent per placed component."""
    fixed = make_env(fixed_order=True)
    place(fixed, 0, 0, 0, 0)
    place(fixed, 1, 5, 5, 1)
    _, actions = fixed.get_parents()
    assert actions == [(2, 1, 1)]  # only the last component can be un-placed

    learned = make_env(fixed_order=False)
    place(learned, 4, 0, 0, 0)
    place(learned, 2, 5, 5, 1)
    parents, actions = learned.get_parents()
    assert set(actions) == {(2, 2, 1), (2, 4, 0)}
    assert all(p[0] == Stage.ORIENTATION for p in parents)


def test_learned_order_has_t_parents(make_env):
    """A committed state with t placed components has t parents (uniform P_B = 1/t)."""
    env = make_env(fixed_order=False)
    for t, d in enumerate([0, 1, 2], start=1):
        place(env, d, 3 * d, 0, 0)
        mask = env.get_mask_invalid_actions_backward()
        assert sum(not m for m in mask) == t
    # So a full trajectory's sum of log P_B is -log N!, the TSDD's +log N! term.
    assert math.isclose(sum(math.log(t) for t in (1, 2, 3)), math.log(6))


def test_readable_round_trip(make_env):
    """state2readable and readable2state are inverses."""
    env = make_env()
    place(env, 0, 2, 3, 1)
    env.step((0, 1, 0))
    assert env.readable2state(env.state2readable()) == env.state


def test_states2policy_layout(make_env):
    """states2policy returns one row of the documented length per state."""
    env = make_env()
    H, W, N, F = env.policy_layout
    dim = env.n_grid_channels * H * W + N * F + 5
    assert env.states2policy([env.state]).shape == (1, dim)
    assert env.policy_input_dim == dim
