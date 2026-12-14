"""Tests of the placement env that starts from a baseline layout."""

import random

import numpy as np
import pytest

from ams_gfn.gflownet.baseline_moves import BaselineMovesEnv


@pytest.fixture
def env() -> BaselineMovesEnv:
    """Three tight tiles: A | B with a gap to C."""
    return BaselineMovesEnv(
        names=["A", "B", "C"],
        sizes_nm=[(20, 20), (20, 20), (20, 40)],
        baseline_nm=[(0, 0), (20, 0), (60, 0)],
        nets=[[0, 1], [1, 2]],
        radius=2,
        step_nm=(10, 10),
    )


def overlaps(env: BaselineMovesEnv, state: list[int]) -> bool:
    """Whether any two components overlap."""
    pos = env.positions_nm(state)
    for i in range(env.n_components):
        for j in range(i):
            if (pos[i] < pos[j] + env.sizes_nm[j]).all() and (
                pos[j] < pos[i] + env.sizes_nm[i]
            ).all():
                return True
    return False


def test_stop_at_once_is_the_baseline(env: BaselineMovesEnv) -> None:
    """EOS is valid from the start and leaves the baseline unchanged."""
    _, _, valid = env.step(env.eos)
    assert valid and env.done
    assert (env.positions_nm() == env.baseline_nm).all()


def test_unchanged_component_is_not_a_move(env: BaselineMovesEnv) -> None:
    """Same position and same mirroring is masked."""
    for action in [(0, 0, 0), (1, 2, 2)]:
        assert env.step(action)[2]
    assert not env.step((2, 0, 0))[2]
    assert env.step((2, 0, 1))[2]


def test_forward_and_backward_agree(env: BaselineMovesEnv) -> None:
    """Every step is one of its child's parents, and parents lead to the child."""
    rng = random.Random(0)
    several = 0
    for _ in range(200):
        env.reset()
        while not env.done:
            before = list(env.state)
            _, action, valid = env.step(rng.choice(env.get_valid_actions()))
            assert valid and not overlaps(env, env.state)
            parents, actions = env.get_parents()
            assert (before, action) in list(zip(parents, actions, strict=True))
            assert len(set(actions)) == len(actions)
            several += len(parents) > 1
        # Backwards at random: always back to the source, by valid steps.
        state, done = list(env.state), True
        while state != env.source or done:
            parents, actions = env.get_parents(state, done)
            assert parents
            for parent, action in zip(parents, actions, strict=True):
                mask = env.get_mask_invalid_actions_forward(parent, False)
                assert not mask[env.action2index(action)]
            state, done = rng.choice(parents), False
    assert several


def test_move_into_a_vacated_place_cannot_be_undone_first(
    env: BaselineMovesEnv,
) -> None:
    """If B took A's place, A's move is not undone before B's."""
    for action in [(0, 0, 0), (1, 2, 4), (2, 0, 0), (0, 1, 0), (1, 0, 2), (2, 1, 0)]:
        assert env.step(action)[2], action
    assert [a[1] for a in env.get_parents()[1]] == [1]


def test_decode_matches_positions(env: BaselineMovesEnv) -> None:
    """The proxy's input gives the same positions as the state."""
    for action in [(0, 2, 0), (1, 3, 0), (2, 2, 3)]:
        assert env.step(action)[2]
    pos, signs = env.decode(env.states2proxy([env.state]))
    assert (np.asarray(pos[0]) == env.positions_nm()).all()
    assert signs[0].tolist() == [[1, 1], [1, 1], [-1, -1]]
