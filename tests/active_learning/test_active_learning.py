"""The active learning code on the committed miller_ota_422 baseline."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ams_gfn.active_learning.loop import gfeat, layouts, make_env, rand_states
from ams_gfn.active_learning.simulator import OsirisSimulator
from ams_gfn.active_learning.spice import pex, read_out

INPUTS = (
    Path(__file__).resolve().parents[2]
    / "experiments/active_learning_tile_moves/inputs"
)


@pytest.fixture
def sim(tmp_path: Path) -> OsirisSimulator:
    """Simulator on the baseline, without OSIRIS, the PDK or a cache."""
    return OsirisSimulator(
        inputs_dir=INPUTS,
        osiris_root=tmp_path / "osiris",
        pdk_root=tmp_path / "pdk",
        cache_path=tmp_path / "cache.jsonl",
        runs_dir=tmp_path / "runs",
    )


def test_pex_is_zero_without_parasitics_and_has_three_bands() -> None:
    """Same response before and after layout: no PEX; one score per band."""
    _, pre = read_out(INPUTS / "simout_pre.out")
    _, post = read_out(INPUTS / "simout_post.out")
    assert pex(pre, pre) == [0.0, 0.0, 0.0]
    scores = pex(pre, post)
    assert len(scores) == 3 and all(s > 0 for s in scores)


def test_simulator_reads_the_baseline(sim: OsirisSimulator) -> None:
    """The 11 components and the baseline PEX come from the committed run."""
    assert sim.n == 11 and len(sim.tiles) == 11
    assert sim.wh.shape == sim.p0.shape == sim.s0.shape == (11, 2)
    assert (sim.wh > 0).all()
    assert np.isfinite(sim.base).all() and sim.base.shape == (3,)


def test_cached_layouts_are_not_simulated_again(
    sim: OsirisSimulator, tmp_path: Path
) -> None:
    """A cached layout is returned as is, without running OSIRIS."""
    k = sim.key(sim.p0, sim.s0)
    r = {"k": list(k), "routed": True, "lvs": True, "pex": sim.base.tolist()}
    saved = tmp_path / "saved.jsonl"
    saved.write_text(json.dumps(r) + "\n")
    again = OsirisSimulator(
        INPUTS, tmp_path, tmp_path, tmp_path / "c.jsonl", tmp_path / "runs", [saved]
    )
    # Not in the cache, this would try to run OSIRIS from tmp_path and fail.
    assert again.simulate([k], workers=1) == [r]
    assert again.delta(r) == pytest.approx(0.0)
    assert again.delta({**r, "lvs": False}) is None


def test_random_moves_are_valid_layouts(sim: OsirisSimulator) -> None:
    """Random moves never overlap; the baseline has no displacement."""
    env = make_env(sim, radius=4)
    states = rand_states(env, 5, np.random.default_rng(0))
    pos, rel, ks = layouts(sim, env, states)
    assert pos.shape == rel.shape == (5, 11, 2)
    for p in pos:
        lo, hi = p, p + sim.wh
        overlap = (lo[:, None] < hi[None]) & (lo[None] < hi[:, None])
        assert not (overlap.all(-1) & ~torch.eye(11, dtype=torch.bool)).any()
    # The baseline has no displacement and keeps its mirroring.
    base_pos, base_rel, _ = layouts(sim, env, [env.source])
    assert torch.equal(base_pos[0], sim.p0)
    x = gfeat(sim, base_pos, base_rel)
    assert torch.allclose(x[:, :22], torch.zeros(1, 22))
    assert sim.key(base_pos[0], base_rel[0] * sim.s0) == sim.key(sim.p0, sim.s0)
    assert len(set(ks)) == len(ks)
