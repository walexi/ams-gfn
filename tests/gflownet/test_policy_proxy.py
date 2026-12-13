"""Tests for the placement policy and the HPWL proxy."""

import pytest
import torch

pytest.importorskip("gflownet")

from omegaconf import OmegaConf

from ams_gfn.gflownet.policy import PlacementPolicy
from ams_gfn.gflownet.proxy import HPWLProxy
from ams_gfn.models.pex_gnn import PEXGNN


@pytest.fixture
def policy_config():
    """A small placement policy config."""
    return OmegaConf.create(
        {"type": "placement", "n_hid": 32, "conv_channels": 8, "n_graph_layers": 1}
    )


@pytest.mark.parametrize("fixed_order", [True, False])
def test_policy_logprobs_are_finite_along_trajectories(
    make_env, policy_config, fixed_order
):
    """Log-probs stay finite and differentiable along a sampled trajectory."""
    torch.manual_seed(0)
    env = make_env(fixed_order=fixed_order)
    policy = PlacementPolicy(policy_config, env, "cpu", 32)
    assert policy.is_model

    while not env.done:
        x = env.states2policy([env.state])
        logits = policy(x)
        assert logits.shape == (1, env.action_space_dim)
        mask = torch.tensor([env.get_mask_invalid_actions_forward()])
        action = env.sample_actions_batch(logits.detach(), mask)[0]
        logp = env.get_logprobs(logits, [action], mask)
        assert torch.isfinite(logp).all()
        logp.sum().backward()
        env.step(action)


def test_backward_policy_falls_back_to_uniform(make_env):
    """No config gives the library's uniform policy (used as backward)."""
    env = make_env()
    policy = PlacementPolicy(None, env, "cpu", 32)
    assert policy.type == "uniform" and not policy.is_model


def test_policy_initializes_shared_encoders_from_pexgnn(make_env, tmp_path):
    """Copy compatible PEXGNN graph weights into the placement state encoder."""
    env = make_env()
    surrogate = PEXGNN(
        env.num_component_models,
        hidden_dim=32,
        num_layers=1,
        dropout=0.0,
    )
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save({"model": surrogate.state_dict()}, checkpoint)
    config = OmegaConf.create(
        {
            "type": "placement",
            "n_hid": 32,
            "conv_channels": 8,
            "n_graph_layers": 1,
            "surrogate_checkpoint": str(checkpoint),
        }
    )

    policy = PlacementPolicy(config, env, "cpu", 32)

    torch.testing.assert_close(
        policy.model.encoder.graph.component_encoder.weight,
        surrogate.component_encoder.weight,
    )
    torch.testing.assert_close(
        policy.model.encoder.graph.edge_encoder.weight,
        surrogate.pin_edge_encoder.weight,
    )
    surrogate_state = surrogate.state_dict()
    graph_state = policy.model.encoder.graph.state_dict()
    conv_key = next(
        key
        for key in surrogate_state
        if key.startswith("convs.0.convs.") and "near" not in key
    )
    torch.testing.assert_close(graph_state[conv_key], surrogate_state[conv_key])


def test_hpwl_proxy(make_env):
    """HPWL energy is in [0, 1) when complete; each unplaced component adds 1."""
    env = make_env(height=12, width=12)
    proxy = HPWLProxy(
        device="cpu",
        float_precision=32,
        reward_function="exponential",
        reward_function_kwargs={"beta": -10.0, "alpha": 1.0},
    )
    proxy.setup(env)

    complete, _ = env.trajectory_random()
    empty = env.source
    energy = proxy(env.states2proxy([complete, empty]))
    assert 0 <= energy[0] < 1  # normalised HPWL
    assert energy[1] == pytest.approx(8.0)  # 8 unplaced components x penalty 1.0
    rewards = proxy.rewards(env.states2proxy([complete, empty]))
    assert rewards[0] > rewards[1]
