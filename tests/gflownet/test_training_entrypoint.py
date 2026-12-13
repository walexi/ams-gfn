"""Smoke tests for the standalone GFlowNet trainer against the native agent."""

import importlib.util
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("gflownet")

from gflownet.gflownet import GFlowNetAgent
from gflownet.losses.trajectorybalance import TrajectoryBalance

from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.policy import PlacementPolicy
from ams_gfn.gflownet.proxy import HPWLProxy

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "train_gflownet.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "ams_gfn_train_gflownet", _SCRIPT_PATH
)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
train_gflownet = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(train_gflownet)


def test_wandb_bridge_combines_metric_groups_per_step() -> None:
    """Write one complete W&B history row per GFlowNet iteration."""
    calls = []

    class FakeRun:
        def log(self, metrics, step=None):
            calls.append((metrics, step))

    bridge = train_gflownet._WandbRunBridge(FakeRun())
    bridge.log({"train/loss": 1.0}, step=4)
    bridge.log({"train/reward": 0.5}, step=4)

    assert calls == []
    bridge.log({"train/loss": 0.8}, step=5)
    assert calls == [
        ({"train/loss": 1.0, "train/reward": 0.5}, 4),
    ]

    bridge.flush()
    assert calls[-1] == ({"train/loss": 0.8}, 5)


def test_native_gflownet_agent_trains_and_saves_checkpoint(tmp_path: Path) -> None:
    """Run one CPU TB update and persist the native GFlowNet checkpoint."""
    components = [
        {"name": "A", "width": 1, "height": 1},
        {"name": "B", "width": 1, "height": 1},
    ]
    nets = [(0, 1)]
    env_maker = partial(
        PlacementEnv, components=components, nets=nets, height=4, width=4
    )
    env = env_maker()
    policy_config = OmegaConf.create(
        {
            "type": "placement",
            "n_hid": 16,
            "conv_channels": 4,
            "n_graph_layers": 1,
        }
    )
    forward_policy = PlacementPolicy(policy_config, env, "cpu", 32)
    backward_policy = PlacementPolicy(None, env, "cpu", 32)
    proxy = HPWLProxy(
        device="cpu",
        float_precision=32,
        reward_function="exponential",
        reward_function_kwargs={"beta": -1.0, "alpha": 1.0},
    )
    loss = TrajectoryBalance(
        forward_policy=forward_policy,
        backward_policy=backward_policy,
        device="cpu",
        float_precision=32,
    )
    optimizer = OmegaConf.create(
        {
            "method": "adam",
            "lr": 1e-3,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "lr_z_mult": 10.0,
            "z_dim": 1,
            "lr_decay_period": 10,
            "lr_decay_gamma": 0.9,
            "train_to_sample_ratio": 1.0,
            "clip_grad_norm": 10.0,
            "bootstrap_tau": 0.0,
            "n_train_steps": 1,
            "batch_size": {
                "forward": 2,
                "backward_dataset": 0,
                "backward_replay_reward": 0,
                "backward_replay_loss": 0,
            },
        }
    )
    gfn_logger = train_gflownet._SharedRunGFlowNetLogger(
        config=OmegaConf.create({}),
        output_dir=tmp_path,
        wandb_logger=None,
    )
    agent = GFlowNetAgent(
        env_maker=env_maker,
        proxy=proxy,
        seed=7,
        device="cpu",
        float_precision=32,
        loss=loss,
        optimizer=optimizer,
        buffers={},
        forward_policy=forward_policy,
        backward_policy=backward_policy,
        mask_invalid_actions=True,
        temperature_logits=1.0,
        random_action_prob=0.1,
        logger=gfn_logger,
        evaluator=train_gflownet._TrainingEvaluator(checkpoint_period=0),
    )

    agent.train()

    checkpoint = tmp_path / "checkpoints" / "final.ckpt"
    assert checkpoint.is_file()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["forward"] is not None


def test_stages_dataset_inputs_and_generates_osiris_baseline(
    tmp_path: Path, monkeypatch
) -> None:
    """Prepare SPICE/constants and invoke OSIRIS baseline generation."""
    netlist_dir = tmp_path / "dataset" / "netlists" / "miller_ota"
    layout_dir = tmp_path / "dataset" / "data" / "layouts" / "miller_ota"
    netlist_dir.mkdir(parents=True)
    layout_dir.mkdir(parents=True)
    spice_path = netlist_dir / "miller_ota_1001.sp"
    const_path = netlist_dir / "miller_ota.const.json"
    gds_path = layout_dir / "MILLER_OTA_1001_0.gds"
    for path in (spice_path, const_path, gds_path):
        path.write_text(path.name, encoding="utf-8")
    cfg = OmegaConf.create(
        {
            "data": {"circuit_family": "miller_ota"},
            "gflownet": {"output_dir": str(tmp_path / "run")},
            "proxy": {
                "router": {
                    "osiris_root": str(tmp_path / "osiris"),
                    "pdk_dir": str(tmp_path / "pdk"),
                    "tools_bin_dir": str(tmp_path / "tools"),
                    "schematic2layout": str(tmp_path / "schematic2layout"),
                    "timeout_seconds": 10,
                }
            },
        }
    )
    for directory in (tmp_path / "osiris", tmp_path / "pdk", tmp_path / "tools"):
        directory.mkdir()
    executable = tmp_path / "schematic2layout"
    executable.touch()
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        (Path(command[1]) / "MILLER_OTA_1001_0.gds").touch()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(train_gflownet.subprocess, "run", fake_run)

    template_dir, baseline_gds = train_gflownet._stage_osiris_template(cfg, spice_path)

    assert baseline_gds == "MILLER_OTA_1001_0.gds"
    assert (template_dir / spice_path.name).read_text() == spice_path.name
    assert (template_dir / "miller_ota_1001.const.json").read_text() == (
        "miller_ota.const.json"
    )
    assert commands[0][0] == str(executable)
    assert commands[0][-2:] == ["-w", str(template_dir)]
    assert (template_dir / baseline_gds).is_file()
