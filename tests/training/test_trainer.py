"""Tests for trainer setup, optimization, logging, and checkpoint behavior."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock

import torch
from lightning.pytorch.loggers import WandbLogger
from torch import nn
from torchmetrics import MeanAbsoluteError, MetricCollection

from ams_gfn.training import trainer as trainer_module
from ams_gfn.training.trainer import Trainer


def test_initialization_configures_fabric_and_metric_prefixes(
    monkeypatch,
) -> None:
    """Initialize Fabric with the supplied logger and separate metric prefixes."""
    metric_collection = MetricCollection({"mae": MeanAbsoluteError()})
    fabric_args = []
    wandb_run_mock = Mock(spec=WandbLogger)
    wandb_run = cast(WandbLogger, wandb_run_mock)

    class FakeFabric:
        def __init__(self, **kwargs):
            fabric_args.append(kwargs)

    monkeypatch.setattr(trainer_module.L, "Fabric", FakeFabric)
    monkeypatch.setattr(
        trainer_module,
        "instantiate",
        lambda config: metric_collection,
    )
    hparams = {
        "accelerator": "cpu",
        "strategy": "auto",
        "devices": 1,
        "metrics": {"_target_": "torchmetrics.MetricCollection"},
    }

    trainer = Trainer(hparams=hparams, wandb_run=wandb_run)

    assert fabric_args == [
        {
            "accelerator": "cpu",
            "strategy": "auto",
            "devices": 1,
            "loggers": wandb_run,
        }
    ]
    assert trainer.train_metric.prefix == "train_"
    assert trainer.valid_metric.prefix == "valid_"
    assert trainer.test_metric.prefix == "test_"
    wandb_run_mock.log_hyperparams.assert_called_once_with(hparams)


def test_configure_optimizers_builds_optimizer_and_scheduler(monkeypatch) -> None:
    """Instantiate optimizer and scheduler, passing the optimizer to the latter."""
    optimizer_config = {"_target_": "test.Optimizer"}
    scheduler_config = {"_target_": "test.Scheduler"}
    optimizer = object()
    scheduler = object()
    model_parameters = object()
    calls = []

    def fake_instantiate(config, *args, **kwargs):
        calls.append((config, args, kwargs))
        return optimizer if config is optimizer_config else scheduler

    monkeypatch.setattr(trainer_module, "instantiate", fake_instantiate)
    trainer = object.__new__(Trainer)
    trainer.hparams = {
        "optimizer": optimizer_config,
        "scheduler": scheduler_config,
    }

    result = trainer._configure_optimizers(model_parameters)

    assert result == {"optim": optimizer, "scheduler": scheduler}
    assert calls == [
        (optimizer_config, (), {"params": model_parameters}),
        (scheduler_config, (optimizer,), {}),
    ]


def test_train_step_backpropagates_updates_metric_and_logs(monkeypatch) -> None:
    """Compute a training loss, update metrics, and send the detached loss to logging."""
    metric_updates = []
    logged = []
    backward_calls = []

    class FakeMetric:
        def update(self, predictions, targets):
            metric_updates.append((predictions.detach().clone(), targets.clone()))

    class FakeFabric:
        def backward(self, loss):
            backward_calls.append(loss.item())
            loss.backward()

    class Batch:
        x = torch.tensor([[2.0]])
        y = torch.tensor([[0.0]])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0]]))

        def forward(self, batch):
            return batch.x @ self.weight

    monkeypatch.setattr(
        trainer_module,
        "log_wandb_metrics",
        lambda target, metrics, step=None: logged.append((target, metrics, step)),
    )
    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.loss_fn = nn.MSELoss()
    trainer.train_metric = cast(MetricCollection, FakeMetric())
    trainer.global_step = 7
    trainer._current_train_return = {}
    model = Model()
    trainer.__dict__["model"] = model

    loss = trainer.train_step(model, Batch(), batch_idx=0)

    assert loss.item() == 4.0
    assert backward_calls == [4.0]
    assert metric_updates[0][0].tolist() == [[2.0]]
    assert metric_updates[0][1].tolist() == [[0.0]]
    assert model.weight.grad is not None
    assert logged[0][0] is trainer.fabric
    assert logged[0][1]["train/loss"].item() == 4.0
    assert logged[0][2] == 7
    assert isinstance(trainer._current_train_return, torch.Tensor)
    assert not trainer._current_train_return.requires_grad


def test_format_wandb_prefixes_metric_names() -> None:
    """Prefix metric keys with their training phase."""
    trainer = object.__new__(Trainer)

    assert trainer._format_wandb({"mae": 0.25, "rmse": 0.5}, "valid") == {
        "valid/mae": 0.25,
        "valid/rmse": 0.5,
    }


def test_save_and_load_round_trip_checkpoint(tmp_path: Path) -> None:
    """Persist model state and trainer counters, then restore them from disk."""
    trainer = object.__new__(Trainer)
    trainer.fabric = trainer_module.L.Fabric(accelerator="cpu")
    trainer.hparams = {"checkpoint_dir": str(tmp_path)}
    trainer.global_step = 12
    trainer.current_epoch = 3

    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.5, -2.0]]))
        model.bias.copy_(torch.tensor([0.75]))

    trainer.save({"model": model})

    checkpoint_path = tmp_path / "epoch-0003.ckpt"
    assert checkpoint_path.is_file()

    restored_model = nn.Linear(2, 1)
    restored_state = {"model": restored_model}
    trainer.global_step = 0
    trainer.current_epoch = 0
    trainer.load(restored_state, str(checkpoint_path))

    assert torch.equal(restored_model.weight, model.weight)
    assert torch.equal(restored_model.bias, model.bias)
    assert trainer.global_step == 12
    assert trainer.current_epoch == 3
