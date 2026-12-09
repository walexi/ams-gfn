"""Tests for trainer setup, optimization, logging, and checkpoint behavior."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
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


def test_plateau_scheduler_only_steps_with_validation_metric() -> None:
    """Wait for a validation metric before advancing ReduceLROnPlateau."""
    parameter = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)
    trainer = object.__new__(Trainer)

    trainer._scheduler_step(scheduler)
    assert scheduler.last_epoch == 0

    trainer._scheduler_step(scheduler, metric_value=0.5)
    assert scheduler.last_epoch == 1


def test_train_step_backpropagates_updates_metric_and_logs(monkeypatch) -> None:
    """Compute loss, update metrics, and log the detached training loss."""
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
        y = torch.tensor([[0.0, 0.0, 0.0]])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0, 2.0, 3.0]]))

        def forward(self, batch):
            return batch.x @ self.weight

    monkeypatch.setattr(
        trainer_module,
        "log_wandb_metrics",
        lambda target, metrics, step=None: logged.append((target, metrics, step)),
    )
    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.loss_fn = nn.MSELoss(reduction="none")
    trainer.train_metric = cast(MetricCollection, FakeMetric())
    trainer.global_step = 7
    trainer._current_train_return = {}
    model = Model()
    trainer.__dict__["model"] = model

    loss = trainer.train_step(model, Batch(), batch_idx=0)

    assert torch.isclose(loss, torch.tensor(56.0 / 3.0))
    assert len(backward_calls) == 1
    assert torch.isclose(torch.tensor(backward_calls[0]), torch.tensor(56.0 / 3.0))
    assert metric_updates[0][0].tolist() == [[2.0, 4.0, 6.0]]
    assert metric_updates[0][1].tolist() == [[0.0, 0.0, 0.0]]
    assert model.weight.grad is not None
    assert logged[0][0] is trainer.fabric
    logged_metrics = logged[0][1]
    assert torch.isclose(logged_metrics["train/loss"], loss)
    band_metrics = {
        key: value.item()
        for key, value in logged_metrics.items()
        if key != "train/loss"
    }
    assert band_metrics == {
        "train/loss_low": 4.0,
        "train/loss_mid": 16.0,
        "train/loss_high": 36.0,
    }
    assert logged[0][2] == 7
    assert isinstance(trainer._current_train_return, torch.Tensor)
    assert not trainer._current_train_return.requires_grad


def test_train_loop_accumulates_microbatches_and_flushes_partial_window(
    monkeypatch,
) -> None:
    """Accumulate two batches per step and flush the last single batch."""
    backward_losses = []
    optimizer_steps = []

    class FakeFabric:
        def backward(self, loss):
            backward_losses.append(loss.item())
            loss.backward()

    class FakeOptimizer:
        def step(self, closure):
            closure()
            optimizer_steps.append(1)

        def zero_grad(self):
            pass

    class FakeMetric:
        def update(self, predictions, targets):
            pass

    class Batch:
        x = torch.tensor([[1.0]])
        y = torch.tensor([[1.0]])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[0.0]]))

        def forward(self, batch):
            return batch.x @ self.weight

    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.hparams = {"grad_accum_steps": 2}
    trainer.global_step = 0
    trainer.current_epoch = 0
    trainer.should_stop = False
    trainer.train_metric = cast(MetricCollection, FakeMetric())
    trainer.loss_fn = nn.MSELoss(reduction="none")
    trainer._current_train_return = torch.empty(0)
    model = Model()

    monkeypatch.setattr(
        Trainer, "progbar_wrapper", lambda self, iterable, **kwargs: iterable
    )
    monkeypatch.setattr(Trainer, "_scheduler_step", lambda self, scheduler: None)
    monkeypatch.setattr(trainer_module, "log_wandb_metrics", lambda *args: None)

    trainer.train_loop(model, (FakeOptimizer(), object()), [Batch() for _ in range(5)])

    assert optimizer_steps == [1, 1, 1]
    assert trainer.global_step == 3
    assert backward_losses == [0.5, 0.5, 0.5, 0.5, 1.0]


def test_val_step_logs_per_band_loss(monkeypatch) -> None:
    """Log validation MSE separately for every PEX band."""
    logged = []

    class FakeMetric:
        def update(self, predictions, targets):
            pass

    class Batch:
        x = torch.tensor([[2.0, 4.0, 6.0]])
        y = torch.zeros((1, 3))

    class Model(nn.Module):
        def forward(self, batch):
            return batch.x

    monkeypatch.setattr(
        trainer_module,
        "log_wandb_metrics",
        lambda target, metrics, step=None: logged.append((target, metrics, step)),
    )
    trainer = object.__new__(Trainer)
    trainer.fabric = object()
    trainer.loss_fn = nn.MSELoss(reduction="none")
    trainer.valid_metric = cast(MetricCollection, FakeMetric())
    trainer.global_step = 11
    trainer._current_val_return = torch.empty(0)

    loss = trainer.val_step(Model(), Batch(), batch_idx=0)

    assert torch.isclose(loss, torch.tensor(56.0 / 3.0))
    logged_metrics = logged[0][1]
    assert torch.isclose(logged_metrics["val/loss"], loss)
    band_metrics = {
        key: value.item() for key, value in logged_metrics.items() if key != "val/loss"
    }
    assert band_metrics == {
        "val/loss_low": 4.0,
        "val/loss_mid": 16.0,
        "val/loss_high": 36.0,
    }
    assert logged[0][2] == 11
    assert torch.isclose(trainer._current_val_return, loss)


@pytest.mark.parametrize("log_model", [True, "all"])
def test_fit_uploads_best_or_all_checkpoints(
    monkeypatch, tmp_path: Path, log_model: bool | str
) -> None:
    """Upload only the best checkpoint, or each epoch plus the best checkpoint."""
    validated_epochs = []
    validation_metrics = iter([1.0, 0.9, 0.95, 1.0])
    saved_paths = []
    uploaded_artifacts = []

    class FakeFabric:
        def launch(self):
            pass

        def setup_dataloaders(self, *loaders, **kwargs):
            return loaders

        def setup(self, model, optimizer):
            return model, optimizer

        def save(self, path, state):
            saved_paths.append(path)

    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.hparams = {
        "test": False,
        "max_epochs": 8,
        "use_distributed_sampler": False,
        "validation_frequency": 1,
        "checkpoint_dir": str(tmp_path),
        "log_model": log_model,
        "early_stopping": {
            "enabled": True,
            "monitor": "val/mae",
            "mode": "min",
            "patience": 2,
            "min_delta": 0.0,
        },
    }
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.should_stop = False
    trainer.train_metric = object()
    trainer.best_early_stopping_metric = None
    trainer.early_stopping_bad_epochs = 0
    trainer.best_model_state = None
    trainer.log_model = log_model
    trainer.wandb_run = None

    monkeypatch.setattr(
        Trainer,
        "_configure_optimizers",
        lambda self, parameters: (object(), object()),
    )
    monkeypatch.setattr(Trainer, "_train_loop", lambda self, *args: None)
    monkeypatch.setattr(
        Trainer,
        "_collect_and_reset_metrics",
        lambda self, metric_collection, prefix: {},
    )

    def fake_val_loop(self, model, val_loader):
        with torch.no_grad():
            model.weight.fill_(self.current_epoch + 1.0)
        metric = next(validation_metrics)
        if self._update_early_stopping({"val/mae": metric}):
            self._capture_best_model(model)
        validated_epochs.append(self.current_epoch)
        return {"val/mae": metric}

    monkeypatch.setattr(Trainer, "_val_loop", fake_val_loop)
    monkeypatch.setattr(Trainer, "_scheduler_step", lambda self, scheduler: None)
    monkeypatch.setattr(
        Trainer,
        "save",
        lambda self, state: saved_paths.append(
            str(tmp_path / f"epoch-{self.current_epoch:04d}.ckpt")
        ),
    )
    monkeypatch.setattr(
        Trainer,
        "_log_checkpoint_artifact",
        lambda self, path, aliases: uploaded_artifacts.append(
            (Path(path).name, aliases)
        ),
    )
    monkeypatch.setattr(trainer_module, "log_wandb_metrics", lambda *args: None)
    monkeypatch.setattr(trainer_module, "rank_zero_info", lambda *args: None)

    model = nn.Linear(1, 1)
    trainer.fit(model, {"train": [], "validation": []})

    assert validated_epochs == [0, 1, 2, 3]
    assert trainer.current_epoch == 4
    assert trainer.should_stop
    assert model.weight.item() == 2.0
    expected_epochs = range(1, 5) if log_model == "all" else [4]
    assert saved_paths == [
        *(str(tmp_path / f"epoch-{epoch:04d}.ckpt") for epoch in expected_epochs),
        str(tmp_path / "best_model.ckpt"),
    ]
    expected_artifacts = (
        [(f"epoch-{epoch:04d}.ckpt", [f"epoch-{epoch:04d}"]) for epoch in range(1, 5)]
        if log_model == "all"
        else []
    )
    assert uploaded_artifacts == expected_artifacts + [("best_model.ckpt", ["best"])]


def test_validation_metric_keys_match_early_stopping_monitor() -> None:
    """Expose the configured validation metric as ``val/mae``."""
    metric_collection = MetricCollection(
        {"mae": MeanAbsoluteError(num_outputs=3)}
    ).clone(prefix="valid_")
    metric_collection.update(
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.zeros((1, 3)),
    )
    trainer = object.__new__(Trainer)

    val_logs = trainer._collect_and_reset_metrics(metric_collection, prefix="val")

    assert val_logs["val/mae"] == 2.0
    assert val_logs["val/mae_low"] == 1.0
    assert val_logs["val/mae_mid"] == 2.0
    assert val_logs["val/mae_high"] == 3.0


def test_log_checkpoint_artifact_logs_file_with_metadata(
    monkeypatch, tmp_path: Path
) -> None:
    """Attach the checkpoint file and epoch metadata to a W&B artifact."""
    logged = []

    class FakeArtifact:
        def __init__(self, name, type, metadata):
            self.name = name
            self.type = type
            self.metadata = metadata
            self.files = []

        def add_file(self, path, name):
            self.files.append((path, name))

    class FakeRun:
        id = "run-123"

        def log_artifact(self, artifact, aliases):
            logged.append((artifact, aliases))

    class FakeFabric:
        is_global_zero = True

    class FakeLogger:
        experiment = FakeRun()

    checkpoint = tmp_path / "best_model.ckpt"
    checkpoint.touch()
    monkeypatch.setattr(trainer_module.wandb, "Artifact", FakeArtifact)
    trainer = object.__new__(Trainer)
    trainer.log_model = True
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.wandb_run = cast(WandbLogger, FakeLogger())
    trainer.current_epoch = 3

    trainer._log_checkpoint_artifact(checkpoint, aliases=["best"])

    artifact, aliases = logged[0]
    assert artifact.name == "ams-gfn-model-run-123"
    assert artifact.type == "model"
    assert artifact.metadata == {"checkpoint": "best_model.ckpt", "epoch": 3}
    assert artifact.files == [(str(checkpoint), "best_model.ckpt")]
    assert aliases == ["best"]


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
