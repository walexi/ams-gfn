"""Tests for trainer setup, optimization, logging, and checkpoint behavior."""

import os
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torchmetrics import MeanAbsoluteError, MetricCollection
from wandb.integration.lightning.fabric import WandbLogger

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
        device = torch.device("cpu")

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

    trainer = Trainer(wandb_run=wandb_run, **hparams)

    assert fabric_args == [
        {
            "accelerator": "cpu",
            "strategy": "auto",
            "devices": 1,
            "loggers": wandb_run,
        }
    ]
    assert trainer.train_metric.prefix == "train_"
    assert trainer.valid_metric.prefix == "val_"
    assert trainer.test_metric.prefix == "test_"


def test_predict_unscales_to_pex_and_logs_targets_with_predictions(monkeypatch) -> None:
    """Return original-unit PEX predictions and log paired W&B table rows."""
    train_log_targets = torch.tensor([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
    scaler = trainer_module.TargetScaler().fit(train_log_targets)
    expected_log_predictions = torch.tensor([[1.0, 2.5, 3.0]])
    expected_log_targets = torch.tensor([[0.5, 2.0, 4.0]])
    batch = type("Batch", (), {})()
    batch.y = scaler.scale(expected_log_targets)

    class Model:
        def eval(self):
            return self

        def __call__(self, _batch):
            return scaler.scale(expected_log_predictions)

    class FakeMetric:
        predictions: torch.Tensor
        targets: torch.Tensor

        def update(self, predictions, targets):
            self.predictions = predictions
            self.targets = targets

    fabric = type("Fabric", (), {"is_global_zero": True})()
    experiment = Mock()
    wandb_logger = Mock(spec=WandbLogger)
    wandb_logger.experiment = experiment
    table_data = []
    table = object()

    def make_table(*, columns, data):
        table_data.extend((columns, data))
        return table

    monkeypatch.setattr(trainer_module.wandb, "Table", make_table)
    monkeypatch.setattr(trainer_module, "log_wandb_metrics", lambda *args: None)
    monkeypatch.setattr(
        Trainer,
        "_collect_and_reset_metrics",
        lambda self, metric, prefix: {},
    )

    trainer = object.__new__(Trainer)
    trainer.fabric = fabric
    trainer.wandb_run = wandb_logger
    trainer.scaler = scaler
    trainer.hparams = {"scale_target": True}
    metric = FakeMetric()
    trainer.test_metric = cast(MetricCollection, metric)
    log_metric = FakeMetric()
    trainer.test_log_metric = cast(MetricCollection, log_metric)
    trainer.global_step = 7

    predictions = trainer.predict(Model(), [batch])

    expected_predictions = torch.expm1(expected_log_predictions)
    expected_targets = torch.expm1(expected_log_targets)
    assert torch.allclose(predictions, expected_predictions)
    assert torch.allclose(metric.predictions, expected_predictions)
    assert torch.allclose(metric.targets, expected_targets)
    assert torch.allclose(log_metric.predictions, expected_log_predictions)
    assert torch.allclose(log_metric.targets, expected_log_targets)
    assert table_data[0] == [
        "sample_index",
        "target_low",
        "prediction_low",
        "target_mid",
        "prediction_mid",
        "target_high",
        "prediction_high",
    ]
    expected_row = [0]
    for target, prediction in zip(
        expected_targets[0].tolist(), expected_predictions[0].tolist()
    ):
        expected_row.extend((target, prediction))
    assert table_data[1][0] == pytest.approx(expected_row)
    experiment.log.assert_called_once_with({"test/predictions": table})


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
        if config is optimizer_config:
            return lambda **call_kwargs: optimizer
        return lambda *call_args: scheduler

    monkeypatch.setattr(trainer_module, "instantiate", fake_instantiate)
    trainer = object.__new__(Trainer)
    trainer.hparams = {
        "optimizer": optimizer_config,
        "scheduler": scheduler_config,
    }

    result = trainer._configure_optimizers(model_parameters)

    assert result == (optimizer, scheduler)
    assert calls == [
        (optimizer_config, (), {}),
        (scheduler_config, (), {}),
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
    """Backpropagate and log the combined, aggregate and per-band losses."""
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
    trainer.hparams = {"per_band_loss_weight": 0.1}
    trainer.global_step = 7
    trainer._current_train_return = torch.empty(0)
    model = Model()
    trainer.__dict__["model"] = model

    loss = trainer._train_step(model, Batch(), batch_idx=0)

    expected_loss = torch.tensor(16.0 + 0.1 * 56.0 / 3.0)
    assert torch.isclose(loss, expected_loss)
    assert len(backward_calls) == 1
    assert torch.isclose(torch.tensor(backward_calls[0]), expected_loss)
    assert metric_updates[0][0].tolist() == [[2.0, 4.0, 6.0]]
    assert metric_updates[0][1].tolist() == [[0.0, 0.0, 0.0]]
    assert model.weight.grad is not None
    assert logged[0][0] is trainer.fabric
    logged_metrics = logged[0][1]
    assert torch.isclose(logged_metrics["train/combined_loss"], expected_loss)
    assert torch.isclose(logged_metrics["train/aggregated_loss"], torch.tensor(16.0))
    assert torch.isclose(logged_metrics["train/loss"], torch.tensor(56.0 / 3.0))
    band_metrics = {
        key: value.item()
        for key, value in logged_metrics.items()
        if key in {"train/loss_low", "train/loss_mid", "train/loss_high"}
    }
    assert band_metrics == {
        "train/loss_low": 4.0,
        "train/loss_mid": 16.0,
        "train/loss_high": 36.0,
    }
    assert logged[0][2] == 7
    assert len(logged) == 1
    assert isinstance(trainer._current_train_return, torch.Tensor)
    assert not trainer._current_train_return.requires_grad


def test_train_loop_steps_optimizer_once_per_batch(monkeypatch) -> None:
    """Clear gradients and update the optimizer once for every training batch."""
    backward_losses = []
    optimizer_gradients = []
    scheduler_steps = []

    class FakeFabric:
        device = torch.device("cpu")

        def backward(self, loss):
            backward_losses.append(loss.item())
            loss.backward()

        def all_reduce(self, data, reduce_op="sum"):
            return data

    class FakeOptimizer:
        def step(self):
            optimizer_gradients.append(model.weight.grad.item())

        def zero_grad(self):
            model.weight.grad = None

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
    trainer.hparams = {}
    trainer.global_step = 0
    trainer.current_epoch = 0
    trainer.should_stop = False
    trainer.train_metric = cast(MetricCollection, FakeMetric())
    trainer.loss_fn = nn.MSELoss(reduction="none")
    trainer._current_train_return = torch.empty(0)
    model = Model()

    monkeypatch.setattr(
        Trainer, "_progbar_wrapper", lambda self, iterable, **kwargs: iterable
    )
    monkeypatch.setattr(
        Trainer, "_scheduler_step", lambda self, scheduler: scheduler_steps.append(1)
    )
    monkeypatch.setattr(trainer_module, "log_wandb_metrics", lambda *args: None)
    monkeypatch.setattr(
        Trainer, "_collect_and_reset_metrics", lambda self, metric, prefix: {}
    )

    trainer._train_loop(model, (FakeOptimizer(), object()), [Batch() for _ in range(5)])

    assert optimizer_gradients == [-2.0] * 5
    assert scheduler_steps == [1] * 5
    assert trainer.global_step == 5
    assert backward_losses == [1.0] * 5


def test_train_loop_updates_model_with_real_optimizer(monkeypatch) -> None:
    """Update model parameters once per batch with a PyTorch optimizer."""

    class Batch:
        x = torch.tensor([[1.0]])
        y = torch.tensor([[1.0]])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[0.0]]))

        def forward(self, batch):
            return batch.x @ self.weight

    class FakeMetric:
        def update(self, predictions, targets):
            pass

    trainer = object.__new__(Trainer)
    trainer.fabric = trainer_module.L.Fabric(accelerator="cpu")
    trainer.hparams = {}
    trainer.global_step = 0
    trainer.current_epoch = 0
    trainer.should_stop = False
    trainer.train_metric = cast(MetricCollection, FakeMetric())
    trainer.loss_fn = nn.MSELoss(reduction="none")
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)

    monkeypatch.setattr(
        Trainer, "_progbar_wrapper", lambda self, iterable, **kwargs: iterable
    )
    monkeypatch.setattr(trainer_module, "log_wandb_metrics", lambda *args: None)
    monkeypatch.setattr(
        Trainer, "_collect_and_reset_metrics", lambda self, metric, prefix: {}
    )

    trainer._train_loop(model, (optimizer, scheduler), [Batch(), Batch()])

    assert model.weight.item() == pytest.approx(0.36)
    assert trainer.global_step == 2
    assert scheduler.last_epoch == 2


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
    trainer.fabric = cast(trainer_module.L.Fabric, object())
    trainer.loss_fn = nn.MSELoss(reduction="none")
    trainer.valid_metric = cast(MetricCollection, FakeMetric())
    trainer.global_step = 11
    trainer._current_val_return = torch.empty(0)

    trainer.hparams = {"per_band_loss_weight": 0.1}
    loss = trainer._val_step(Model(), Batch(), batch_idx=0)

    expected_loss = torch.tensor(16.0 + 0.1 * 56.0 / 3.0)
    assert torch.isclose(loss, expected_loss)
    logged_metrics = logged[0][1]
    assert torch.isclose(logged_metrics["val/combined_loss"], expected_loss)
    band_metrics = {
        key: value.item()
        for key, value in logged_metrics.items()
        if key in {"val/loss_low", "val/loss_mid", "val/loss_high"}
    }
    assert band_metrics == {
        "val/loss_low": 4.0,
        "val/loss_mid": 16.0,
        "val/loss_high": 36.0,
    }
    assert torch.isclose(logged_metrics["val/aggregated_loss"], torch.tensor(16.0))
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
    trainer.train_metric = cast(MetricCollection, object())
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
    monkeypatch.setattr(trainer_module, "rank_zero_log", lambda *args: None)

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
    ).clone(prefix="val_")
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


@pytest.mark.parametrize("as_string", [False, True])
def test_log_checkpoint_artifact_delegates_to_wandb_utility(
    monkeypatch, tmp_path: Path, as_string: bool
) -> None:
    """Pass run-specific checkpoint metadata to the shared W&B utility."""
    logged = []

    class FakeRun:
        id = "run-123"

        def log_artifact(self, artifact, aliases):
            pass

    class FakeFabric:
        is_global_zero = True

    class FakeLogger:
        experiment = FakeRun()

    checkpoint = tmp_path / "best_model.ckpt"
    checkpoint.touch()
    monkeypatch.setattr(
        trainer_module,
        "log_wandb_artifacts",
        lambda *args, **kwargs: logged.append((args, kwargs)),
    )
    trainer = object.__new__(Trainer)
    trainer.log_model = True
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.wandb_run = cast(WandbLogger, FakeLogger())
    trainer.current_epoch = 3

    checkpoint_path = str(checkpoint) if as_string else checkpoint
    trainer._log_checkpoint_artifact(checkpoint_path, aliases=["best"])

    args, kwargs = logged[0]
    assert args == (trainer.wandb_run, checkpoint_path)
    assert kwargs == {
        "artifact_name": "ams-gfn-model",
        "artifact_type": "model",
        "aliases": ["best"],
        "metadata": {"checkpoint": "best_model.ckpt", "epoch": 3},
    }


def test_format_band_losses_prefixes_per_band_metric_names() -> None:
    """Prefix mean and per-band training loss names."""
    per_band_loss = torch.tensor([4.0, 16.0, 36.0])

    assert Trainer._format_band_losses(per_band_loss, "train") == {
        "train/loss": torch.tensor(56.0 / 3.0),
        "train/loss_low": torch.tensor(4.0),
        "train/loss_mid": torch.tensor(16.0),
        "train/loss_high": torch.tensor(36.0),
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


@pytest.mark.parametrize("checkpoint_source", ["file", "directory"])
def test_fit_resumes_from_checkpoint_file_or_latest_epoch(
    monkeypatch, tmp_path: Path, checkpoint_source: str
) -> None:
    """Resume from a file or select the latest full-state epoch file in a directory."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    earlier = checkpoint_dir / "epoch-0002.ckpt"
    latest = checkpoint_dir / "epoch-0010.ckpt"
    best_model = checkpoint_dir / "best_model.ckpt"
    for path in (earlier, latest, best_model):
        path.touch()

    checkpoint_path = earlier if checkpoint_source == "file" else checkpoint_dir
    loaded_paths = []

    class FakeFabric:
        def launch(self):
            pass

        def setup_dataloaders(self, *loaders, **kwargs):
            return loaders

        def setup(self, model, optimizer):
            return model, optimizer

    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.hparams = {
        "test": False,
        "max_epochs": 1,
        "use_distributed_sampler": False,
        "resume_from_checkpoint": True,
        "resume_checkpoint_dir": str(checkpoint_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "ckpt_path": str(checkpoint_path),
    }
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.should_stop = False
    trainer.log_model = False
    trainer.best_model_state = None

    monkeypatch.setattr(
        Trainer,
        "_configure_optimizers",
        lambda self, parameters: (object(), object()),
    )

    def fake_load(self, state, path):
        loaded_paths.append(path)
        self.current_epoch = 1

    monkeypatch.setattr(Trainer, "load", fake_load)
    monkeypatch.setattr(Trainer, "save", lambda self, state: None)
    monkeypatch.setattr(trainer_module, "rank_zero_log", lambda *args: None)

    trainer.fit(
        nn.Linear(1, 1),
        {"train": [], "validation": []},
    )

    expected = latest if checkpoint_source == "directory" else earlier
    assert loaded_paths == [str(expected)]


def test_get_latest_checkpoint_ignores_model_only_file(tmp_path: Path) -> None:
    """Select the newest resumable epoch checkpoint, not best_model.ckpt."""
    (tmp_path / "epoch-0002.ckpt").touch()
    latest = tmp_path / "epoch-0010.ckpt"
    latest.touch()
    (tmp_path / "best_model.ckpt").touch()

    assert Trainer.get_latest_checkpoint(str(tmp_path)) == str(latest)


def test_fit_resumes_latest_checkpoint_from_previous_run(
    monkeypatch, tmp_path: Path
) -> None:
    """Resume the newest prior run while keeping the current run's path separate."""
    run_root = tmp_path / "runs"
    previous_run = run_root / "2026-12-09_10-00-00" / "checkpoints"
    latest_run = run_root / "2026-12-09_11-00-00" / "checkpoints"
    current_run = run_root / "2026-12-09_12-00-00" / "checkpoints"
    for checkpoint_dir in (previous_run, latest_run, current_run):
        checkpoint_dir.mkdir(parents=True)
    previous_checkpoint = previous_run / "epoch-0010.ckpt"
    latest_checkpoint = latest_run / "epoch-0015.ckpt"
    current_checkpoint = current_run / "epoch-0099.ckpt"
    for timestamp, checkpoint in enumerate(
        (previous_checkpoint, latest_checkpoint, current_checkpoint), start=1
    ):
        checkpoint.touch()
        os.utime(checkpoint, (timestamp, timestamp))

    loaded_paths = []

    class FakeFabric:
        def launch(self):
            pass

        def setup_dataloaders(self, *loaders, **kwargs):
            return loaders

        def setup(self, model, optimizer):
            return model, optimizer

    trainer = object.__new__(Trainer)
    trainer.fabric = cast(trainer_module.L.Fabric, FakeFabric())
    trainer.hparams = {
        "test": False,
        "max_epochs": 20,
        "use_distributed_sampler": False,
        "resume_from_checkpoint": True,
        "resume_checkpoint_dir": str(run_root),
        "checkpoint_dir": str(current_run),
    }
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.should_stop = False
    trainer.log_model = False
    trainer.best_model_state = None

    monkeypatch.setattr(
        Trainer,
        "_configure_optimizers",
        lambda self, parameters: (object(), object()),
    )

    def fake_load(self, state, path):
        loaded_paths.append(path)
        self.current_epoch = 20

    monkeypatch.setattr(Trainer, "load", fake_load)
    monkeypatch.setattr(Trainer, "save", lambda self, state: None)
    monkeypatch.setattr(trainer_module, "rank_zero_log", lambda *args: None)

    trainer.fit(nn.Linear(1, 1), {"train": [], "validation": []})

    assert loaded_paths == [str(latest_checkpoint)]
    assert trainer.hparams["checkpoint_dir"] == str(current_run)
