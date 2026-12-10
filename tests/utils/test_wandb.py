"""Tests for local/online experiment logger construction and metric forwarding."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from ams_gfn.utils import wandb as wandb_module
from ams_gfn.utils.wandb import (
    build_wandb_logger,
    log_wandb_artifacts,
    log_wandb_metrics,
)


def test_debug_mode_creates_csv_logger_without_wandb(monkeypatch) -> None:
    """Use a local CSV logger for debug runs without initializing W&B."""
    csv_logger = cast(
        wandb_module.CSVLogger,
        Mock(spec=wandb_module.CSVLogger),
    )
    csv_logger_factory = Mock(return_value=csv_logger)
    wandb_logger_factory = Mock()
    monkeypatch.setattr(wandb_module, "CSVLogger", csv_logger_factory)
    monkeypatch.setattr(wandb_module, "WandbLogger", wandb_logger_factory)
    config = {
        "mode": "debug",
        "logger": {"save_dir": "/tmp/runs", "name": "sample-run"},
    }

    result = build_wandb_logger(config)

    assert result is csv_logger
    csv_logger_factory.assert_called_once_with("/tmp/runs", name="sample-run")
    wandb_logger_factory.assert_not_called()


def test_online_mode_creates_wandb_logger_from_config(monkeypatch) -> None:
    """Instantiate the logger target from the online logger configuration."""
    logger = cast(
        wandb_module.WandbLogger,
        Mock(spec=wandb_module.WandbLogger),
    )
    instantiate = Mock(return_value=logger)
    monkeypatch.setattr(wandb_module, "instantiate", instantiate)
    logger_config = {
        "_target_": "wandb.integration.lightning.fabric.WandbLogger",
        "name": "sample-run",
        "project": "ams-gfn",
        "entity": "research-group",
        "group": "experiment-2",
        "save_dir": "/tmp/ams-gfn/runs",
        "log_model": False,
    }
    config = {
        "mode": "online",
        "logger": logger_config,
    }

    result = build_wandb_logger(config)

    assert result is logger
    instantiate.assert_called_once_with(logger_config, name="sample-run")


def test_unsupported_mode_raises_value_error() -> None:
    """Reject logger modes that are not configured."""
    with pytest.raises(ValueError, match="logger not available"):
        build_wandb_logger({"mode": "offline", "logger": {}})


def test_log_wandb_metrics_is_noop_without_target() -> None:
    """Allow training to proceed without a configured logger."""
    log_wandb_metrics(None, {"train/loss": 1.0})


def test_log_wandb_metrics_logs_to_run_experiment() -> None:
    """Forward metric dictionaries to the wrapped W&B run."""
    experiment = Mock()
    target = Mock(experiment=experiment)
    metrics = {"train/loss": 1.0}

    log_wandb_metrics(target, metrics, step=3)

    experiment.log.assert_called_once_with(metrics, step=3)


def test_log_wandb_metrics_logs_to_fabric_target() -> None:
    """Forward metric dictionaries to a Fabric logger target."""
    target = Mock(spec=["log_dict"])
    metrics = {"val/loss": 0.5}

    log_wandb_metrics(target, metrics, step=4)

    target.log_dict.assert_called_once_with(metrics, step=4)


def test_log_wandb_artifacts_uploads_file_and_metadata(monkeypatch, tmp_path: Path):
    """Attach the file and metadata to an artifact uploaded to the W&B run."""
    uploaded = []

    class FakeArtifact:
        def __init__(self, name, type, metadata):
            self.name = name
            self.type = type
            self.metadata = metadata
            self.files = []

        def add_file(self, path, name):
            self.files.append((path, name))

    class FakeRun:
        def log_artifact(self, artifact, aliases):
            uploaded.append((artifact, aliases))

    checkpoint = tmp_path / "best_model.ckpt"
    checkpoint.touch()
    monkeypatch.setattr(wandb_module.wandb, "Artifact", FakeArtifact)
    logger = Mock(experiment=FakeRun())

    log_wandb_artifacts(
        logger,
        checkpoint,
        artifact_name="ams-gfn-model-run-123",
        aliases=["best"],
        metadata={"checkpoint": checkpoint.name, "epoch": 3},
    )

    artifact, aliases = uploaded[0]
    assert artifact.name == "ams-gfn-model-run-123"
    assert artifact.type == "model"
    assert artifact.metadata == {"checkpoint": checkpoint.name, "epoch": 3}
    assert artifact.files == [(str(checkpoint), checkpoint.name)]
    assert aliases == ["best"]
