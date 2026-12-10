"""Create experiment loggers and forward metrics to the selected logger."""

from pathlib import Path
from typing import Any

import wandb
from hydra.utils import instantiate
from lightning.pytorch.loggers.csv_logs import CSVLogger
from lightning.pytorch.utilities import rank_zero_only
from wandb.integration.lightning.fabric import WandbLogger


def build_wandb_logger(wandb_cfg: dict) -> WandbLogger | CSVLogger:
    """Instantiate a W&B or CSV logger based on the configuration.

    Args:
        wandb_cfg (dict): Logger configuration containing type, name, project,
            and user information.

    Returns:
        WandbLogger or CSVLogger: Logger object for use in PyTorch Lightning.
    """
    name = wandb_cfg["logger"].get("name", None)
    if wandb_cfg["mode"] == "online":
        logger = instantiate(wandb_cfg["logger"], name=name)
    elif wandb_cfg["mode"] == "debug":
        logger = CSVLogger(wandb_cfg["logger"]["save_dir"], name=name)
    else:
        raise ValueError(f"{wandb_cfg['mode']} logger not available")

    return logger


@rank_zero_only
def log_wandb_metrics(log_target, metrics: dict, step: int | None = None):
    """Log metrics through the configured logger on global rank zero.

    W&B-backed loggers write through their experiment; other configured
    loggers receive the metrics through ``log_dict``. A missing logger is a
    no-op.

    Args:
        log_target: W&B-backed logger, another logger with ``log_dict``, or None.
        metrics: Metric names mapped to their values.
        step: Optional global step associated with the metrics.
    """
    if log_target is None:
        return
    elif hasattr(log_target, "experiment") and hasattr(log_target.experiment, "log"):
        log_target.experiment.log(metrics, step=step)
    else:
        log_target.log_dict(metrics, step=step)


@rank_zero_only
def log_wandb_artifacts(
    log_target: WandbLogger | CSVLogger | None,
    file_path: str | Path,
    artifact_name: str,
    *,
    artifact_type: str = "model",
    aliases: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Upload a file as an artifact when the configured logger supports W&B.

    Args:
        log_target: Configured online W&B or local CSV logger.
        file_path: File to attach to the artifact.
        artifact_name: W&B artifact name.
        artifact_type: W&B artifact type, defaulting to ``"model"``.
        aliases: Optional aliases to assign to the uploaded artifact version.
        metadata: Optional artifact metadata.
    """
    if log_target is None:
        return
    experiment = getattr(log_target, "experiment", None)
    if experiment is None or not hasattr(experiment, "log_artifact"):
        return

    run_id = getattr(experiment, "id", None) or "run"

    file_path = Path(file_path)
    artifact = wandb.Artifact(
        name=f"{artifact_name}-{run_id}",
        type=artifact_type,
        metadata=metadata,
    )
    artifact.add_file(str(file_path), name=file_path.name)
    experiment.log_artifact(artifact, aliases=aliases)
