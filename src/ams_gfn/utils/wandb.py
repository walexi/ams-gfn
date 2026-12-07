"""Create experiment loggers and forward metrics to the selected logger."""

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
    """Log metrics through the configured logger on rank zero."""
    if log_target is None:
        return
    elif hasattr(log_target, "experiment") and hasattr(log_target.experiment, "log"):
        log_target.experiment.log(metrics, step=step)
    else:
        log_target.log_dict(metrics, step=step)
