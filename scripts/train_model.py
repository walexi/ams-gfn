"""Hydra entry point for constructing and running a configured training job."""

import logging

import hydra
from lightning.pytorch import seed_everything
from omegaconf import DictConfig, OmegaConf

from ams_gfn.training import TrainingFactory
from ams_gfn.utils import build_wandb_logger, get_logger
from ams_gfn.utils.logging import rank_zero_log

logger = get_logger(__name__)


def run_pipeline(cfg: DictConfig) -> None:
    """Build and run the configured training pipeline.

    The selected logger configuration determines whether experiment output is
    sent to Weights & Biases or written locally. The logger is passed through
    the factory to the trainer and finalized after training, including when
    pipeline construction or training raises an exception.

    Args:
        cfg: Composed Hydra configuration containing data, model, training,
            and logger groups.
    """
    if cfg.logger.mode == "debug":
        logging.getLogger("ams_gfn").setLevel(logging.DEBUG)

    seed = cfg.get("seed")
    if seed is not None:
        seed_everything(int(seed), workers=True)

    experiment_logger = build_wandb_logger(cfg.logger)

    if experiment_logger is not None:
        experiment_logger.log_hyperparams(
            {
                "data": OmegaConf.to_container(cfg.data, resolve=True),
                "model": OmegaConf.to_container(cfg.model, resolve=True),
                "training": OmegaConf.to_container(cfg.training, resolve=True),
                "seed": cfg.get("seed"),
            }
        )

    status = "success"
    rank_zero_log(logger, logging.INFO, "Start building Training bundle...")
    try:
        bundle = TrainingFactory(
            data_config=cfg.data,
            model_config=cfg.model,
            training_config=cfg.training,
            wandb_run=experiment_logger,
        ).build()
        rank_zero_log(logger, logging.INFO, "Training bundle built successfully.")

        rank_zero_log(logger, logging.INFO, "Starting training")
        bundle.trainer.fit(bundle.model, bundle.dataloaders, bundle.target_scaler)
        rank_zero_log(logger, logging.INFO, "Training completed")
    except Exception:
        status = "failed"
        raise
    finally:
        if experiment_logger is not None:
            experiment_logger.finalize(status)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run the Hydra-configured training job.

    Args:
        cfg: Hydra-composed configuration for the experiment.
    """
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
