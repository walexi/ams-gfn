"""Train, validate, and test models using Lightning Fabric and PyG loaders."""

import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import lightning as L
import torch
import wandb
from hydra.utils import instantiate
from lightning.pytorch.loggers.csv_logs import CSVLogger
from torch import nn
from torchmetrics import MetricCollection
from tqdm import tqdm
from wandb.integration.lightning.fabric import WandbLogger

from ams_gfn.data import TargetScaler
from ams_gfn.utils.logging import get_logger, rank_zero_log
from ams_gfn.utils.wandb import log_wandb_artifacts, log_wandb_metrics

logger = get_logger(__name__)

BAND_NAMES = ("low", "mid", "high")


class Trainer:
    """Run configured model training, validation, testing, and checkpointing.

    Hyperparameters configure Lightning Fabric, metric construction, optimizer
    and scheduler instantiation, loop limits, and checkpoint storage. Training,
    validation, and test metrics are held in separate ``MetricCollection``
    instances. When a logger is provided, the hyperparameters and metrics are
    sent to that experiment logger.
    """

    def __init__(
        self,
        wandb_run: WandbLogger | CSVLogger | None,
        **hparams,
    ) -> None:
        """Initialize Fabric, metrics, and experiment hyperparameters.

        Args:
            hparams: Training configuration containing Fabric settings and
                Hydra configurations for metrics, optimizer, and scheduler.
            wandb_run: Optional logger used by Fabric and for recording the
                hyperparameters. Despite the parameter name, this may be a
                local logger such as ``CSVLogger``.
        """
        self.fabric = L.Fabric(
            accelerator=hparams["accelerator"],
            strategy=hparams["strategy"],
            devices=hparams.get("devices", 1),
            loggers=wandb_run,
        )
        self.hparams = hparams
        self.wandb_run = wandb_run
        self.log_model = getattr(wandb_run, "_log_model", False)
        self.global_step = 0
        self.current_epoch = 0
        self.should_stop = False
        self.best_early_stopping_metric: float | None = None
        self.early_stopping_bad_epochs = 0
        self.best_model_state: dict[str, torch.Tensor] | None = None

        self._current_train_return: torch.Tensor = torch.empty(0)
        self._current_val_return: torch.Tensor = torch.empty(0)

        self.scaler: TargetScaler | None = None

        metric_config = self.hparams.get("metrics")
        if metric_config is None:
            raise ValueError("Metrics configuration is missing in hparams")

        metric_collection = instantiate(metric_config)
        # assert metric collecion is instance of torch metrics
        assert isinstance(metric_collection, MetricCollection), (
            "metric_collection must be an instance of MetricCollection"
        )

        self.train_metric = metric_collection.clone(prefix="train_").to(
            self.fabric.device
        )
        self.valid_metric = metric_collection.clone(prefix="val_").to(
            self.fabric.device
        )
        self.test_metric = metric_collection.clone(prefix="test_").to(
            self.fabric.device
        )
        self.test_log_metric = metric_collection.clone(prefix="test_log1p_").to(
            self.fabric.device
        )

        self.loss_fn = nn.MSELoss(reduction="none")

    def _configure_optimizers(self, model_parameters):
        """Instantiate the optimizer and scheduler from the training config.

        Args:
            model_parameters: Parameters supplied to the configured optimizer.

        Returns:
            A mapping with ``optim`` and ``scheduler`` entries.
        """
        optim_config = self.hparams.get("optimizer")
        sched_config = self.hparams.get("scheduler")

        if optim_config is None:
            raise ValueError("Optimizer configuration is missing in hparams")
        if sched_config is None:
            raise ValueError("Scheduler configuration is missing in hparams")

        optimizer = instantiate(optim_config)(params=model_parameters)
        scheduler = instantiate(sched_config)(optimizer)

        return optimizer, scheduler

    def _train_step(self, model, batch, batch_idx):
        """Run one gradient-updating batch and log its loss.

        Args:
            model: Model that produces predictions from ``batch``.
            batch: Training batch containing the target ``y``.
            batch_idx: Batch index within the current epoch.

        Returns:
            The detached loss tensor for this batch.
        """
        output = model(batch)
        per_band_loss = self._per_band_loss(output, batch.y)
        aggregated_loss = self._aggregate_band_losses(output, batch.y)
        loss = (
            aggregated_loss
            + self.hparams.get("per_band_loss_weight", 0) * per_band_loss.mean()
        )
        self.fabric.backward(loss)
        output = output.detach()
        y = batch.y
        if self.hparams.get("scale_target", False) and self.scaler is not None:
            output = self.scaler.unscale(output)
            y = self.scaler.unscale(y)
        self.train_metric.update(output, y)
        self._current_train_return = loss.detach()
        log_wandb_metrics(
            self.fabric,
            {
                "train/aggregated_loss": aggregated_loss.detach(),
                "train/combined_loss": loss.detach(),
                **self._format_band_losses(per_band_loss, prefix="train"),
            },
            self.global_step,
        )

        return loss.detach()

    def _val_step(self, model, batch, batch_idx):
        """Evaluate one batch without updating model parameters.

        Args:
            model: Model that produces predictions from ``batch``.
            batch: Validation batch containing the target ``y``.
            batch_idx: Batch index within the validation epoch.

        Returns:
            The scalar validation loss.
        """
        with torch.no_grad():
            output = model(batch)
            # output is scaled, batch y is also scaled
            per_band_loss = self._per_band_loss(output, batch.y)
            aggregated_loss = self._aggregate_band_losses(output, batch.y)
            loss = (
                aggregated_loss
                + self.hparams.get("per_band_loss_weight", 0) * per_band_loss.mean()
            )
            self._current_val_return = loss.detach()
            # for metrics, unscale both
            y = batch.y
            output = output.detach()
            if self.hparams.get("scale_target", False) and self.scaler is not None:
                output = self.scaler.unscale(output)
                y = self.scaler.unscale(y)
            self.valid_metric.update(output, y)
            log_wandb_metrics(
                self.fabric,
                {
                    "val/aggregated_loss": aggregated_loss.detach(),
                    "val/combined_loss": loss.detach(),
                    **self._format_band_losses(per_band_loss, prefix="val"),
                },
                self.global_step,
            )
        return loss.detach()

    def _test_step(self, model, batch, batch_idx):
        """Run inference for one test batch and update test metrics.

        Args:
            model: Model that produces predictions from ``batch``.
            batch: Test batch containing the target ``y``.
            batch_idx: Batch index within the test loader.

        Returns:
            Original-unit predictions and targets for the batch.
        """
        with torch.no_grad():
            output = model(batch).detach()
            y = batch.y.detach()
            if self.hparams.get("scale_target", False) and self.scaler is not None:
                output = self.scaler.unscale(output)
                y = self.scaler.unscale(y)

        self.test_log_metric.update(output, y)

        output_raw = torch.expm1(output)
        y_raw = torch.expm1(y)
        self.test_metric.update(output_raw, y_raw)

        return output_raw, y_raw

    def _collect_and_reset_metrics(
        self, metric_collection: MetricCollection, prefix: str
    ) -> dict[str, float]:
        """Compute scalar mean and per-band metrics, then reset the collection."""
        computed = metric_collection.compute()
        logs: dict[str, float] = {}

        for metric_name, values in computed.items():
            metric_name = metric_name.replace("_", "/", 1)  # prefix/metric_name
            # Overall average across all 3 bands (e.g., 'val/mae', 'val/rmse')
            logs[f"{metric_name}"] = values.mean().item()

            # Per-band breakdown (e.g., 'val/mae_band_0', 'val/mae_band_1', ...)
            for band_name, val in zip(BAND_NAMES, values):
                logs[f"{metric_name}_{band_name}"] = val.item()

        metric_collection.reset()
        return logs

    def _update_early_stopping(self, val_metrics: dict[str, float]) -> bool:
        """Stop training after the configured validation metric stalls."""
        config = self.hparams.get("early_stopping")
        if not config or not config.get("enabled", True):
            return False

        monitor = config.get("monitor")
        if monitor is None:
            raise ValueError("early_stopping.monitor must be specified")

        if monitor not in val_metrics:
            raise KeyError(
                f"Early-stopping metric {monitor!r} is unavailable. "
                f"Available validation metrics: {sorted(val_metrics)}"
            )

        mode = config.get("mode", "min")
        if mode not in {"min", "max"}:
            raise ValueError("early_stopping.mode must be 'min' or 'max'")
        value = float(val_metrics[monitor])
        min_delta = float(config.get("min_delta", 0.0))
        if self.best_early_stopping_metric is None:
            improved = True
        elif mode == "min":
            improved = value < self.best_early_stopping_metric - min_delta
        else:
            improved = value > self.best_early_stopping_metric + min_delta

        if improved:
            self.best_early_stopping_metric = value
            self.early_stopping_bad_epochs = 0
            return True

        self.early_stopping_bad_epochs += 1
        patience = int(config["patience"])
        if self.early_stopping_bad_epochs >= patience:
            self.should_stop = True
            rank_zero_log(
                logger,
                logging.INFO,
                "Early stopping: %s did not improve for %d validation checks",
                monitor,
                patience,
            )
        return False

    def _capture_best_model(self, model: nn.Module) -> None:
        """Keep a CPU copy of the best model weights seen so far."""
        self.best_model_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _log_checkpoint_artifact(
        self, checkpoint_path: str | Path, aliases: list[str]
    ) -> None:
        """Upload a checkpoint as a W&B model artifact on global rank zero."""
        if self.log_model is False:
            return

        log_wandb_artifacts(
            self.wandb_run,
            checkpoint_path,
            artifact_name="ams-gfn-model",
            artifact_type="model",
            aliases=aliases,
            metadata={
                "checkpoint": Path(checkpoint_path).name,
                "epoch": self.current_epoch,
            },
        )
        rank_zero_log(
            logger, logging.INFO, "Logged checkpoint artifact: %s", checkpoint_path
        )

    def _per_band_loss(
        self, output: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Average element-wise MSE across samples while preserving output bands."""
        elementwise_loss = self.loss_fn(output, target)
        if elementwise_loss.ndim < 2:
            return elementwise_loss.mean().reshape(1)
        return elementwise_loss.mean(dim=0)

    def _aggregate_band_losses(
        self, output: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute the loss aggregated across all bands."""
        loss = self.loss_fn(output.mean(dim=-1), target.mean(dim=-1))
        return loss.mean()

    @staticmethod
    def _format_band_losses(
        per_band_loss: torch.Tensor, prefix: str
    ) -> dict[str, torch.Tensor]:
        """Format average and per-band losses as scalar W&B metrics."""
        band_names = (
            BAND_NAMES
            if per_band_loss.numel() == len(BAND_NAMES)
            else tuple(f"band_{index}" for index in range(per_band_loss.numel()))
        )
        metrics = {f"{prefix}/loss": per_band_loss.mean().detach()}
        metrics.update(
            {
                f"{prefix}/loss_{band_name}": value.detach()
                for band_name, value in zip(band_names, per_band_loss.reshape(-1))
            }
        )
        return metrics

    def _scheduler_step(self, scheduler, metric_value: float | None = None):
        """Advance a scheduler, using validation metrics for plateau schedulers.

        Args:
            scheduler: The scheduler instantiated for this training run.
            metric_value: Aggregated validation metric for plateau schedulers.
        """
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if metric_value is not None:
                scheduler.step(float(metric_value))
            return

        scheduler.step()

    def _train_loop(self, model, optim, train_loader):
        """Train over the configured portion of one epoch.

        Args:
            model: Model being optimized.
            optim: Optimizer and scheduler pair.
            train_loader: Training batches.
        """
        optimizer, scheduler = optim

        iterable = self._progbar_wrapper(
            train_loader,
            total=len(train_loader),
            desc=f"Epoch {self.current_epoch}",
        )
        loss_totals = torch.zeros(2, dtype=torch.float64, device=self.fabric.device)
        for batch_idx, batch in enumerate(iterable):
            # Stop when training ends or this epoch reaches its batch limit.
            if self.should_stop:
                break
            batch_size = batch.y.shape[0]
            optimizer.zero_grad()
            loss = self._train_step(model, batch, batch_idx)
            optimizer.step()
            if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self._scheduler_step(scheduler)
            self.global_step += 1
            loss_totals[0] += loss.detach().to(torch.float64) * batch_size
            loss_totals[1] += batch_size

        train_logs = self._collect_and_reset_metrics(self.train_metric, prefix="train")
        # sample-weighted combined loss for the epoch
        loss_totals = self.fabric.all_reduce(loss_totals, reduce_op="sum")
        if loss_totals[1].item() == 0:
            raise RuntimeError("Cannot calculate epoch loss without samples")

        epoch_loss = (loss_totals[0] / loss_totals[1]).item()
        train_logs["train/combined_loss_epoch"] = epoch_loss

        # updated_val_metric = self._format_wandb(val_metric_epoch, "val")
        log_wandb_metrics(self.fabric, train_logs, self.global_step)

    def _val_loop(self, model, val_loader) -> dict[str, float]:
        """The validation loop running a single validation epoch.

        Args:
            model: the LightningModule to evaluate
            val_loader: The dataloader yielding the validation batches.

        """
        model.eval()

        torch.set_grad_enabled(False)
        iterable = self._progbar_wrapper(
            val_loader, total=len(val_loader), desc="Validation"
        )
        loss_totals = torch.zeros(2, dtype=torch.float64, device=self.fabric.device)
        for batch_idx, batch in enumerate(iterable):
            # Stop when training ends or this epoch reaches its batch limit.
            if self.should_stop:
                break

            loss = self._val_step(model, batch, batch_idx)
            batch_size = batch.y.shape[0]
            loss_totals[0] += loss.detach().to(torch.float64) * batch_size
            loss_totals[1] += batch_size

            # avoid gradients in stored/accumulated values -> prevents potential OOM
            # out = apply_to_collection(out, torch.Tensor, lambda x: x.detach())

        val_logs = self._collect_and_reset_metrics(self.valid_metric, prefix="val")
        reduced_loss_totals = self.fabric.all_reduce(loss_totals, reduce_op="sum")
        assert isinstance(reduced_loss_totals, torch.Tensor)
        loss_totals = reduced_loss_totals
        if loss_totals[1].item() == 0:
            raise RuntimeError("Cannot calculate epoch loss without samples")

        epoch_loss = (loss_totals[0] / loss_totals[1]).item()
        val_logs["val/combined_loss_epoch"] = epoch_loss

        log_wandb_metrics(self.fabric, val_logs, self.global_step)
        if self._update_early_stopping(val_logs):
            self._capture_best_model(model)

        model.train()
        torch.set_grad_enabled(True)
        return val_logs

    def predict(self, model, test_loader, ckpt_path: str | None = None):
        """Run the test loader and return the concatenated predictions.

        Args:
            model: Trained model to evaluate.
            test_loader: Test batches.
            ckpt_path: Optional checkpoint file from which to restore model
                weights. If omitted, the model's current weights are used.

        Returns:
            Predictions stacked across all test batches.
        """
        model.eval()

        if ckpt_path is not None:
            state = {"model": model}
            if self.scaler is not None:
                state["scaler"] = self.scaler
            self.fabric.load(ckpt_path, state)

        iterable = self._progbar_wrapper(
            test_loader, total=len(test_loader), desc="Testing"
        )
        outputs = []
        targets = []

        for batch_idx, batch in enumerate(iterable):
            predictions, target = self._test_step(model, batch, batch_idx)
            outputs.append(predictions)
            targets.append(target)

        all_predictions = torch.cat(outputs, dim=0)
        all_targets = torch.cat(targets, dim=0)

        log1p_metrics = self._collect_and_reset_metrics(
            self.test_log_metric, prefix="test_log1p"
        )
        raw_metrics = self._collect_and_reset_metrics(self.test_metric, prefix="test")
        log_wandb_metrics(self.fabric, {**log1p_metrics, **raw_metrics})
        if self.fabric.is_global_zero and isinstance(self.wandb_run, WandbLogger):
            columns: list[str | int] = [
                "sample_index",
                "target_low",
                "prediction_low",
                "target_mid",
                "prediction_mid",
                "target_high",
                "prediction_high",
            ]
            table_data: list[list[Any]] = [
                [index, *sum(zip(target_row, prediction_row), ())]
                for index, (target_row, prediction_row) in enumerate(
                    zip(all_targets.cpu().tolist(), all_predictions.cpu().tolist())
                )
            ]
            table = wandb.Table(columns=columns, data=cast(Any, table_data))
            self.wandb_run.experiment.log({"test/predictions": table})

        return all_predictions

    def fit(
        self,
        model: nn.Module,
        dataloaders: dict,
        target_scaler: TargetScaler | None = None,
    ):
        """Launch Fabric and run the configured training lifecycle.

        Args:
            model: Model to optimize and evaluate.
            dataloaders: Mapping with ``train`` and ``validation`` loaders and,
                when configured, a ``test`` loader.
            target_scaler: Fitted scaler shared by the dataset splits.

        Returns:
            Test predictions when the configured test loop runs, otherwise
            ``None``.
        """
        self.fabric.launch()

        if "train" not in dataloaders or "validation" not in dataloaders:
            raise ValueError(
                "Both 'train' and 'validation' dataloaders must be provided."
            )

        if self.hparams.get("test") and "test" not in dataloaders:
            rank_zero_log(
                logger,
                logging.WARNING,
                "Test data is missing, ignoring config: test: True",
            )

        run_test_loop = "test" in dataloaders and self.hparams.get("test")
        max_epochs = self.hparams.get("max_epochs", 150)

        optimizer, scheduler = self._configure_optimizers(model.parameters())
        train_loader, val_loader = self.fabric.setup_dataloaders(
            dataloaders["train"],
            dataloaders["validation"],
            use_distributed_sampler=self.hparams.get("use_distributed_sampler", False),
        )
        test_loader = None
        if run_test_loop:
            test_loader = self.fabric.setup_dataloaders(dataloaders["test"])
            if test_loader is None:
                raise RuntimeError("Failed to setup test dataloader")

        if self.hparams.get("scale_target", False) and target_scaler is None:
            raise RuntimeError(
                "Target scaling is enabled, but no target scaler was provided."
            )
        else:
            self.scaler = target_scaler

        model, optimizer = self.fabric.setup(model, optimizer)

        state: dict[str, Any] = {
            "model": model,
            "optim": optimizer,
            "scheduler": scheduler,
        }
        if self.scaler is not None:
            state["scaler"] = self.scaler

        checkpoint_path = None
        if self.hparams.get("ckpt_path") is not None:
            checkpoint = Path(self.hparams["ckpt_path"])
            if checkpoint.is_dir():
                checkpoint_path = self.get_latest_checkpoint(str(checkpoint))
                if checkpoint_path is None:
                    raise FileNotFoundError(
                        f"No epoch checkpoint found in {checkpoint}"
                    )
            elif checkpoint.is_file():
                checkpoint_path = str(checkpoint)
            else:
                raise FileNotFoundError(f"Checkpoint path not found: {checkpoint}")
        elif (
            self.hparams.get("resume_from_checkpoint", False)
            and self.hparams.get("resume_checkpoint_dir") is not None
        ):
            checkpoint_path = self.get_latest_checkpoint_from_runs(
                self.hparams["resume_checkpoint_dir"],
                current_checkpoint_dir=self.hparams.get("checkpoint_dir"),
            )

        if checkpoint_path is not None:
            self.load(state, checkpoint_path)
            rank_zero_log(
                logger, logging.INFO, "Resumed from checkpoint: %s", checkpoint_path
            )
            if self.current_epoch >= max_epochs:
                self.should_stop = True
                rank_zero_log(
                    logger,
                    logging.INFO,
                    "Training has already reached the maximum number of epochs.",
                )
        else:
            rank_zero_log(
                logger,
                logging.INFO,
                "No checkpoint found, starting training from scratch.",
            )

        all_models = getattr(self, "log_model", False) == "all"
        last_saved_epoch: int | None = None
        while not self.should_stop and self.current_epoch < max_epochs:
            self._train_loop(model, (optimizer, scheduler), train_loader)

            validation_logs = self._val_loop(model, val_loader)

            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                monitor = self.hparams.get("scheduler_monitor", "val/mae")
                if monitor not in validation_logs:
                    raise KeyError(
                        f"Scheduler metric {monitor!r} is unavailable. "
                        f"Available validation metrics: {sorted(validation_logs)}"
                    )
                self._scheduler_step(scheduler, validation_logs[monitor])

            self.current_epoch += 1
            if all_models:
                self.save(state)
                epoch_checkpoint = os.path.join(
                    self.hparams.get("checkpoint_dir", "."),
                    f"epoch-{self.current_epoch:04d}.ckpt",
                )
                self._log_checkpoint_artifact(
                    epoch_checkpoint,
                    aliases=[f"epoch-{self.current_epoch:04d}"],
                )
                last_saved_epoch = self.current_epoch
            if self.should_stop:
                break

        if last_saved_epoch != self.current_epoch:
            self.save(state)
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            best_checkpoint = os.path.join(
                self.hparams.get("checkpoint_dir", "."), "best_model.ckpt"
            )
            best_state: dict[str, Any] = {"model": model}
            if self.scaler is not None:
                best_state["scaler"] = self.scaler
            self.fabric.save(best_checkpoint, best_state)
            if self.log_model is True or self.log_model == "all":
                self._log_checkpoint_artifact(best_checkpoint, aliases=["best"])
        rank_zero_log(logger, logging.INFO, "Training/Validation completed")

        if run_test_loop:
            assert test_loader is not None
            return self.predict(model, test_loader)

    def _progbar_wrapper(self, iterable: Iterable, total: int, **kwargs: Any):
        """Wrap an iterable with tqdm on global rank zero.

        Args:
            iterable: Iterable to wrap.
            total: Display length, accounting for any configured batch limit.
            kwargs: Additional keyword arguments forwarded to ``tqdm``.

        Returns:
            A progress bar on global rank zero, or the original iterable.
        """
        if self.fabric.is_global_zero:
            return tqdm(iterable, total=total, **kwargs)
        return iterable

    def load(self, state: dict[str, Any] | None, path: str) -> None:
        """Restore checkpoint contents and the trainer's progress counters.

        Args:
            state: Mutable mapping of model and optimizer objects to restore.
            path: Checkpoint file path.

        """
        if state is None:
            state = {}

        remainder = self.fabric.load(path, state)
        rank_zero_log(logger, logging.INFO, f"State restored from {path}")
        self.global_step = remainder.pop("global_step")
        self.current_epoch = remainder.pop("current_epoch")

        if remainder:
            raise RuntimeError(f"Unused Checkpoint Values: {remainder}")

    def save(self, state: dict[str, Any] | None) -> None:
        """Save model state and progress counters under the checkpoint directory.

        Args:
            state: Mutable mapping of model and optimizer objects to save.

        """
        if state is None:
            state = {}

        state.update(global_step=self.global_step, current_epoch=self.current_epoch)
        save_path = os.path.join(
            self.hparams.get("checkpoint_dir", "."),
            f"epoch-{self.current_epoch:04d}.ckpt",
        )
        self.fabric.save(
            save_path,
            state,
        )
        rank_zero_log(logger, logging.INFO, f"State persisted to {save_path}")

    @staticmethod
    def get_latest_checkpoint(checkpoint_dir: str) -> str | None:
        """Return the latest full-state epoch checkpoint in a directory.

        Args:
            checkpoint_dir: Directory to search for checkpoint files.

        Returns:
            The latest checkpoint path, or ``None`` when the directory is absent
            or empty.
        """
        if not os.path.isdir(checkpoint_dir):
            return None

        items = sorted(Path(checkpoint_dir).glob("epoch-*.ckpt"))

        if not items:
            return None

        return str(items[-1])

    @staticmethod
    def get_latest_checkpoint_from_runs(
        resume_checkpoint_dir: str,
        *,
        current_checkpoint_dir: str | None = None,
    ) -> str | None:
        """Find the newest epoch checkpoint in a previous Hydra run directory."""
        root = Path(resume_checkpoint_dir).expanduser()
        if not root.is_dir():
            return None

        current_dir = (
            Path(current_checkpoint_dir).expanduser().resolve()
            if current_checkpoint_dir is not None
            else None
        )
        checkpoints = [
            path
            for path in root.glob("*/checkpoints/epoch-*.ckpt")
            if current_dir is None or path.parent.resolve() != current_dir
        ]
        if not checkpoints:
            return None
        return str(max(checkpoints, key=lambda path: path.stat().st_mtime_ns))
