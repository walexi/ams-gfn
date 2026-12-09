"""Train, validate, and test models using Lightning Fabric and PyG loaders."""

import os
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from typing import Any

import lightning as L
import torch
from hydra.utils import instantiate
from lightning.fabric.loggers.csv_logs import CSVLogger
from lightning.pytorch.loggers import WandbLogger
from lightning_utilities import apply_to_collection
from torch import nn
from torchmetrics import MetricCollection
from tqdm import tqdm

from ams_gfn.utils.logging import get_logger, rank_zero_info, rank_zero_warning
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

        metric_collection = instantiate(self.hparams["metrics"])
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

        self.loss_fn = nn.MSELoss(reduction="none")

    def _configure_optimizers(self, model_parameters):
        """Instantiate the optimizer and scheduler from the training config.

        Args:
            model_parameters: Parameters supplied to the configured optimizer.

        Returns:
            A mapping with ``optim`` and ``scheduler`` entries.
        """
        optimizer = instantiate(self.hparams["optimizer"])(params=model_parameters)

        scheduler = instantiate(self.hparams["scheduler"])(optimizer)

        return optimizer, scheduler

    def _train_step(self, model, batch, batch_idx, loss_divisor: int = 1):
        """Run one gradient-updating batch and log its loss.

        Args:
            model: Model that produces predictions from ``batch``.
            batch: Training batch containing the target ``y``.
            batch_idx: Batch index within the current epoch.
            loss_divisor: Number of microbatches in the accumulation window.

        Returns:
            The differentiable loss tensor for this batch.
        """
        output = model(batch)
        per_band_loss = self._per_band_loss(output, batch.y)
        loss = per_band_loss.mean()
        self.fabric.backward(loss / loss_divisor)
        self.train_metric.update(output.detach(), batch.y)
        self._current_train_return = loss.detach()
        log_wandb_metrics(
            self.fabric,
            self._format_band_losses(per_band_loss, prefix="train"),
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
            per_band_loss = self._per_band_loss(output, batch.y)
            loss = per_band_loss.mean()
            self._current_val_return = loss.detach()
            self.valid_metric.update(output, batch.y)
            log_wandb_metrics(
                self.fabric,
                self._format_band_losses(per_band_loss, prefix="val"),
                self.global_step,
            )
        return loss

    def _test_step(self, model, batch, batch_idx):
        """Run inference for one test batch and update test metrics.

        Args:
            model: Model that produces predictions from ``batch``.
            batch: Test batch containing the target ``y``.
            batch_idx: Batch index within the test loader.

        Returns:
            The model output for the batch.
        """
        with torch.no_grad():
            output = model(batch)
            output = output.detach()
            self.test_metric.update(output, batch.y)

        return output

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

        monitor = config["monitor"]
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
            rank_zero_info(
                logger,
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
        if self.log_model is False or not getattr(self.fabric, "is_global_zero", True):
            return
        experiment = getattr(self.wandb_run, "experiment", None)
        if experiment is None or not hasattr(experiment, "log_artifact"):
            return

        run_id = getattr(experiment, "id", None) or "run"
        checkpoint_path = Path(checkpoint_path)
        log_wandb_artifacts(
            self.wandb_run,
            checkpoint_path,
            artifact_name=f"ams-gfn-model-{run_id}",
            artifact_type="model",
            aliases=aliases,
            metadata={
                "checkpoint": checkpoint_path.name,
                "epoch": self.current_epoch,
            },
        )

    def _per_band_loss(
        self, output: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Average element-wise MSE across samples while preserving output bands."""
        elementwise_loss = self.loss_fn(output, target)
        if elementwise_loss.ndim < 2:
            return elementwise_loss.mean().reshape(1)
        sample_dimensions = tuple(range(elementwise_loss.ndim - 1))
        return elementwise_loss.mean(dim=sample_dimensions)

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
        accumulation_steps = int(self.hparams.get("grad_accum_steps", 1))
        if accumulation_steps < 1:
            raise ValueError("grad_accum_steps must be a positive integer")
        total_batches = len(train_loader)

        for batch_idx, batch in enumerate(iterable):
            # Stop when training ends or this epoch reaches its batch limit.
            if self.should_stop:
                break

            window_start = (batch_idx // accumulation_steps) * accumulation_steps
            window_size = min(accumulation_steps, total_batches - window_start)
            should_optim_step = (
                batch_idx + 1
            ) % accumulation_steps == 0 or batch_idx + 1 == total_batches
            if should_optim_step:
                optimizer.step(
                    partial(
                        self._train_step,
                        model=model,
                        batch=batch,
                        batch_idx=batch_idx,
                        loss_divisor=window_size,
                    )
                )

                optimizer.zero_grad()

            else:
                self._train_step(
                    model=model,
                    batch=batch,
                    batch_idx=batch_idx,
                    loss_divisor=window_size,
                )

            # this guard ensures, we only step the scheduler once per global step
            if should_optim_step:
                self._scheduler_step(scheduler)

            # only increase global step if optimizer stepped
            self.global_step += int(should_optim_step)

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

        for batch_idx, batch in enumerate(iterable):
            # Stop when training ends or this epoch reaches its batch limit.
            if self.should_stop:
                break

            self._val_step(model, batch, batch_idx)

            # avoid gradients in stored/accumulated values -> prevents potential OOM
            # out = apply_to_collection(out, torch.Tensor, lambda x: x.detach())

        val_logs = self._collect_and_reset_metrics(self.valid_metric, prefix="val")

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
            ckpt_path: Optional checkpoint directory to restore before testing.

        Returns:
            Predictions stacked across all test batches.
        """
        model.eval()
        state = {"model": model}
        if ckpt_path is not None and os.path.isdir(ckpt_path):
            latest_checkpoint_path = self.get_latest_checkpoint(
                self.hparams["checkpoint_dir"]
            )
            if latest_checkpoint_path is not None:
                self.load(state, latest_checkpoint_path)

        iterable = self._progbar_wrapper(
            test_loader, total=len(test_loader), desc="Testing"
        )
        outputs = []

        for batch_idx, batch in enumerate(iterable):
            out = self._test_step(model, batch, batch_idx)
            out = apply_to_collection(out, torch.Tensor, lambda x: x.detach())
            outputs.append(out)

        predictions = torch.cat(outputs, dim=0)

        test_logs = self._collect_and_reset_metrics(self.test_metric, prefix="test")
        log_wandb_metrics(self.fabric, test_logs)

        return predictions

    def fit(self, model: nn.Module, dataloaders: dict, ckpt_path: str | None = None):
        """Launch Fabric and run the configured training lifecycle.

        Args:
            model: Model to optimize and evaluate.
            dataloaders: Mapping with ``train`` and ``validation`` loaders and,
                when configured, a ``test`` loader.
            ckpt_path: Optional checkpoint directory from which to resume.

        Returns:
            Test predictions when the configured test loop runs, otherwise
            ``None``.
        """
        self.fabric.launch()

        if self.hparams["test"] and "test" not in dataloaders:
            rank_zero_warning("Test data is missing, ignoring config: test: True")

        run_test_loop = "test" in dataloaders and self.hparams["test"]
        max_epochs = self.hparams.get("max_epochs", 150)

        optimizer, scheduler = self._configure_optimizers(model.parameters())
        train_loader, val_loader = self.fabric.setup_dataloaders(
            dataloaders["train"],
            dataloaders["validation"],
            use_distributed_sampler=self.hparams["use_distributed_sampler"],
        )
        if run_test_loop:
            test_loader = self.fabric.setup_dataloaders(dataloaders["test"])
        model, optimizer = self.fabric.setup(model, optimizer)

        state = {"model": model, "optim": optimizer, "scheduler": scheduler}

        if ckpt_path is not None and os.path.isdir(ckpt_path):
            latest_checkpoint_path = self.get_latest_checkpoint(
                self.hparams["checkpoint_dir"]
            )
            if latest_checkpoint_path is not None:
                self.load(state, latest_checkpoint_path)
                # check if we even need to train here
                if self.current_epoch >= max_epochs:
                    self.should_stop = True

        all_models = getattr(self, "log_model", False) == "all"
        last_saved_epoch: int | None = None
        for i in range(max_epochs):
            self._train_loop(model, (optimizer, scheduler), train_loader)
            train_logs = self._collect_and_reset_metrics(
                self.train_metric, prefix="train"
            )
            # updated_val_metric = self._format_wandb(val_metric_epoch, "val")
            log_wandb_metrics(self.fabric, train_logs, self.global_step)

            validation_logs = None
            if (self.current_epoch + 1) % self.hparams["validation_frequency"] == 0:
                validation_logs = self._val_loop(model, val_loader)

            if validation_logs is not None and isinstance(
                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                monitor = self.hparams.get("scheduler_monitor", "val/loss")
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
                    self.hparams["checkpoint_dir"],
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
                self.hparams["checkpoint_dir"], "best_model.ckpt"
            )
            self.fabric.save(best_checkpoint, {"model": model})
            if self.log_model is True or self.log_model == "all":
                self._log_checkpoint_artifact(best_checkpoint, aliases=["best"])
        rank_zero_info(logger, "Training/Validation completed")

        if run_test_loop:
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
        rank_zero_info(logger, f"State restored from {path}")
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
            self.hparams["checkpoint_dir"],
            f"epoch-{self.current_epoch:04d}.ckpt",
        )
        self.fabric.save(
            save_path,
            state,
        )
        rank_zero_info(logger, f"State persisted to {save_path}")

    @staticmethod
    def get_latest_checkpoint(checkpoint_dir: str) -> str | None:
        """Return the lexicographically latest file in a checkpoint directory.

        Args:
            checkpoint_dir: Directory to search for checkpoint files.

        Returns:
            The latest checkpoint path, or ``None`` when the directory is absent
            or empty.
        """
        if not os.path.isdir(checkpoint_dir):
            return None

        items = sorted(os.listdir(checkpoint_dir))

        if not items:
            return None

        return os.path.join(checkpoint_dir, items[-1])
