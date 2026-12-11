"""Build datasets, dataloaders, models, and trainers from Hydra configurations."""

from dataclasses import dataclass

from hydra.utils import instantiate
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.loggers.csv_logs import CSVLogger
from torch import nn
from torch_geometric.loader import DataLoader

from ams_gfn.data import OsirisCircuitDataset, TargetScaler, create_dataloaders
from ams_gfn.training.trainer import Trainer


@dataclass
class TrainingBundle:
    """Container holding the objects assembled for one training run.

    Attributes:
        datasets: Dataset wrapper used to create the training splits.
        dataloaders: Named train, validation, and optional test loaders.
        model: Model instance created from the model configuration.
        trainer: Trainer instance created from the training configuration.
    """

    datasets: OsirisCircuitDataset
    dataloaders: dict[str, DataLoader]
    model: nn.Module
    trainer: Trainer
    target_scaler: TargetScaler | None = None


class TrainingFactory:
    """Construct a complete training bundle from application configuration.

    The factory uses Hydra to instantiate the dataset, model, and trainer.
    Dataloaders are built from the dataset using the batch size and worker
    count in the training configuration. The selected experiment logger is
    passed to the trainer.
    """

    def __init__(
        self,
        data_config: dict,
        model_config: dict,
        training_config: dict,
        wandb_run: WandbLogger | CSVLogger,
    ) -> None:
        """Store the configurations and logger needed to build a training run.

        Args:
            data_config: Hydra configuration for the dataset instance.
            model_config: Hydra configuration for the model instance.
            training_config: Hydra configuration for loader and trainer options.
            wandb_run: W&B or local CSV logger supplied to the configured
                trainer.
        """
        self.data_config = data_config
        self.model_config = model_config
        self.training_config = training_config
        self.wandb_run = wandb_run

    def build(self) -> TrainingBundle:
        """Instantiate and connect all components of the training pipeline.

        Returns:
            A bundle containing the dataset, dataloaders, model, and trainer.
        """
        datasets: OsirisCircuitDataset = instantiate(
            self.data_config, _recursive_=False
        )

        dataloaders = create_dataloaders(
            datasets,
            batch_size=self.training_config["batch_size"],
            num_workers=self.training_config["num_workers"],
        )

        model = instantiate(
            self.model_config,
            num_component_models=datasets.n_components,
            _recursive_=False,
        )

        trainer = instantiate(self.training_config, self.wandb_run, _recursive_=False)

        return TrainingBundle(
            datasets=datasets,
            dataloaders=dataloaders,
            model=model,
            trainer=trainer,
            target_scaler=datasets.scaler,
        )
