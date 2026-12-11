"""Tests for Hydra-based training-pipeline construction and logger wiring."""

from types import SimpleNamespace
from typing import cast

from lightning.pytorch.loggers import WandbLogger
from torch import nn
from torch_geometric.loader import DataLoader

from ams_gfn.training import factory as factory_module
from ams_gfn.training.factory import TrainingFactory
from ams_gfn.training.trainer import Trainer


def test_build_constructs_and_connects_training_components(
    monkeypatch,
) -> None:
    """Build components from config and pass the logger to the trainer."""
    data_config = {"_target_": "test.Dataset"}
    model_config = {"_target_": "test.Model"}
    training_config = {
        "_target_": "test.Trainer",
        "batch_size": 16,
        "num_workers": 2,
    }
    datasets = cast(
        factory_module.OsirisCircuitDataset,
        SimpleNamespace(n_components=3, scaler=None),
    )
    dataloaders = cast(
        dict[str, DataLoader],
        {"train": object(), "validation": object()},
    )
    model = nn.Identity()
    trainer = cast(Trainer, object())
    wandb_run = cast(WandbLogger, object())
    instantiated = []
    loader_calls = []

    def fake_instantiate(config, *args, **kwargs):
        instantiated.append((config, args, kwargs))
        if config is data_config:
            return datasets
        if config is model_config:
            return model
        return trainer

    def fake_create_dataloaders(dataset_arg, *, batch_size, num_workers):
        loader_calls.append((dataset_arg, batch_size, num_workers))
        return dataloaders

    monkeypatch.setattr(factory_module, "instantiate", fake_instantiate)
    monkeypatch.setattr(factory_module, "create_dataloaders", fake_create_dataloaders)

    bundle = TrainingFactory(
        data_config=data_config,
        model_config=model_config,
        training_config=training_config,
        wandb_run=wandb_run,
    ).build()

    assert bundle.datasets is datasets
    assert bundle.dataloaders is dataloaders
    assert bundle.model is model
    assert bundle.trainer is trainer
    assert bundle.target_scaler is None
    assert loader_calls == [(datasets, 16, 2)]
    assert instantiated == [
        (data_config, (), {"_recursive_": False}),
        (
            model_config,
            (),
            {"num_component_models": 3, "_recursive_": False},
        ),
        (
            training_config,
            (wandb_run,),
            {"_recursive_": False},
        ),
    ]
