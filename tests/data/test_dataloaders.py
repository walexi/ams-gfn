"""Tests for PyTorch Geometric dataloader construction."""

from types import SimpleNamespace

import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torch_geometric.data import HeteroData

from ams_gfn.data.dataloaders import create_dataloaders


def _graphs(count: int, offset: int = 0) -> list[HeteroData]:
    """Create heterogeneous graph samples with identifiable node features."""
    graphs = []
    for index in range(count):
        graph = HeteroData()
        graph["component"].x = torch.tensor(
            [[float(offset + index)]],
            dtype=torch.float,
        )
        graphs.append(graph)
    return graphs


def test_create_dataloaders_returns_all_dataset_splits() -> None:
    """Create train, validation, and test loaders from a dataset bundle."""
    bundle = SimpleNamespace(
        train=_graphs(5),
        validation=_graphs(2, offset=10),
        test=_graphs(2, offset=20),
    )

    loaders = create_dataloaders(bundle, batch_size=2, num_workers=0)

    assert set(loaders) == {"train", "validation", "test"}
    assert all(loader.batch_size == 2 for loader in loaders.values())
    assert all(loader.num_workers == 0 for loader in loaders.values())


def test_create_dataloaders_shuffles_only_training_data() -> None:
    """Use random sampling for training and sequential sampling for evaluation."""
    bundle = SimpleNamespace(
        train=_graphs(3),
        validation=_graphs(3, offset=10),
        test=_graphs(3, offset=20),
    )

    loaders = create_dataloaders(bundle, batch_size=2)

    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert isinstance(loaders["validation"].sampler, SequentialSampler)
    assert isinstance(loaders["test"].sampler, SequentialSampler)


def test_create_dataloaders_batches_heterogeneous_graphs() -> None:
    """Batch graph samples while preserving their node type and features."""
    bundle = SimpleNamespace(
        train=_graphs(5),
        validation=_graphs(2, offset=10),
        test=_graphs(2, offset=20),
    )

    loaders = create_dataloaders(bundle, batch_size=2)
    batches = list(loaders["train"])

    assert len(batches) == 3
    assert [batch["component"].x.size(0) for batch in batches] == [2, 2, 1]
    assert [batch["component"].batch.tolist() for batch in batches] == [
        [0, 1],
        [0, 1],
        [0],
    ]
