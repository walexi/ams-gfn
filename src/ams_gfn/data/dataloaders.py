"""Provide PyTorch data loaders for circuit and graph datasets."""

from torch_geometric.loader import DataLoader


def create_dataloaders(
    dataset_bundle,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create train, validation, and test data loaders for a dataset bundle."""
    return {
        "train": DataLoader(
            dataset_bundle.train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        "validation": DataLoader(
            dataset_bundle.validation,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            dataset_bundle.test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }
