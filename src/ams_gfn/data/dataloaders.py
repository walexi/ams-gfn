"""Provide PyTorch data loaders for circuit and graph datasets."""

import logging
from logging import Logger

from torch_geometric.loader import DataLoader

from ams_gfn.utils.logging import (
    get_logger,
    rank_zero_log,
)

logger: Logger = get_logger(__name__)


def create_dataloaders(
    dataset_bundle,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create train, validation, and test data loaders for a dataset bundle."""
    rank_zero_log(
        logger,
        logging.INFO,
        "Creating data loaders: train=%d, validation=%d, test=%d, "
        "batch_size=%d, num_workers=%d",
        len(dataset_bundle.train),
        len(dataset_bundle.validation),
        len(dataset_bundle.test),
        batch_size,
        num_workers,
    )
    if batch_size <= 0:
        rank_zero_log(
            logger,
            logging.ERROR,
            "batch_size must be positive; received %d",
            batch_size,
        )
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        rank_zero_log(
            logger,
            logging.ERROR,
            "num_workers cannot be negative; received %d",
            num_workers,
        )
        raise ValueError("num_workers cannot be negative")

    loaders = {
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
    rank_zero_log(
        logger, logging.DEBUG, "Created data loaders with keys: %s", tuple(loaders)
    )
    return loaders
