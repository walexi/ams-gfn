"""Define PyTorch Geometric datasets and dataset preprocessing utilities."""

import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeAlias

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Dataset
from torch_geometric.data.hetero_data import HeteroData

from ams_gfn.data.builders.circuit import build_circuit
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter

CircuitFamily: TypeAlias = Literal[
    "ahuja_ota", "five_transistors_ota", "miller_ota", "ota_ff", "ota_lpf"
]


class CircuitGraphDataset(Dataset):
    """Represent a pandas table as an in-memory PyG graph dataset.

    The graph-building callback keeps this base class independent of any
    particular circuit file format or dataset source.
    """

    def __init__(
        self,
        root,
        table: pd.DataFrame,
        *,
        proximity_radius_um: float = 15,
        transform: Callable[[HeteroData], Any] | None = None,
        pre_transform: Callable[[HeteroData], HeteroData] | None = None,
        pre_filter: Callable[[HeteroData], bool] | None = None,
    ) -> None:
        """Create graph samples from rows in ``table``.

        Args:
            root: Root directory where processed graph samples are stored.
            table: DataFrame containing one circuit sample per row.
            proximity_radius_um: Maximum layout proximity distance in micrometers
                used when building each circuit graph.
            graph_builder: Function converting one DataFrame row to a graph.
            transform: Lazy transform applied when a graph is retrieved.
            pre_transform: Transform applied once during initialization.
            pre_filter: Predicate selecting graphs during initialization.
        """
        self.table = table.reset_index(drop=True).copy()
        self.proximity_radius_um: float = proximity_radius_um

        super().__init__(
            root,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
        )

    @property
    def processed_file_names(self) -> list[str]:
        """Return the filenames used to store processed graph samples."""
        return [f"data_{idx}.pt" for idx in range(len(self.table))]

    def process(self):
        """Build and save graph samples in the processed dataset directory."""
        idx = 0
        for row in self.table.itertuples(index=False):
            spice_file: Path = Path(row.netlist_member)  # ty: ignore[missing-attribute]
            gsdii_file: Path = Path(row.layout_member)  # ty: ignore[missing-attribute]
            circuit = build_circuit(spice_file, gsdii_file, self.proximity_radius_um)
            circuit_graph = CircuitHeteroDataConverter().convert(circuit)

            if self.pre_filter is not None and not self.pre_filter(circuit_graph):
                continue

            if self.pre_transform is not None:
                circuit_graph = self.pre_transform(circuit_graph)

            torch.save(circuit_graph, osp.join(self.processed_dir, f"data_{idx}.pt"))
            idx += 1

    def len(self) -> int:
        """Return the number of graph samples."""
        return len(list(Path(self.processed_dir).glob("data_*.pt")))

    def get(self, idx: int) -> HeteroData:
        """Return one graph sample by integer index."""
        data = torch.load(
            osp.join(self.processed_dir, f"data_{idx}.pt"),
            weights_only=False,
        )
        return data


class OsirisCircuitDataset:
    """Load OSIRIS and create train, validation, and test graph datasets.

    This wrapper owns the split tables and initializes one
    :class:`CircuitGraphDataset` for each split. The Hugging Face table is
    loaded with ``load_dataset(..., split="full")`` and converted to pandas
    before splitting.
    """

    def __init__(
        self,
        root: str,
        src: str,
        summary_filename: str,
        *,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.1,
        split_seed: int = 42,
        validation_seed: int = 43,
        limit: float | None = None,
        circuit_family: CircuitFamily | None = None,
        transform: Callable[[HeteroData], Any] | None = None,
    ) -> None:
        """Load OSIRIS and initialize graph datasets for each split.

        Args:
            graph_builder: Function converting one OSIRIS row to a graph.
            root: Optional local root retained for future artifact resolution.
            src: Dataset source path, with ``$root`` expanded to ``root``.
            summary_filename: Parquet file containing the OSIRIS summary table.
            test_fraction: Fraction reserved for the deterministic test split.
            validation_fraction: Fraction of the training pool used for
                validation.
            split_seed: Seed for the reproducible train/test shuffle.
            validation_seed: Seed for the reproducible train/validation shuffle.
            limit: Optional fraction of the table to retain before splitting.
            circuit_family: Optional circuit family to include in the dataset.
            transform: Lazy PyG transform applied to retrieved graphs.

        Raises:
            ValueError: If either split fraction is outside its valid range or
                leaves no training samples.
        """
        data_path = src.replace("$root", root)
        file_path = osp.join(data_path, summary_filename)
        table = pd.read_parquet(file_path)

        train_table, validation_table, test_table = _split_osiris_table(
            table,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            split_seed=split_seed,
            validation_seed=validation_seed,
            limit=limit,
            circuit_family=circuit_family,
        )

        self.train = CircuitGraphDataset(
            data_path,
            train_table,
            transform=transform,
        )
        self.validation = CircuitGraphDataset(
            data_path,
            validation_table,
            transform=transform,
        )
        self.test = CircuitGraphDataset(
            data_path,
            test_table,
            transform=transform,
        )


def _split_osiris_table(
    table: pd.DataFrame,
    *,
    test_fraction: float,
    validation_fraction: float,
    split_seed: int,
    validation_seed: int,
    limit: float | None = None,
    circuit_family: CircuitFamily | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split an OSIRIS table into train, validation, and test tables."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(table) < 3:
        raise ValueError("At least three rows are required for three splits")

    if circuit_family is not None:
        table = table[table["circuit_family"] == circuit_family]
        table = table.reset_index(drop=True)

    if limit is not None:
        table, _ = train_test_split(
            table, train_size=limit, stratify=table["circuit_family"], random_state=123
        )
        table.reset_index(drop=True, inplace=True)

    train_table, test_table = train_test_split(
        table,
        test_size=test_fraction,
        stratify=table["circuit_family"],
        random_state=split_seed,
    )

    train_table, validation_table = train_test_split(
        train_table,
        test_size=validation_fraction,
        stratify=train_table["circuit_family"],
        random_state=validation_seed,
    )

    train_table.reset_index(drop=True, inplace=True)
    validation_table.reset_index(drop=True, inplace=True)
    test_table.reset_index(drop=True, inplace=True)

    return train_table, validation_table, test_table
