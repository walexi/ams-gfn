"""PyG graph datasets and preprocessing utilities for OSIRIS circuit data."""

import logging
import os.path as osp
from collections.abc import Callable
from logging import Logger
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import pandas as pd
import torch
import torch_geometric.transforms as T
from sklearn.model_selection import train_test_split
from torch_geometric.data import Dataset
from torch_geometric.data.hetero_data import HeteroData

from ams_gfn.data.builders.circuit import build_circuit
from ams_gfn.data.constants import PEX_LOG10_FLOOR
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import MissingValuePolicy
from ams_gfn.data.target_scaler import TargetScaler
from ams_gfn.utils import load_yaml
from ams_gfn.utils.files import atomic_save, hash_filename
from ams_gfn.utils.logging import get_logger, rank_zero_log

logger: Logger = get_logger(__name__)

CircuitFamily: TypeAlias = Literal[
    "ahuja_ota", "five_transistors_ota", "miller_ota", "ota_ff", "ota_lpf"
]


class CircuitGraphDataset(Dataset):
    """Build and save PyG circuit graphs from rows in a summary table.

    Each row must contain ``id``, ``netlist_member``, ``layout_member``, and
    ``pex_score``. Graph files are named using a hash of the row ID. When PEX
    scores are present, their third column contains per-band RMSE values in
    volts, stored as log10 values in the graph's ``y`` attribute.
    """

    def __init__(
        self,
        root: str | Path,
        table: pd.DataFrame,
        components_model_vocab: dict[str, int],
        *,
        proximity_radius_um: float = 15,
        missing_value_policy: MissingValuePolicy | str = MissingValuePolicy.MASK,
        include_masks: bool = True,
        transform: Callable[[HeteroData], Any] | None = None,
        pre_transform: Callable[[HeteroData], HeteroData] | None = None,
        force_reload: bool = True,
        target_scaler: TargetScaler | None = None,
        scale_target: bool = True,
    ) -> None:
        """Create graph samples from rows in ``table``.

        Args:
            root: Root directory where processed graph samples are stored.
            table: DataFrame containing one circuit sample per row. It must
                include ``id``, ``netlist_member``, ``layout_member``, and
                ``pex_score``. Column index 2 of each ``pex_score`` row provides
                a frequency-band RMSE value in volts. When present, each graph
                stores its log10 PEX scores as the graph-level target ``y``.
            components_model_vocab: Mapping from component model names to
                vocabulary indices.
            proximity_radius_um: Maximum layout proximity distance in micrometers
                used when building each circuit graph.
            missing_value_policy: Policy for handling missing values in circuit data.
            include_masks: Whether to include missing-value masks in graph features.
            transform: Lazy transform applied when a graph is retrieved.
            pre_transform: Transform applied before saving each processed graph.
            force_reload: Rebuild processed files instead of reusing them. When
                false, reuse is based on the existence of files named by row ID;
                changes to source data or settings are not detected.
            target_scaler: Scaler for graph-level targets. If None, no scaling
                is applied.
            scale_target: Whether to scale the target using the provided target_scaler.

        Raises:
            ValueError: If any required graph-processing column is missing.
        """
        self.root = Path(root)
        self.table = table.reset_index(drop=True).copy()
        self.components_model_vocab: dict[str, int] = components_model_vocab
        self.proximity_radius_um: float = proximity_radius_um
        self.missing_value_policy = MissingValuePolicy(missing_value_policy)
        self.include_masks: bool = include_masks

        if target_scaler is not None and not isinstance(target_scaler, TargetScaler):
            raise TypeError("target_scaler must be a TargetScaler or None.")

        self.target_scaler = target_scaler
        self.scale_target = scale_target

        required_columns = {"id", "netlist_member", "layout_member", "pex_score"}
        missing_columns = required_columns.difference(self.table.columns)
        if missing_columns:
            raise ValueError(
                "Dataset table is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        logger.info(
            "Initializing graph dataset with %d rows at root %s",
            len(self.table),
            root,
        )

        super().__init__(
            str(root),
            transform=transform,
            pre_transform=pre_transform,
            force_reload=force_reload,
        )

    def fit_target_scaler(self, targets: torch.Tensor) -> TargetScaler:
        """Fit the target scaler using the targets from the training set.

        Args:
            targets (torch.Tensor): The target values from the training set,
            expected to be a 2D tensor with 3 columns.

        Returns:
            TargetScaler: The fitted target scaler instance.
        """
        if targets.ndim != 2 or targets.shape[1] != 3:
            raise ValueError("targets must be a 2-dimensional tensor with 3 columns.")

        if self.target_scaler is None:
            self.target_scaler = TargetScaler().fit(targets)
            self.scale_target = True
        return self.target_scaler

    @property
    def processed_file_names(self) -> list[str]:
        """Return one hashed-ID graph filename per table row for PyG's check."""
        return [
            f"{hash_filename(row.id)}.pt" for row in self.table.itertuples(index=False)
        ]  # type: ignore

    def process(self) -> None:
        """Build and save each row's graph, including log10 PEX scores when present."""
        rank_zero_log(
            logger,
            logging.INFO,
            "Processing %d circuit rows into %s",
            len(self.table),
            self.processed_dir,
        )
        converter = CircuitHeteroDataConverter(
            self.components_model_vocab,
            missing_value_policy=self.missing_value_policy,
            include_masks=self.include_masks,
        )
        processed_count = 0
        data_root = Path(self.root).parent
        for row_idx, row in enumerate(self.table.itertuples(index=False)):
            spice_file: Path = data_root / str(row.netlist_member)  # ty: ignore[missing-attribute]
            gdsii_file: Path = data_root / str(row.layout_member)  # ty: ignore[missing-attribute]
            rank_zero_log(
                logger,
                logging.DEBUG,
                "Processing row %d: SPICE=%s, GDSII=%s",
                row_idx,
                spice_file,
                gdsii_file,
            )
            try:
                circuit = build_circuit(
                    spice_file, gdsii_file, self.proximity_radius_um
                )
                circuit_graph = converter.convert(circuit)

                pex_scores: list[list] = getattr(row, "pex_score", [])
                if pex_scores is None or (
                    np.isscalar(pex_scores) and pd.isna(pex_scores)
                ):
                    target = None
                else:
                    # ensure pex_scores is a list of 3-element lists
                    pex_scores_arr = np.asarray(
                        [list(band) for band in pex_scores], dtype=float
                    )
                    if pex_scores_arr.ndim != 2 or pex_scores_arr.shape[1] != 3:
                        raise ValueError(
                            "Expected pex_score rows of 3 values, "
                            f"got {pex_scores_arr.shape}"
                        )
                    values = torch.tensor(
                        pex_scores_arr[:, 2], dtype=torch.float
                    ).unsqueeze(0)
                    target = torch.log1p(values.clamp(min=PEX_LOG10_FLOOR))
            except Exception:
                rank_zero_log(
                    logger, logging.ERROR, "Failed to process dataset row %d", row_idx
                )
                raise

            if target is not None:
                circuit_graph.y = target

            if self.pre_transform is not None:
                circuit_graph = self.pre_transform(circuit_graph)

            path = osp.join(self.processed_dir, f"{hash_filename(row.id)}.pt")  # type: ignore
            atomic_save(circuit_graph, torch.save, path)
            processed_count += 1

        rank_zero_log(
            logger, logging.INFO, "Processed %d circuit graphs", processed_count
        )

    def len(self) -> int:
        """Return the number of graph samples."""
        return len(self.table)

    def get(self, idx: int) -> HeteroData:
        """Return one graph sample by integer index."""
        filename = osp.join(
            self.processed_dir, f"{hash_filename(self.table.iloc[idx].id)}.pt"
        )
        graph = torch.load(filename, weights_only=False)

        if self.target_scaler is not None and graph.y is not None and self.scale_target:
            graph.y = self.target_scaler.scale(graph.y)
        return graph


class OsirisCircuitDataset:
    """Load OSIRIS and create train, validation, and test graph datasets.

    This wrapper reads an OSIRIS parquet summary, splits it, and initializes one
    :class:`CircuitGraphDataset` for each split. The summary uses
    ``circuit_family`` for stratification and must include ``id``,
    ``netlist_member``, ``layout_member``, and ``pex_score``. Rows with missing
    values are dropped before splitting.
    """

    def __init__(
        self,
        root: str,
        src: str,
        summary_filename: str,
        components_model_vocab_filename: str,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.1,
        split_seed: int = 42,
        validation_seed: int = 43,
        limit: float | None = None,
        circuit_family: CircuitFamily | None = None,
        proximity_radius_um: float = 15,
        missing_value_policy: MissingValuePolicy | str = MissingValuePolicy.MASK,
        include_masks: bool = True,
        transform: Callable[[HeteroData], Any] | None = None,
        force_reload: bool = True,
        scale_target: bool = True,
    ) -> None:
        """Load OSIRIS and initialize graph datasets for each split.

        Args:
            root: Path substituted for ``$root`` in ``src``.
            src: OSIRIS source directory; any ``$root`` placeholder is replaced
                with ``root``.
            summary_filename: Parquet summary containing circuit-family,
                file-member, and PEX-score columns.
            components_model_vocab_filename: YAML file mapping component
                model names to vocabulary indices.
            test_fraction: Fraction of unique netlists reserved for testing.
            validation_fraction: Fraction of remaining unique netlists reserved
                for validation.
            split_seed: Seed for the reproducible train/test shuffle.
            validation_seed: Seed for the reproducible train/validation shuffle.
            limit: Optional fraction of rows to retain before grouping and splitting.
            circuit_family: Optional circuit family to include in the dataset.
            proximity_radius_um: Maximum layout proximity distance in
                micrometers used when building each circuit graph.
            missing_value_policy: Policy for handling missing circuit values.
            include_masks: Whether to include masks for missing values.
            transform: Lazy PyG transform applied to retrieved graphs.
            force_reload: Rebuild each split instead of reusing processed files.
                When false, file existence is checked by row ID only.
            scale_target: Whether to scale the target values using the target scaler.

        Raises:
            ValueError: If either split fraction is outside its valid range or
                fewer than three rows remain, or required graph-processing
                columns are missing.
        """
        missing_value_policy = MissingValuePolicy(missing_value_policy)
        data_path = src.replace("$root", root)
        file_path = osp.join(data_path, summary_filename)
        rank_zero_log(
            logger, logging.INFO, "Loading OSIRIS summary table from %s", file_path
        )
        table = pd.read_parquet(file_path)
        # table drop nans or none
        table = table.dropna()
        rank_zero_log(
            logger, logging.DEBUG, "Loaded OSIRIS summary with %d rows", len(table)
        )
        if "pex_score" in table.columns:
            unlabelled = table["pex_score"].isna()
            if unlabelled.any():
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "Dropping %d OSIRIS rows without a PEX score",
                    unlabelled.sum(),
                )
                table = table[~unlabelled].reset_index(drop=True)
        rank_zero_log(
            logger,
            logging.INFO,
            "Loading component model vocabulary from %s",
            components_model_vocab_filename,
        )
        components_model_vocab = load_yaml(
            osp.join(data_path, components_model_vocab_filename)
        )
        rank_zero_log(
            logger,
            logging.DEBUG,
            "Loaded component model vocabulary with %d entries",
            len(components_model_vocab),
        )

        self.n_components = len(components_model_vocab)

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
            osp.join(data_path, "train"),
            train_table,
            components_model_vocab,
            transform=transform,
            proximity_radius_um=proximity_radius_um,
            missing_value_policy=missing_value_policy,
            include_masks=include_masks,
            pre_transform=T.NormalizeFeatures(),
            force_reload=force_reload,
        )
        if scale_target:
            train_targets = torch.cat([graph.y for graph in self.train], dim=0)
            scaler = self.train.fit_target_scaler(train_targets)
        else:
            scaler = None

        self.validation = CircuitGraphDataset(
            osp.join(data_path, "val"),
            validation_table,
            components_model_vocab,
            transform=transform,
            proximity_radius_um=proximity_radius_um,
            missing_value_policy=missing_value_policy,
            include_masks=include_masks,
            pre_transform=T.NormalizeFeatures(),
            force_reload=force_reload,
            target_scaler=scaler,
            scale_target=scale_target,
        )
        self.test = CircuitGraphDataset(
            osp.join(data_path, "test"),
            test_table,
            components_model_vocab,
            transform=transform,
            proximity_radius_um=proximity_radius_um,
            missing_value_policy=missing_value_policy,
            include_masks=include_masks,
            pre_transform=T.NormalizeFeatures(),
            force_reload=force_reload,
            target_scaler=scaler,
            scale_target=scale_target,
        )

        self.scaler = scaler

        rank_zero_log(
            logger,
            logging.INFO,
            "Initialized OSIRIS splits: train=%d, validation=%d, test=%d",
            len(train_table),
            len(validation_table),
            len(test_table),
        )


def _split_osiris_table(
    table: pd.DataFrame,
    test_fraction: float,
    validation_fraction: float,
    split_seed: int,
    validation_seed: int,
    *,
    limit: float | None = None,
    circuit_family: CircuitFamily | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split an OSIRIS table into train, validation, and test partitions.

    Rows are grouped by ``netlist_member`` so variants of a netlist stay in
    one partition. The test set is split from unique netlists first, then the
    validation set is split from the remainder. Both splits are stratified by
    circuit family; fractions therefore apply to netlists, not rows.

    Args:
        table: OSIRIS rows to split, including ``netlist_member`` and
            ``circuit_family``.
        test_fraction: Fraction of unique netlists reserved for the test set.
        validation_fraction: Fraction of remaining unique netlists reserved for
            validation.
        split_seed: Seed for the train/test split.
        validation_seed: Seed for the train/validation split.
        limit: Optional fraction of the table to retain before splitting.
        circuit_family: Optional family used to filter rows before splitting.

    Returns:
        The training, validation, and test tables, in that order.

    Raises:
        ValueError: If a split fraction is outside ``(0, 1)``, too few rows or
            unique netlists remain, a netlist spans multiple families, or the
            groups cannot be stratified with the requested split sizes.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if circuit_family is not None:
        rank_zero_log(
            logger,
            logging.INFO,
            "Filtering OSIRIS table to circuit family %s",
            circuit_family,
        )
        table = table[table["circuit_family"] == circuit_family]
        table = table.reset_index(drop=True)
        if len(table) < 3:
            raise ValueError("At least three rows are required for three splits")

    if limit is not None:
        rank_zero_log(
            logger,
            logging.INFO,
            "Limiting OSIRIS table to a %.2f fraction before splitting",
            limit,
        )
        table, _ = train_test_split(
            table,
            train_size=limit,
            stratify=table["circuit_family"],
            random_state=split_seed,
        )
        table = table.reset_index(drop=True)

    if len(table) < 3:
        raise ValueError("At least three rows are required for three splits")

    group_families = table.groupby("netlist_member")["circuit_family"].nunique()
    if group_families.gt(1).any():
        raise ValueError("Each netlist_member must belong to one circuit_family")
    group_table = table.drop_duplicates("netlist_member")[
        ["netlist_member", "circuit_family"]
    ]
    if len(group_table) < 3:
        raise ValueError("At least three unique netlists are required for three splits")

    train_validation_members, test_members = train_test_split(
        group_table["netlist_member"],
        test_size=test_fraction,
        stratify=group_table["circuit_family"],
        random_state=split_seed,
    )
    train_validation_groups = group_table[
        group_table["netlist_member"].isin(train_validation_members)
    ]
    train_members, validation_members = train_test_split(
        train_validation_groups["netlist_member"],
        test_size=validation_fraction,
        stratify=train_validation_groups["circuit_family"],
        random_state=validation_seed,
    )

    train_table = table[table["netlist_member"].isin(train_members)]
    validation_table = table[table["netlist_member"].isin(validation_members)]
    test_table = table[table["netlist_member"].isin(test_members)]

    train_table = train_table.reset_index(drop=True)
    validation_table = validation_table.reset_index(drop=True)
    test_table = test_table.reset_index(drop=True)

    rank_zero_log(
        logger,
        logging.DEBUG,
        "OSIRIS split sizes: train=%d, validation=%d, test=%d",
        len(train_table),
        len(validation_table),
        len(test_table),
    )

    return train_table, validation_table, test_table
