"""PyG graph datasets and preprocessing utilities for OSIRIS circuit data."""

import hashlib
import json
import os
import os.path as osp
import tempfile
import uuid
from collections.abc import Callable
from logging import Logger
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Dataset
from torch_geometric.data.hetero_data import HeteroData

from ams_gfn.data.builders.circuit import build_circuit
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import MissingValuePolicy
from ams_gfn.utils import load_yaml
from ams_gfn.utils.logging import (
    get_logger,
    rank_zero_debug,
    rank_zero_exception,
    rank_zero_info,
    rank_zero_warning,
)

logger: Logger = get_logger(__name__)

CircuitFamily: TypeAlias = Literal[
    "ahuja_ota", "five_transistors_ota", "miller_ota", "ota_ff", "ota_lpf"
]


# PEX values span roughly 1e-10 to 1, so targets are stored as log10. The floor
# keeps a zero score finite; it sits below the smallest value in OSIRIS (3e-10).
PEX_LOG10_FLOOR = 1e-12


def _pex_target(pex_score: Any) -> torch.Tensor | None:
    """Convert one row's PEX scores to a log10 graph-level target.

    ``pex_score`` holds one ``[band_start, band_end, pex_value]`` row per
    frequency band. Only the PEX values are kept; the band bounds are sample
    indices that differ between circuit families. Scores are RMSE values in
    volts; convert a target or prediction back to volts with ``10 ** value``.

    Args:
        pex_score: Nested ``pex_score`` cell from the OSIRIS summary table, or a
            missing value.

    Returns:
        A ``[1, number_of_bands]`` tensor of log10 PEX scores, or ``None`` if
        the row has no score. Zero scores are floored to keep the target finite.
    """
    if pex_score is None or (np.isscalar(pex_score) and pd.isna(pex_score)):
        return None
    try:
        bands = np.asarray([list(band) for band in pex_score], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected pex_score rows of 3 values") from exc
    if bands.ndim != 2 or bands.shape[1] != 3:
        raise ValueError(f"Expected pex_score rows of 3 values, got {bands.shape}")
    values = torch.tensor(bands[:, 2], dtype=torch.float).unsqueeze(0)
    return torch.log10(values.clamp(min=PEX_LOG10_FLOOR))


class CircuitGraphDataset(Dataset):
    """Build and cache PyG circuit graphs from rows in a summary table.

    Each row must contain ``netlist_member``, ``layout_member``, and
    ``pex_score``. The third value of each frequency-band row is the RMSE score
    in volts; the graph stores its log10 as the corresponding value in ``y``.
    """

    def __init__(
        self,
        root: str | Path,
        table: pd.DataFrame,
        components_model_vocab: dict[str, int],
        *,
        proximity_radius_um: float = 15,
        missing_value_policy: MissingValuePolicy = MissingValuePolicy.MASK,
        include_masks: bool = True,
        transform: Callable[[HeteroData], Any] | None = None,
        pre_transform: Callable[[HeteroData], HeteroData] | None = None,
        pre_filter: Callable[[HeteroData], bool] | None = None,
        cache_dir: str | Path | None = None,
        cache_tag: str = "1",
    ) -> None:
        """Create graph samples from rows in ``table``.

        Args:
            root: Root directory where processed graph samples are stored.
            table: DataFrame containing one circuit sample per row. It must
                include ``netlist_member``, ``layout_member``, and ``pex_score``.
                Column index 2 of each ``pex_score`` row provides a frequency-
                band RMSE value in volts. Each graph stores its log10 PEX scores
                as the graph-level target ``y``.
            components_model_vocab: Mapping from component model names to
                vocabulary indices.
            proximity_radius_um: Maximum layout proximity distance in micrometers
                used when building each circuit graph.
            missing_value_policy: Policy for handling missing values in circuit data.
            include_masks: Whether to include missing-value masks in graph features.
            transform: Lazy transform applied when a graph is retrieved.
            pre_transform: Transform applied once during initialization.
            pre_filter: Predicate selecting graphs during initialization.
            cache_dir: Optional directory for processed graphs, separate from
                the source files.
            cache_tag: Change this when source files or preprocessing code
                change without changing the table or other configuration.

        Raises:
            ValueError: If any required graph-processing column is missing.
        """
        self.root = Path(root)
        self.table = table.reset_index(drop=True).copy()
        self.components_model_vocab: dict[str, int] = components_model_vocab
        self.proximity_radius_um: float = proximity_radius_um
        self.missing_value_policy: MissingValuePolicy = missing_value_policy
        self.include_masks: bool = include_masks
        required_columns = {"netlist_member", "layout_member", "pex_score"}
        missing_columns = required_columns.difference(self.table.columns)
        if missing_columns:
            raise ValueError(
                "Dataset table is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        digest = hashlib.sha256()
        settings = {
            "cache_tag": cache_tag,
            "source_dir": str(Path(root).parent.resolve()),
            "components_model_vocab": components_model_vocab,
            "proximity_radius_um": proximity_radius_um,
            "missing_value_policy": missing_value_policy,
            "include_masks": include_masks,
        }
        digest.update(json.dumps(settings, sort_keys=True).encode())
        for row in self.table.itertuples(index=False):
            target = _pex_target(row.pex_score)
            sample = [
                str(row.netlist_member),
                str(row.layout_member),
                None if target is None else target.tolist(),
            ]
            digest.update(json.dumps(sample, separators=(",", ":")).encode())
        # Arbitrary callbacks cannot be fingerprinted reliably.
        if pre_filter is not None or pre_transform is not None:
            digest.update(uuid.uuid4().bytes)
        cache_parent = (
            str(cache_dir)
            if cache_dir is not None
            else osp.join(str(root), "processed")
        )
        self._processed_dir = osp.join(cache_parent, digest.hexdigest())

        rank_zero_info(
            logger,
            "Initializing graph dataset with %d rows at root %s",
            len(self.table),
            root,
        )

        super().__init__(
            str(root),
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
        )
        with open(self.processed_paths[0], encoding="utf-8") as manifest:
            count = json.load(manifest)["count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"Invalid graph cache count in {self.processed_paths[0]}")
        self._processed_count = count

    @property
    def processed_dir(self) -> str:
        """Return the cache directory for this exact dataset configuration."""
        return self._processed_dir

    @property
    def processed_file_names(self) -> list[str]:
        """Return the manifest written only after processing completes."""
        return ["manifest.json"]

    def process(self) -> None:
        """Build and save graphs with log10 PEX scores in ``y``."""
        rank_zero_info(
            logger,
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
            rank_zero_debug(
                logger,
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
                target = _pex_target(getattr(row, "pex_score", None))
            except Exception:
                rank_zero_exception(logger, "Failed to process dataset row %d", row_idx)
                raise

            if target is not None:
                circuit_graph.y = target

            if self.pre_filter is not None and not self.pre_filter(circuit_graph):
                rank_zero_debug(logger, "Filtered out dataset row %d", row_idx)
                continue

            if self.pre_transform is not None:
                circuit_graph = self.pre_transform(circuit_graph)

            path = osp.join(self.processed_dir, f"data_{processed_count}.pt")
            with tempfile.NamedTemporaryFile(
                dir=self.processed_dir, delete=False
            ) as tmp:
                temporary_path = tmp.name
                try:
                    torch.save(circuit_graph, tmp)
                    tmp.close()
                    os.replace(temporary_path, path)
                finally:
                    if osp.exists(temporary_path):
                        os.unlink(temporary_path)
            processed_count += 1
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.processed_dir, delete=False
        ) as tmp:
            temporary_path = tmp.name
            try:
                json.dump({"count": processed_count}, tmp)
                tmp.close()
                os.replace(temporary_path, self.processed_paths[0])
            finally:
                if osp.exists(temporary_path):
                    os.unlink(temporary_path)
        rank_zero_info(logger, "Processed %d circuit graphs", processed_count)

    def len(self) -> int:
        """Return the number of graph samples."""
        return self._processed_count

    def get(self, idx: int) -> HeteroData:
        """Return one graph sample by integer index."""
        rank_zero_debug(logger, "Loading processed graph at index %d", idx)
        data = torch.load(
            osp.join(self.processed_dir, f"data_{idx}.pt"),
            weights_only=False,
        )
        return data


class OsirisCircuitDataset:
    """Load OSIRIS and create train, validation, and test graph datasets.

    This wrapper reads an OSIRIS parquet summary, splits it, and initializes one
    :class:`CircuitGraphDataset` for each split. Each split uses a separate
    cache directory to prevent processed graphs from different splits from
    sharing files. The summary uses ``circuit_family`` for stratification and
    must include ``netlist_member``, ``layout_member``, and ``pex_score``.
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
        missing_value_policy: MissingValuePolicy = MissingValuePolicy.MASK,
        include_masks: bool = True,
        transform: Callable[[HeteroData], Any] | None = None,
        cache_dir: str | None = None,
        cache_tag: str = "1",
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
            test_fraction: Fraction reserved for the deterministic test split.
            validation_fraction: Fraction of the training pool used for
                validation.
            split_seed: Seed for the reproducible train/test shuffle.
            validation_seed: Seed for the reproducible train/validation shuffle.
            limit: Optional fraction of the table to retain before splitting.
            circuit_family: Optional circuit family to include in the dataset.
            proximity_radius_um: Maximum layout proximity distance in
                micrometers used when building each circuit graph.
            missing_value_policy: Policy for handling missing circuit values.
            include_masks: Whether to include masks for missing values.
            transform: Lazy PyG transform applied to retrieved graphs.
            cache_dir: Optional parent directory for the three graph caches.
            cache_tag: Change this after modifying source files or preprocessing
                code without changing the table or other configuration.

        Raises:
            ValueError: If either split fraction is outside its valid range or
                fewer than three rows remain, or required graph-processing
                columns are missing.
        """
        data_path = src.replace("$root", root)
        file_path = osp.join(data_path, summary_filename)
        rank_zero_info(logger, "Loading OSIRIS summary table from %s", file_path)
        table = pd.read_parquet(file_path)
        # table drop nans or none
        table = table.dropna()
        rank_zero_debug(logger, "Loaded OSIRIS summary with %d rows", len(table))
        if "pex_score" in table.columns:
            unlabelled = table["pex_score"].isna()
            if unlabelled.any():
                rank_zero_warning(
                    logger,
                    "Dropping %d OSIRIS rows without a PEX score",
                    unlabelled.sum(),
                )
                table = table[~unlabelled].reset_index(drop=True)
        rank_zero_info(
            logger,
            "Loading component model vocabulary from %s",
            components_model_vocab_filename,
        )
        components_model_vocab = load_yaml(
            osp.join(data_path, components_model_vocab_filename)
        )
        rank_zero_debug(
            logger,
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
            cache_dir=osp.join(cache_dir, "train") if cache_dir is not None else None,
            cache_tag=cache_tag,
        )
        self.validation = CircuitGraphDataset(
            osp.join(data_path, "val"),
            validation_table,
            components_model_vocab,
            transform=transform,
            proximity_radius_um=proximity_radius_um,
            missing_value_policy=missing_value_policy,
            include_masks=include_masks,
            cache_dir=osp.join(cache_dir, "val") if cache_dir is not None else None,
            cache_tag=cache_tag,
        )
        self.test = CircuitGraphDataset(
            osp.join(data_path, "test"),
            test_table,
            components_model_vocab,
            transform=transform,
            proximity_radius_um=proximity_radius_um,
            missing_value_policy=missing_value_policy,
            include_masks=include_masks,
            cache_dir=osp.join(cache_dir, "test") if cache_dir is not None else None,
            cache_tag=cache_tag,
        )
        rank_zero_info(
            logger,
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

    The test set is split from the full table first. The validation set is
    then split from the remaining training pool. Both splits are stratified by
    circuit family and use their respective seeds.

    Args:
        table: OSIRIS rows to split, including ``circuit_family``.
        test_fraction: Fraction reserved for the test set.
        validation_fraction: Fraction of the remaining pool reserved for
            validation.
        split_seed: Seed for the train/test split.
        validation_seed: Seed for the train/validation split.
        limit: Optional fraction of the table to retain before splitting.
        circuit_family: Optional family used to filter rows before splitting.

    Returns:
        The training, validation, and test tables, in that order.

    Raises:
        ValueError: If either split fraction is outside ``(0, 1)`` or fewer
            than three rows remain after filtering.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if circuit_family is not None:
        rank_zero_info(
            logger, "Filtering OSIRIS table to circuit family %s", circuit_family
        )
        table = table[table["circuit_family"] == circuit_family]
        table = table.reset_index(drop=True)
        if len(table) < 3:
            raise ValueError("At least three rows are required for three splits")

    if limit is not None:
        rank_zero_info(
            logger, "Limiting OSIRIS table to a %.2f fraction before splitting", limit
        )
        table, _ = train_test_split(
            table, train_size=limit, stratify=table["circuit_family"], random_state=123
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

    rank_zero_debug(
        logger,
        "OSIRIS split sizes: train=%d, validation=%d, test=%d",
        len(train_table),
        len(validation_table),
        len(test_table),
    )

    return train_table, validation_table, test_table
