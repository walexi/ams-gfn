"""Moves dataset for the GP surrogate (issue #15).

The GP is fitted on one circuit instance at a time. Its inputs are the per-tile
moves of each OSIRIS variant (``moves.npy``, in nm) and its targets the log10
PEX per band (``log10_pex``).

Unlike ``CircuitGraphDataset``, nothing is built from the netlist or the GDS
layout: the GP only needs the moves, so this dataset reads the summary table
and the small ``moves.npy`` files.
"""

import os.path as osp
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ams_gfn.models.base import moves_to_features

# Keeps a zero score finite; below the smallest PEX value in OSIRIS (3e-10).
PEX_FLOOR = 1e-12


def log10_pex(pex_score: Any) -> Tensor | None:
    """Return the log10 PEX values of one OSIRIS row, as a ``[1, n_bands]`` tensor.

    ``pex_score`` holds one ``[band_start, band_end, pex_value]`` row per band.
    Returns ``None`` when the row has no score.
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
    return torch.log10(values.clamp(min=PEX_FLOOR))


class MovesDataset(Dataset):
    """Moves and log10 PEX targets of the variants of one circuit instance.

    Rows without a PEX score or a ``moves_member`` are skipped (``ota_lpf`` has
    no moves). The baseline layout (``variant_0``, whose ``moves.npy`` holds
    ``None``) gets an all-zero move vector.

    Attributes:
        x: ``(N, 2 * n_tiles)`` moves in µm, ``[dx_0, dy_0, dx_1, ...]``.
        y: ``(N, n_bands)`` log10 PEX per band.
        variants: Variant names, in the order of ``x`` and ``y``.
        n_tiles: Number of tiles of the instance.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        circuit_instance: str,
        data_root: str | Path = "",
    ) -> None:
        """Load the moves and targets of ``circuit_instance`` from ``table``.

        Args:
            table: OSIRIS summary table with ``circuit_instance``, ``variant``,
                ``pex_score`` and ``moves_member`` columns.
            circuit_instance: Instance to load, e.g. ``"miller_ota_909"``.
            data_root: Directory that the relative ``moves_member`` paths start
                from. Absolute paths are used as they are.

        Raises:
            ValueError: If columns are missing, the instance has no usable row,
                or its variants have different numbers of tiles.
        """
        required = {"circuit_instance", "variant", "pex_score", "moves_member"}
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"Table is missing columns: {', '.join(sorted(missing))}")
        rows = table[
            (table["circuit_instance"] == circuit_instance)
            & table["pex_score"].notna()
            & table["moves_member"].notna()
        ]
        if rows.empty:
            raise ValueError(f"No variant with moves and PEX for {circuit_instance!r}.")
        rows = rows.sort_values("variant", key=_variant_number)

        moves = [_load_moves(osp.join(data_root, m)) for m in rows["moves_member"]]
        shapes = {m.shape for m in moves if m is not None}
        if len(shapes) != 1:
            raise ValueError(
                f"Expected one (n_tiles, 2) moves shape for {circuit_instance!r}, "
                f"got {sorted(shapes)}."
            )
        self.n_tiles: int = shapes.pop()[0]
        self.circuit_instance = circuit_instance
        self.variants: list[str] = rows["variant"].tolist()
        self.x: Tensor = torch.stack(
            [moves_to_features(m, self.n_tiles) for m in moves]
        )
        targets = [log10_pex(score) for score in rows["pex_score"]]
        self.y: Tensor = torch.cat([t for t in targets if t is not None])

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        circuit_instance: str,
        data_root: str | Path | None = None,
    ) -> "MovesDataset":
        """Read the summary table at ``path``.

        ``data_root`` defaults to the table's directory.
        """
        table = pd.read_parquet(path)
        root = Path(path).parent if data_root is None else data_root
        return cls(table, circuit_instance, root)

    def __len__(self) -> int:
        """Return the number of variants."""
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Return the moves and the target of one variant."""
        return self.x[idx], self.y[idx]


def _load_moves(path: str) -> np.ndarray | None:
    """Read one ``moves.npy``; ``None`` for the baseline layout."""
    arr = np.load(path, allow_pickle=True)
    if arr.dtype == object and arr.ndim == 0:
        return arr.item()
    return arr


def _variant_number(variants: pd.Series) -> pd.Series:
    """Sort key: ``variant_12`` → 12, so variants keep their numeric order."""
    return variants.str.rsplit("_", n=1).str[-1].astype(int)
