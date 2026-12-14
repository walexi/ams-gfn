"""Tests for the GP moves dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ams_gfn.data.moves import MovesDataset
from ams_gfn.models.gp import GPSurrogate


def pex(low: float, mid: float, high: float) -> list[list[float]]:
    """A pex_score cell: one [band_start, band_end, value] row per band."""
    return [[0, 100, low], [100, 200, mid], [200, 301, high]]


def write_moves(root: Path, instance: str, variant: str, moves: object) -> str:
    """Save a moves.npy like OSIRIS and return its path relative to root."""
    member = f"Osiris_Dataset/data/metadata/fam/{instance}/{variant}/moves.npy"
    (root / member).parent.mkdir(parents=True, exist_ok=True)
    np.save(root / member, np.array(moves, dtype=object if moves is None else int))
    return member


@pytest.fixture
def table(tmp_path: Path) -> pd.DataFrame:
    """Two instances; the first has a baseline, 2 moved variants, 1 unlabelled."""
    rows = [
        ("inst_a", "variant_0", None, pex(1e-2, 1e-3, 1e-1)),
        ("inst_a", "variant_10", [[100, 0], [0, -200]], pex(1e-3, 1e-3, 1e-3)),
        ("inst_a", "variant_2", [[0, 0], [300, 0]], pex(1e-1, 1e-2, 1.0)),
        ("inst_a", "variant_3", [[0, 0], [0, 0]], None),
        ("inst_b", "variant_1", [[1, 2], [3, 4], [5, 6]], pex(1, 1, 1)),
    ]
    return pd.DataFrame(
        [
            {
                "circuit_instance": inst,
                "variant": var,
                "moves_member": write_moves(tmp_path, inst, var, moves),
                "pex_score": score,
            }
            for inst, var, moves, score in rows
        ]
    )


def test_moves_dataset_reads_one_instance(table: pd.DataFrame, tmp_path: Path):
    """Only labelled variants of the instance, in numeric order, moves in µm."""
    ds = MovesDataset(table, "inst_a", tmp_path)
    assert ds.variants == ["variant_0", "variant_2", "variant_10"]
    assert ds.n_tiles == 2 and len(ds) == 3
    assert torch.allclose(
        ds.x,
        torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.3, 0.0], [0.1, 0.0, 0.0, -0.2]]
        ),
    )
    # log10 PEX per band, like the graph dataset's targets.
    assert torch.allclose(ds.y[1], torch.tensor([-1.0, -2.0, 0.0]))
    x, y = ds[2]
    assert x.shape == (4,) and y.shape == (3,)


def test_moves_dataset_fits_a_gp(table: pd.DataFrame, tmp_path: Path):
    """The dataset's x and y go straight into the GP."""
    ds = MovesDataset(table, "inst_a", tmp_path)
    gp = GPSurrogate()
    gp.fit(ds.x, ds.y)
    assert gp.predict(ds.x).mean.shape == (3, 3)


def test_moves_dataset_skips_rows_without_moves(table: pd.DataFrame, tmp_path):
    """Rows with no moves_member (e.g. ota_lpf) are left out."""
    table.loc[table["variant"] == "variant_2", "moves_member"] = None
    ds = MovesDataset(table, "inst_a", tmp_path)
    assert ds.variants == ["variant_0", "variant_10"]


def test_moves_dataset_from_parquet(table: pd.DataFrame, tmp_path: Path):
    """from_parquet reads the table and resolves paths from its folder."""
    table.to_parquet(tmp_path / "osiris.parquet")
    ds = MovesDataset.from_parquet(tmp_path / "osiris.parquet", "inst_a")
    assert len(ds) == 3


def test_moves_dataset_unknown_instance(table: pd.DataFrame, tmp_path: Path):
    """An instance with no usable row raises ValueError."""
    with pytest.raises(ValueError, match="inst_c"):
        MovesDataset(table, "inst_c", tmp_path)


def test_moves_dataset_rejects_mixed_tile_counts(table: pd.DataFrame, tmp_path):
    """All variants of an instance must have the same number of tiles."""
    table.loc[table["circuit_instance"] == "inst_b", "circuit_instance"] = "inst_a"
    with pytest.raises(ValueError, match="moves shape"):
        MovesDataset(table, "inst_a", tmp_path)


def test_moves_dataset_requires_columns(table: pd.DataFrame, tmp_path: Path):
    """A table without moves_member is rejected."""
    with pytest.raises(ValueError, match="moves_member"):
        MovesDataset(table.drop(columns="moves_member"), "inst_a", tmp_path)
