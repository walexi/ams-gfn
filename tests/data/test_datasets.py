"""Tests for graph dataset construction and OSIRIS table preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

import ams_gfn.data.datasets as datasets_module
from ams_gfn.data.datasets import (
    CircuitGraphDataset,
    OsirisCircuitDataset,
    _split_osiris_table,
)


def _sample_table(size: int = 20) -> pd.DataFrame:
    """Create a balanced table suitable for stratified splitting."""
    return pd.DataFrame(
        {
            "id": range(size),
            "circuit_family": ["miller_ota", "ota_lpf"] * (size // 2),
            "netlist_member": [f"netlist_{index}.sp" for index in range(size)],
            "layout_member": [f"layout_{index}.gds" for index in range(size)],
            "pex_score": [
                np.array(
                    [
                        [0.0, 0.0, index + 0.1],
                        [0.0, 0.0, index + 0.2],
                        [0.0, 0.0, index + 0.3],
                    ]
                )
                for index in range(size)
            ],
        }
    )


def test_split_osiris_table_is_reproducible_and_disjoint() -> None:
    """Split the table reproducibly while keeping partitions disjoint."""
    table = _sample_table()

    first = _split_osiris_table(
        table,
        test_fraction=0.2,
        validation_fraction=0.25,
        split_seed=7,
        validation_seed=11,
    )
    second = _split_osiris_table(
        table,
        test_fraction=0.2,
        validation_fraction=0.25,
        split_seed=7,
        validation_seed=11,
    )

    train, validation, test = first
    assert [len(part) for part in first] == [12, 4, 4]
    assert set(train["id"]).isdisjoint(validation["id"])
    assert set(train["id"]).isdisjoint(test["id"])
    assert set(validation["id"]).isdisjoint(test["id"])
    assert [list(part["id"]) for part in first] == [list(part["id"]) for part in second]


@pytest.mark.parametrize(
    ("test_fraction", "validation_fraction"),
    [(0.0, 0.2), (1.0, 0.2), (0.2, 0.0), (0.2, 1.0)],
)
def test_split_osiris_table_rejects_invalid_fractions(
    test_fraction: float,
    validation_fraction: float,
) -> None:
    """Reject split fractions outside the open interval ``(0, 1)``."""
    with pytest.raises(ValueError):
        _split_osiris_table(
            _sample_table(),
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            split_seed=7,
            validation_seed=11,
        )


@pytest.mark.parametrize(
    "column",
    ["netlist_member", "layout_member", "pex_score"],
)
def test_circuit_graph_dataset_requires_processing_columns(
    tmp_path: Path,
    column: str,
) -> None:
    """Reject tables missing any column required to build and label graphs."""
    table = _sample_table(2).drop(columns=[column])

    with pytest.raises(ValueError, match=column):
        CircuitGraphDataset(tmp_path, table, {})


def test_circuit_graph_dataset_builds_loads_graphs_and_includes_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build graphs and include the selected PEX scores as graph targets."""
    table = _sample_table(2)
    built_paths: list[tuple[Path, Path, float]] = []

    def fake_build_circuit(
        spice_path: Path,
        gds_path: Path,
        proximity_radius_um: float,
    ) -> HeteroData:
        """Return a graph while recording the builder arguments."""
        built_paths.append((spice_path, gds_path, proximity_radius_um))
        graph = HeteroData()
        graph["sample"].x = torch.tensor([[len(built_paths)]], dtype=torch.float)
        return graph

    class FakeConverter:
        """Provide the converter API used by ``CircuitGraphDataset``."""

        def __init__(self, *args: object, **kwargs: object):
            """Accept converter configuration without using it."""

        def convert(self, circuit: HeteroData) -> HeteroData:
            """Return the graph unchanged."""
            return circuit

    monkeypatch.setattr(datasets_module, "build_circuit", fake_build_circuit)
    monkeypatch.setattr(datasets_module, "CircuitHeteroDataConverter", FakeConverter)

    dataset = CircuitGraphDataset(tmp_path, table, {}, proximity_radius_um=12.5)

    assert len(dataset) == 2
    assert dataset[0]["sample"].x.item() == 1
    torch.testing.assert_close(
        dataset[0].y,
        torch.log10(torch.tensor([[0.1, 0.2, 0.3]])),
    )
    assert built_paths == [
        (Path("netlist_0.sp"), Path("layout_0.gds"), 12.5),
        (Path("netlist_1.sp"), Path("layout_1.gds"), 12.5),
    ]


def test_circuit_graph_dataset_applies_filter_and_transform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filter graphs before saving and transform the retained graphs."""
    table = _sample_table(2)

    def fake_build_circuit(
        spice_path: Path,
        gds_path: Path,
        proximity_radius_um: float,
    ) -> HeteroData:
        """Return a graph whose feature identifies the input row."""
        graph = HeteroData()
        graph["sample"].x = torch.tensor(
            [[0.0 if "0" in spice_path.name else 1.0]],
            dtype=torch.float,
        )
        return graph

    class FakeConverter:
        """Provide the converter API used by the dataset."""

        def __init__(self, *args: object, **kwargs: object):
            """Accept converter configuration without using it."""

        def convert(self, circuit: HeteroData) -> HeteroData:
            """Return the graph unchanged."""
            return circuit

    monkeypatch.setattr(datasets_module, "build_circuit", fake_build_circuit)
    monkeypatch.setattr(datasets_module, "CircuitHeteroDataConverter", FakeConverter)

    dataset = CircuitGraphDataset(
        tmp_path,
        table,
        {},
        pre_filter=lambda graph: bool(graph["sample"].x.item() == 1.0),
        pre_transform=lambda graph: graph,
    )

    assert len(dataset) == 1
    assert dataset[0]["sample"].x.item() == 1.0


def test_osiris_dataset_initializes_three_split_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load the summary table and initialize train, validation, and test sets."""
    table = _sample_table()
    captured: list[pd.DataFrame] = []
    parquet_paths: list[Path] = []

    def fake_read_parquet(path: str | Path) -> pd.DataFrame:
        """Return the sample table and record the requested path."""
        parquet_paths.append(Path(path))
        return table

    monkeypatch.setattr(
        datasets_module.pd,
        "read_parquet",
        fake_read_parquet,
    )
    monkeypatch.setattr(
        datasets_module,
        "load_yaml",
        lambda path: {"nfet": 0, "resistor": 1},
    )

    class FakeCircuitGraphDataset:
        """Capture split tables without running graph processing."""

        def __init__(
            self,
            root: str,
            split_table: pd.DataFrame,
            components_model_vocab: dict[str, int],
            **kwargs: object,
        ):
            """Store the table passed for one split."""
            captured.append(split_table)
            self.table = split_table
            self.root = root
            self.components_model_vocab = components_model_vocab

    monkeypatch.setattr(
        datasets_module,
        "CircuitGraphDataset",
        FakeCircuitGraphDataset,
    )

    dataset = OsirisCircuitDataset(
        str(tmp_path),
        "$root/osiris",
        "summary.parquet",
        "components_model_vocab.yaml",
        test_fraction=0.2,
        validation_fraction=0.25,
        split_seed=7,
        validation_seed=11,
    )

    assert [len(split) for split in captured] == [12, 4, 4]
    assert dataset.train.table.equals(captured[0])
    assert dataset.validation.table.equals(captured[1])
    assert dataset.test.table.equals(captured[2])
    assert parquet_paths == [tmp_path / "osiris" / "summary.parquet"]
    assert dataset.train.root == str(tmp_path / "osiris" / "train")
    assert dataset.validation.root == str(tmp_path / "osiris" / "val")
    assert dataset.test.root == str(tmp_path / "osiris" / "test")


def test_pex_target_keeps_only_the_pex_value_of_each_band() -> None:
    """Drop each band's frequency bounds and keep log10 of its PEX value."""
    # Parquet yields an object array of per-band arrays, not a 2-D array.
    pex_score = np.empty(3, dtype=object)
    pex_score[:] = [
        np.array([0.0, 100.0, 1e-9]),
        np.array([100.0, 200.0, 0.01]),
        np.array([200.0, 301.0, 1.0]),
    ]

    target = datasets_module._pex_target(pex_score)

    assert target is not None
    assert target.shape == (1, 3)
    assert torch.allclose(target, torch.tensor([[-9.0, -2.0, 0.0]]))


@pytest.mark.parametrize(
    "pex_score",
    [
        [0.0, 100.0, 1e-9],
        [[0.0, 100.0, 1e-9, 0.0], [100.0, 200.0, 0.01, 0.0]],
        [[0.0, 100.0], [100.0, 200.0]],
    ],
)
def test_pex_target_rejects_rows_that_are_not_three_values_wide(
    pex_score: object,
) -> None:
    """Reject score data that cannot form rows with three columns."""
    with pytest.raises(ValueError, match="Expected pex_score rows of 3 values"):
        datasets_module._pex_target(pex_score)


def test_pex_target_stays_finite_for_a_zero_score() -> None:
    """Floor a zero PEX value instead of producing negative infinity."""
    target = datasets_module._pex_target([[0, 100, 0.0], [100, 200, 0.1]])

    assert target is not None
    assert torch.allclose(target, torch.tensor([[-12.0, -1.0]]))


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_pex_target_is_none_for_rows_without_a_score(missing: object) -> None:
    """Return no target for the OSIRIS rows that have no PEX score."""
    assert datasets_module._pex_target(missing) is None


def test_circuit_graph_dataset_stores_pex_values_as_graph_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attach each row's PEX values to its graph so batches carry ``y``."""
    table = _sample_table(2)
    table["pex_score"] = [
        [[0, 100, 1e-3], [100, 200, 1e-2], [200, 301, 1e-1]],
        [[0, 117, 1e-6], [117, 234, 1e-4], [234, 351, 1.0]],
    ]

    def fake_build_circuit(*args: object) -> HeteroData:
        """Return a minimal graph."""
        graph = HeteroData()
        graph["sample"].x = torch.zeros(1, 1)
        return graph

    class FakeConverter:
        """Provide the converter API used by the dataset."""

        def __init__(self, *args: object, **kwargs: object):
            """Accept converter configuration without using it."""

        def convert(self, circuit: HeteroData) -> HeteroData:
            """Return the graph unchanged."""
            return circuit

    monkeypatch.setattr(datasets_module, "build_circuit", fake_build_circuit)
    monkeypatch.setattr(datasets_module, "CircuitHeteroDataConverter", FakeConverter)

    dataset = CircuitGraphDataset(tmp_path, table, {})
    batch = next(iter(DataLoader(dataset, batch_size=2)))

    assert torch.allclose(
        batch.y, torch.tensor([[-3.0, -2.0, -1.0], [-6.0, -4.0, 0.0]])
    )
