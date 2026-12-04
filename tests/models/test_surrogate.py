"""Tests for the heterogeneous circuit-graph surrogate model."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from ams_gfn.data import CircuitGraphDataset, MissingValuePolicy, build_circuit
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.models.surrogate import (
    NEAR_EDGE,
    PEXGNN,
    evaluate_surrogate,
    train_surrogate,
)

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
VOCAB = {"sky130_fd_pr__nfet_01v8": 1, "sky130_fd_pr__pfet_01v8": 2}


def _sample_graph(*, include_masks: bool = True) -> HeteroData:
    """Convert the tracked Miller OTA sample with the real data pipeline."""
    spice = SAMPLES / "spice" / "miller_ota_3.sp"
    gds = SAMPLES / "gdsii" / "miller_ota_3.gds"
    if not spice.exists() or not gds.exists():
        pytest.skip("Miller OTA sample files are not available")
    converter = CircuitHeteroDataConverter(
        VOCAB,
        missing_value_policy=MissingValuePolicy.MASK,
        include_masks=include_masks,
    )
    return converter.convert(build_circuit(spice, gds, 15.0))


def _model(output_dim: int = 3) -> PEXGNN:
    return PEXGNN(len(VOCAB) + 1, hidden_dim=16, num_layers=2, output_dim=output_dim)


def test_forward_returns_one_prediction_per_batched_graph() -> None:
    """Predict a row per graph for a batch from the project dataloader type."""
    batch = next(iter(DataLoader([_sample_graph() for _ in range(3)], batch_size=3)))

    prediction = _model().eval()(batch)

    assert prediction.shape == (3, 3)
    assert torch.isfinite(prediction).all()
    # Identical graphs must give identical predictions, wherever they sit in a batch.
    assert torch.allclose(prediction[0], prediction[2], atol=1e-5)


def test_forward_accepts_a_single_unbatched_graph() -> None:
    """Treat a graph without batch vectors as a batch of one."""
    model = _model(output_dim=2).eval()
    graph = _sample_graph()
    batch = next(iter(DataLoader([graph, graph], batch_size=2)))

    prediction = model(graph)

    assert prediction.shape == (1, 2)
    assert torch.allclose(prediction[0], model(batch)[0], atol=1e-5)


def test_forward_accepts_graphs_without_masks() -> None:
    """Keep the input schema fixed when the converter omits mask tensors."""
    graph = _sample_graph(include_masks=False)

    assert "x_mask" not in graph["component"]
    assert _model().eval()(graph).shape == (1, 3)


def test_proximity_attributes_follow_their_edges() -> None:
    """Use each proximity edge's own distance, not a positionally shifted one."""
    graph = _sample_graph()
    near = graph[NEAR_EDGE]
    # The sample has a component without a neighbour, so rows outnumber edges.
    assert near.edge_attr.size(0) > near.edge_index.size(1)
    aligned = graph.clone()
    aligned[NEAR_EDGE].edge_attr = near.edge_attr[near.edge_index[0]]
    model = _model().eval()

    assert torch.allclose(model(graph), model(aligned), atol=1e-6)


def test_train_surrogate_fits_pex_targets_from_the_dataset(tmp_path: Path) -> None:
    """Train on graphs and PEX targets produced by the real dataset class."""
    torch.manual_seed(0)
    spice = SAMPLES / "spice" / "miller_ota_3.sp"
    gds = SAMPLES / "gdsii" / "miller_ota_3.gds"
    if not spice.exists() or not gds.exists():
        pytest.skip("Miller OTA sample files are not available")
    rows = 4
    table = pd.DataFrame(
        {
            "netlist_member": [str(spice)] * rows,
            "layout_member": [str(gds)] * rows,
            "pex_score": [[[0, 100, 1e-4], [100, 200, 1e-2], [200, 301, 0.3]]] * rows,
        }
    )
    dataset = CircuitGraphDataset(tmp_path, table, VOCAB)

    history = train_surrogate(
        _model(), DataLoader(dataset, batch_size=2), epochs=30, lr=1e-2, device="cpu"
    )

    assert dataset[0].y.shape == (1, 3)
    assert len(history) == 30
    assert history[-1] < history[0]


def test_train_surrogate_requires_targets() -> None:
    """Fail clearly when the data pipeline supplies no ``y``."""
    loader = DataLoader([_sample_graph(), _sample_graph()], batch_size=2)

    with pytest.raises(ValueError, match="no target 'y'"):
        train_surrogate(_model(), loader, epochs=1, device="cpu")


class _Constant(torch.nn.Module):
    """Predict the same row for every graph."""

    def __init__(self, row: list[float]) -> None:
        super().__init__()
        self.row = torch.nn.Parameter(torch.tensor([row]))

    def forward(self, data: HeteroData) -> torch.Tensor:
        return self.row.expand(data.num_graphs, -1)


def test_evaluate_surrogate_reports_per_target_errors() -> None:
    """Report error separately for each target, in the targets' own units."""
    graphs = []
    for target in ([1.0, 0.0], [3.0, 0.0], [5.0, 4.0], [7.0, 4.0]):
        graph = _sample_graph()
        graph.y = torch.tensor([target])
        graphs.append(graph)

    metrics = evaluate_surrogate(
        _Constant([4.0, 0.0]), DataLoader(graphs, batch_size=3)
    )

    assert torch.allclose(metrics["mae"], torch.tensor([2.0, 2.0]))
    assert torch.allclose(metrics["mse"], torch.tensor([5.0, 8.0]))
    # Predicting the mean scores zero; predicting worse than the mean is negative.
    assert torch.allclose(metrics["r2"], torch.tensor([0.0, -1.0]))


def test_train_surrogate_calls_back_after_every_epoch() -> None:
    """Let callers validate or checkpoint between epochs."""
    graph = _sample_graph()
    graph.y = torch.zeros(1, 3)
    seen: list[tuple[int, float]] = []

    history = train_surrogate(
        _model(),
        DataLoader([graph, graph], batch_size=2),
        epochs=3,
        device="cpu",
        on_epoch_end=lambda epoch, loss: seen.append((epoch, loss)),
    )

    assert seen == list(enumerate(history))
