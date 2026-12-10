"""Tests for the heterogeneous circuit-graph surrogate model."""

from pathlib import Path

import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from ams_gfn.data import MissingValuePolicy, build_circuit
from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.models.pex_gnn import NEAR_EDGE, PEXGNN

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
    assert near.edge_index.size(1) > 0
    assert near.edge_attr.size(0) == near.edge_index.size(1)
    coordinates = graph["component"].x[:, 5:7]
    source, destination = near.edge_index
    valid = ~near.edge_attr_mask[:, 0]
    assert valid.any()
    distances = torch.linalg.vector_norm(
        coordinates[source[valid]] - coordinates[destination[valid]], dim=1
    )
    assert torch.allclose(near.edge_attr[valid, 0], torch.log1p(distances))

    permuted = graph.clone()
    permutation = torch.arange(near.edge_index.size(1) - 1, -1, -1)
    permuted[NEAR_EDGE].edge_index = near.edge_index[:, permutation]
    permuted[NEAR_EDGE].edge_attr = near.edge_attr[permutation]
    permuted[NEAR_EDGE].edge_attr_mask = near.edge_attr_mask[permutation]
    model = _model().eval()

    assert torch.allclose(model(graph), model(permuted), atol=1e-6)


def test_model_accepts_a_batched_dataset_target(tmp_path: Path) -> None:
    """Accept a graph target with the current PEXGNN output shape."""
    graph = _sample_graph()
    graph.y = torch.ones(1, 3)

    prediction = _model().eval()(next(iter(DataLoader([graph], batch_size=1))))

    assert prediction.shape == (1, 3)
    assert graph.y.shape == (1, 3)
