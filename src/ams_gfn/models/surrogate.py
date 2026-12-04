"""Graph neural network surrogate for post-layout circuit metrics.

The model consumes the heterogeneous graphs produced by
:class:`ams_gfn.data.converters.pyg.CircuitHeteroDataConverter`, batched by
:func:`ams_gfn.data.create_dataloaders`.
"""

from collections.abc import Callable, Iterable
from logging import Logger
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GINEConv, HeteroConv, global_mean_pool

from ams_gfn.data.enum import DeviceType, TerminalType
from ams_gfn.utils.logging import get_logger

logger: Logger = get_logger(__name__)

# Feature widths of the converter's schema (see CircuitHeteroDataConverter).
COMPONENT_FEATURES = 13
NET_FEATURES = 11
PIN_EDGE_FEATURES = 2
NEAR_EDGE_FEATURES = 1

PIN_EDGE = ("component", "connects_to", "net")
PIN_EDGE_REVERSE = ("net", "connected_by", "component")
NEAR_EDGE = ("component", "near", "component")


def _symlog(values: Tensor) -> Tensor:
    """Compress raw physical quantities, which span many orders of magnitude."""
    return torch.sign(values) * torch.log1p(torch.abs(values))


def _with_mask(values: Tensor, mask: Tensor | None) -> Tensor:
    """Concatenate scaled features with their missing-value mask.

    Graphs converted with ``include_masks=False`` carry no mask, so an all-false
    mask is used to keep the input width fixed.
    """
    if mask is None or mask.shape != values.shape:
        mask = torch.zeros_like(values, dtype=torch.bool)
    return torch.cat([_symlog(values), mask.to(values.dtype)], dim=-1)


class PEXGNN(nn.Module):
    """Predict graph-level layout metrics from a heterogeneous circuit graph.

    Component and net nodes are encoded separately, then updated by message
    passing over pin connections (in both directions) and component proximity
    links. Mean-pooled component and net embeddings feed a regression head.
    """

    def __init__(
        self,
        num_component_models: int,
        *,
        hidden_dim: int = 128,
        num_layers: int = 4,
        output_dim: int = 3,
        dropout: float = 0.1,
    ) -> None:
        """Build the encoders, message-passing layers, and regression head.

        Args:
            num_component_models: Size of the component-model embedding table.
                Must exceed the largest index in the component model vocabulary;
                index 0 is what the converter assigns to unknown models.
            hidden_dim: Width of all node and edge embeddings.
            num_layers: Number of message-passing layers.
            output_dim: Number of regression targets per graph; defaults to the
                three per-band PEX values the dataset stores as ``y``.
            dropout: Dropout probability used after each layer and in the head.
        """
        super().__init__()
        self.dropout = dropout

        self.component_encoder = nn.Linear(2 * COMPONENT_FEATURES, hidden_dim)
        self.device_type_embedding = nn.Embedding(len(DeviceType), hidden_dim)
        self.model_embedding = nn.Embedding(num_component_models, hidden_dim)
        self.net_encoder = nn.Linear(2 * NET_FEATURES, hidden_dim)

        self.pin_edge_encoder = nn.Linear(2 * PIN_EDGE_FEATURES, hidden_dim)
        self.terminal_embedding = nn.Embedding(len(TerminalType), hidden_dim)
        self.near_edge_encoder = nn.Linear(NEAR_EDGE_FEATURES, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HeteroConv(
                    {
                        edge_type: GINEConv(
                            nn.Sequential(
                                nn.Linear(hidden_dim, hidden_dim),
                                nn.ReLU(),
                                nn.Linear(hidden_dim, hidden_dim),
                            ),
                            edge_dim=hidden_dim,
                        )
                        for edge_type in (PIN_EDGE, PIN_EDGE_REVERSE, NEAR_EDGE)
                    },
                    aggr="sum",
                )
            )
            self.norms.append(
                nn.ModuleDict(
                    {
                        "component": nn.BatchNorm1d(hidden_dim),
                        "net": nn.BatchNorm1d(hidden_dim),
                    }
                )
            )

        self.regressor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def _encode_edges(self, data: HeteroData) -> dict[tuple[str, str, str], Tensor]:
        """Embed pin-connection and proximity edge attributes."""
        pin = data[PIN_EDGE]
        if pin.edge_attr.size(0) != pin.edge_index.size(1):
            raise ValueError(
                f"{pin.edge_index.size(1)} pin edges but {pin.edge_attr.size(0)} "
                "edge attribute rows; a pin connection has no matched component"
            )
        pin_embedding = self.pin_edge_encoder(
            _with_mask(pin.edge_attr, getattr(pin, "edge_attr_mask", None))
        ) + self.terminal_embedding(pin.terminal_id)

        near = data[NEAR_EDGE]
        near_attr = near.edge_attr
        if near_attr.size(0) != near.edge_index.size(1):
            # The converter emits one distance per component, including those
            # with no neighbour, so select each edge's row by its source node.
            if near_attr.size(0) != data["component"].num_nodes:
                raise ValueError(
                    f"Cannot align {near_attr.size(0)} proximity attribute rows "
                    f"with {near.edge_index.size(1)} proximity edges"
                )
            near_attr = near_attr[near.edge_index[0]]

        return {
            PIN_EDGE: pin_embedding,
            # Same connections in the same order, viewed from the net side.
            PIN_EDGE_REVERSE: pin_embedding,
            NEAR_EDGE: self.near_edge_encoder(near_attr),
        }

    def forward(self, data: HeteroData) -> Tensor:
        """Return predictions of shape ``[number_of_graphs, output_dim]``."""
        component, net = data["component"], data["net"]
        x = {
            "component": self.component_encoder(
                _with_mask(component.x, getattr(component, "x_mask", None))
            )
            + self.device_type_embedding(component.device_type)
            + self.model_embedding(component.model),
            "net": self.net_encoder(_with_mask(net.x, getattr(net, "x_mask", None))),
        }
        edge_index = {
            edge_type: data[edge_type].edge_index
            for edge_type in (PIN_EDGE, PIN_EDGE_REVERSE, NEAR_EDGE)
        }
        edge_attr = self._encode_edges(data)

        for conv, norms in zip(self.convs, self.norms, strict=True):
            updated = conv(x, edge_index, edge_attr)
            for node_type, residual in x.items():
                norm = cast(nn.ModuleDict, norms)[node_type]
                h = F.relu(norm(updated[node_type]))
                h = F.dropout(h, p=self.dropout, training=self.training)
                x[node_type] = h + residual

        num_graphs = getattr(data, "num_graphs", 1)
        pooled = [
            global_mean_pool(
                x[node_type],
                getattr(data[node_type], "batch", None),
                size=num_graphs,
            )
            for node_type in ("component", "net")
        ]
        return self.regressor(torch.cat(pooled, dim=-1))


def train_surrogate(
    model: nn.Module,
    train_loader: Iterable[HeteroData],
    *,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    max_grad_norm: float = 1.0,
    device: torch.device | str | None = None,
    on_epoch_end: Callable[[int, float], None] | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    extra_state: dict[str, Any] | None = None,
) -> list[float]:
    """Fit a surrogate with mean-squared error against each graph's ``y``.

    Args:
        model: Surrogate mapping a graph batch to per-graph predictions.
        train_loader: Batches of graphs carrying a graph-level target ``y``
            with ``output_dim`` values per graph.
        epochs: Number of passes over ``train_loader``.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        max_grad_norm: Gradient-norm clipping threshold.
        device: Training device; defaults to CUDA when available.
        on_epoch_end: Called after each epoch with the zero-based epoch index
            and its mean training loss, e.g. to validate or track the best
            model.
        checkpoint_path: File rewritten after every epoch (and its
            ``on_epoch_end`` call) with the model, optimizer, loss history,
            and ``extra_state``, so an interrupted run can be resumed.
        resume: Continue from ``checkpoint_path`` when it exists, training
            only the epochs still missing from ``epochs``. The data order of
            the remaining epochs is not the one an uninterrupted run would
            have used.
        extra_state: Caller-owned state saved with each checkpoint and
            restored in place on resume, e.g. validation history. Values must
            be tensors, numbers, strings, or lists and dicts of those.

    Returns:
        The mean training loss of each epoch, including epochs restored from
        a checkpoint.

    Raises:
        ValueError: If a batch has no ``y`` target, or ``resume`` is set
            without a ``checkpoint_path``.
    """
    if resume and checkpoint_path is None:
        raise ValueError("resume requires a checkpoint_path")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    history: list[float] = []
    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = list(state["history"])
        if extra_state is not None:
            extra_state.clear()
            extra_state.update(state["extra_state"])
        logger.info("Resumed from %s after epoch %d", checkpoint_path, len(history))

    for epoch in range(len(history), epochs):
        model.train()
        total_loss, batches = 0.0, 0
        for batch in train_loader:
            if "y" not in batch:
                raise ValueError(
                    "Graph batch has no target 'y'; attach one to each graph "
                    "before training the surrogate"
                )
            batch = batch.to(device)
            optimizer.zero_grad()
            prediction = model(batch)
            loss = criterion(prediction, batch.y.view_as(prediction))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        history.append(total_loss / max(batches, 1))
        logger.info("Epoch %d: loss=%.6f", epoch + 1, history[-1])
        if on_epoch_end is not None:
            on_epoch_end(epoch, history[-1])
        if checkpoint_path is not None:
            _save_checkpoint(
                Path(checkpoint_path),
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "extra_state": extra_state or {},
                },
            )
    return history


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write a checkpoint so that an interruption never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    partial.replace(path)


@torch.no_grad()
def evaluate_surrogate(
    model: nn.Module,
    loader: Iterable[HeteroData],
    *,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    """Measure a surrogate's error against each graph's ``y``.

    Args:
        model: Surrogate mapping a graph batch to per-graph predictions.
        loader: Batches of graphs carrying a graph-level target ``y``.
        device: Evaluation device; defaults to the model's current device.

    Returns:
        Per-target ``mse``, ``mae`` and ``r2`` tensors of length ``output_dim``,
        in the units of ``y``.

    Raises:
        ValueError: If ``loader`` yields no graphs.
    """
    if device is None:
        device = next(model.parameters()).device
    model.to(device).eval()
    predictions, targets = [], []
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch)
        predictions.append(prediction.cpu())
        targets.append(batch.y.view_as(prediction).cpu())
    if not predictions:
        raise ValueError("Cannot evaluate a surrogate on an empty loader")
    predicted, target = torch.cat(predictions), torch.cat(targets)
    squared_error = (predicted - target) ** 2
    variance = ((target - target.mean(dim=0)) ** 2).sum(dim=0)
    return {
        "mse": squared_error.mean(dim=0),
        "mae": (predicted - target).abs().mean(dim=0),
        "r2": 1 - squared_error.sum(dim=0) / variance.clamp(min=1e-12),
    }
