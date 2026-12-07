"""Forward policy for ``PlacementEnv``, pluggable into the ``gflownet`` library.

Use it with ``policy._target_: ams_gfn.gflownet.policy.PlacementPolicy`` and
``policy.forward.type: placement``. Other types (``mlp``, ``uniform``, ...) fall
back to the library's ``Policy``, so the backward policy can stay uniform.

Structure (issue #5): a shared ``StateEncoder`` and three policy models,

- ``ComponentModel``:   P(c | s); learned, or uniform (a random sampler)
- ``SpatialModel``:     P(x, y | c, s), an H x W logit map over the grid
- ``OrientationModel``: P(o | x, y, c, s)

plus an EOS logit. One forward pass returns logits over the library's flat
action space ``[components | positions | (component, orientation) | EOS]``; the
library masks out everything but the current sub-step's actions.

The state is ``S_t = [O, D, G]``:

- ``O``: the occupancy grid (plus the map of the chosen component's placed net
  partners), encoded by a ConvNet.
- ``D``: which components are placed (a node feature).
- ``G``: the embedding of the circuit graph updated with the placement so far,
  from ``CircuitGraphEncoder``, a GNN on the data pipeline's PyG graph.

Both are fused into the state vector ``z``, which conditions the three models.
"""

from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from gflownet.policy.base import Policy
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GINEConv, HeteroConv

from ams_gfn.data.enum import DeviceType, TerminalType
from ams_gfn.gflownet.env import PlacementEnv
from ams_gfn.gflownet.surrogate import resolve_surrogate_checkpoint
from ams_gfn.utils.logging import get_logger

# Edge types of the data pipeline's graph (CircuitHeteroDataConverter).
PIN_EDGE = ("component", "connects_to", "net")
PIN_EDGE_REVERSE = ("net", "connected_by", "component")
logger = get_logger(__name__)


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def _with_mask(values: Tensor, mask: Tensor | None, width: int) -> Tensor:
    """Symlog-scaled features followed by their missing-value mask.

    Same input scaling as the surrogate GNN (``models.pex_gnn.PEXGNN``), so
    both read the converter's features the same way.
    """
    values = values.reshape(-1, width).float()
    if mask is None or mask.shape != values.shape:
        mask = torch.zeros_like(values, dtype=torch.bool)
    scaled = torch.sign(values) * torch.log1p(torch.abs(values))
    return torch.cat([scaled, mask.to(values.dtype)], dim=-1)


class CircuitGraphEncoder(nn.Module):
    """GNN on the circuit graph, updated with the current placement.

    The graph (``env.circuit_graph()``) comes from the data pipeline's
    converter and does not change during a trajectory: component and net
    nodes, and pin connections between them. What changes is the placement,
    so each component node gets, on top of its converter features, type and
    model, the env's placement features (size, placed, position, orientation,
    selected). Messages then pass component -> net -> component, like in the
    surrogate GNN. Proximity edges are not used: the ConvNet sees where
    components are on the grid.

    Compatible static encoders and pin-message weights can be initialized from
    a trained ``PEXGNN``. Placement-specific normalization and state heads remain
    independently trainable because the policy adds dynamic placement features.
    """

    # Fixed graph inputs (registered as buffers in __init__).
    comp_feat: Tensor
    device_type: Tensor
    model: Tensor
    net_feat: Tensor
    edge_index: Tensor
    edge_feat: Tensor
    terminal_id: Tensor

    def __init__(
        self,
        graph: HeteroData,
        n_placement_features: int,
        hidden: int,
        n_layers: int,
        num_component_models: int,
        surrogate_checkpoint: str | None = None,
    ) -> None:
        """Store the fixed graph and build the encoders and GNN layers.

        Args:
            graph: The circuit graph from ``env.circuit_graph()``.
            n_placement_features: Placement features per component (``F``).
            hidden: Width of the node and edge embeddings.
            n_layers: Number of message-passing layers.
            num_component_models: Size of the component model vocabulary.
            surrogate_checkpoint: Optional PEXGNN checkpoint to initialize compatible
                graph encoder weights.
        """
        super().__init__()
        comp, net, pin = graph["component"], graph["net"], graph[PIN_EDGE]
        self.n_components = int(comp.num_nodes)
        n_comp_feat = comp.x.reshape(self.n_components, -1).shape[1]
        # Read the feature widths from the graph, so the encoder follows the
        # converter's schema. With no nets, net.x is empty and any width works.
        n_net_feat = net.x.shape[1] if net.x.dim() == 2 else 1
        n_edge_feat = 2
        if pin.edge_index.shape[1] != pin.edge_attr.reshape(-1, n_edge_feat).shape[0]:
            raise ValueError("Every pin connection needs a matched component.")
        # Fixed graph inputs, stored as buffers so they move with the model.
        self.register_buffer(
            "comp_feat",
            _with_mask(comp.x, getattr(comp, "x_mask", None), n_comp_feat),
        )
        self.register_buffer("device_type", comp.device_type.long())
        self.register_buffer("model", comp.model.long())
        self.register_buffer(
            "net_feat", _with_mask(net.x, getattr(net, "x_mask", None), n_net_feat)
        )
        self.register_buffer("edge_index", pin.edge_index.long())
        self.register_buffer(
            "edge_feat",
            _with_mask(
                pin.edge_attr, getattr(pin, "edge_attr_mask", None), n_edge_feat
            ),
        )
        self.register_buffer("terminal_id", pin.terminal_id.long())
        self.n_nets = self.net_feat.shape[0]

        self.component_encoder = nn.Linear(2 * n_comp_feat, hidden)
        self.placement_encoder = nn.Linear(n_placement_features, hidden)
        self.device_type_embedding = nn.Embedding(len(DeviceType), hidden)
        self.model_embedding = nn.Embedding(num_component_models, hidden)
        self.net_encoder = nn.Linear(2 * n_net_feat, hidden)
        self.edge_encoder = nn.Linear(2 * n_edge_feat, hidden)
        self.terminal_embedding = nn.Embedding(len(TerminalType), hidden)
        self.convs = nn.ModuleList(
            HeteroConv(
                {
                    edge_type: GINEConv(_mlp(hidden, hidden, hidden), edge_dim=hidden)
                    for edge_type in (PIN_EDGE, PIN_EDGE_REVERSE)
                },
                aggr="sum",
            )
            for _ in range(n_layers)
        )
        # LayerNorm, not BatchNorm: batches are small and mix very different
        # states.
        self.norms = nn.ModuleList(
            nn.ModuleDict(
                {"component": nn.LayerNorm(hidden), "net": nn.LayerNorm(hidden)}
            )
            for _ in range(n_layers)
        )
        if surrogate_checkpoint:
            self.initialize_from_surrogate(surrogate_checkpoint)

    def initialize_from_surrogate(self, checkpoint_path: str | Path) -> None:
        """Copy shape-compatible graph and pin encoders from a PEXGNN checkpoint."""
        resolved = resolve_surrogate_checkpoint(checkpoint_path)
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)
        source = checkpoint.get("model", checkpoint)
        if "state_dict" in source:
            source = source["state_dict"]
        target = self.state_dict()
        shared_names = {
            "component_encoder": "component_encoder",
            "device_type_embedding": "device_type_embedding",
            "model_embedding": "model_embedding",
            "net_encoder": "net_encoder",
            "pin_edge_encoder": "edge_encoder",
            "terminal_embedding": "terminal_embedding",
        }
        copied: dict[str, Tensor] = {}
        for source_name, target_name in shared_names.items():
            for suffix in ("weight", "bias"):
                source_key = f"{source_name}.{suffix}"
                target_key = f"{target_name}.{suffix}"
                if (
                    source_key in source
                    and target_key in target
                    and source[source_key].shape == target[target_key].shape
                ):
                    copied[target_key] = source[source_key]

        for key, value in source.items():
            if not key.startswith("convs.") or "near" in key:
                continue
            if key in target and value.shape == target[key].shape:
                copied[key] = value
        if not copied:
            raise ValueError(
                f"No compatible PEXGNN encoder weights found in {resolved}"
            )
        self.load_state_dict(copied, strict=False)
        logger.info(
            "Initialized %d policy graph tensors from PEXGNN checkpoint %s",
            len(copied),
            resolved,
        )

    def forward(self, placement: Tensor) -> tuple[Tensor, Tensor]:
        """Encode a batch of placements of the circuit.

        Args:
            placement: (B, N, F) placement features per component, from
                ``env.states2policy``.

        Returns:
            Component embeddings (B, N, hidden) and net embeddings
            (B, M, hidden), M = number of nets.
        """
        B, N, M = placement.shape[0], self.n_components, self.n_nets
        comp_static = (
            self.component_encoder(self.comp_feat)
            + self.device_type_embedding(self.device_type)
            + self.model_embedding(self.model)
        )
        x = {
            "component": (comp_static + self.placement_encoder(placement)).reshape(
                B * N, -1
            ),
            "net": self.net_encoder(self.net_feat).repeat(B, 1),
        }
        # The same graph B times: shift the node indices of copy b by b*N
        # (components) and b*M (nets).
        shift = torch.arange(B, device=placement.device)
        src = (self.edge_index[0] + N * shift[:, None]).reshape(-1)
        dst = (self.edge_index[1] + M * shift[:, None]).reshape(-1)
        edge_index = {
            PIN_EDGE: torch.stack([src, dst]),
            PIN_EDGE_REVERSE: torch.stack([dst, src]),
        }
        e = self.edge_encoder(self.edge_feat) + self.terminal_embedding(
            self.terminal_id
        )
        edge_attr = {PIN_EDGE: e.repeat(B, 1), PIN_EDGE_REVERSE: e.repeat(B, 1)}
        for conv, norms in zip(self.convs, self.norms, strict=True):
            updated = conv(x, edge_index, edge_attr)
            for node_type, residual in x.items():
                # A node type with no incoming edge gets no update.
                if node_type not in updated:
                    continue
                norm = cast(nn.ModuleDict, norms)[node_type]
                x[node_type] = residual + F.relu(norm(updated[node_type]))
        return x["component"].reshape(B, N, -1), x["net"].reshape(B, M, -1)


class StateEncoder(nn.Module):
    """Encodes a state into node embeddings, grid features and a state vector."""

    def __init__(
        self,
        env: PlacementEnv,
        hidden: int,
        conv_channels: int,
        n_graph_layers: int,
        surrogate_checkpoint: str | None = None,
    ) -> None:
        """Build the grid ConvNet, the circuit GNN and the fusion MLP."""
        super().__init__()
        self.H, self.W, self.N, self.F = env.policy_layout
        self.n_grid = env.n_grid_channels
        c = conv_channels
        self.graph = CircuitGraphEncoder(
            env.circuit_graph(),
            self.F,
            hidden,
            n_graph_layers,
            env.num_component_models,
            surrogate_checkpoint=surrogate_checkpoint,
        )
        self.conv = nn.Sequential(
            nn.Conv2d(self.n_grid, c, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(),
        )
        # Fuses G (mean component and net embeddings), the grid features and
        # the stage into the state vector z.
        self.state_mlp = _mlp(2 * hidden + c + 3, hidden, hidden)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Unflattens ``env.states2policy`` features and encodes them.

        Returns ``h`` (B, N, hidden) component embeddings, ``fmap`` (B, C, H, W)
        grid features, ``z`` (B, hidden) state embedding, ``h_selected``
        (B, hidden) embedding of the chosen component (zeros if none) and
        ``pos`` (B, 2), the chosen position normalised to [0, 1].
        """
        B, H, W, N, F = x.shape[0], self.H, self.W, self.N, self.F
        g = self.n_grid * H * W
        grids = x[:, :g].reshape(B, self.n_grid, H, W)
        nodes = x[:, g : g + N * F].reshape(B, N, F)
        stage = x[:, g + N * F : g + N * F + 3]
        h, h_net = self.graph(nodes)
        # G: one vector for the whole updated circuit graph.
        graph_embedding = torch.cat(
            [h.mean(1), h_net.mean(1) if h_net.shape[1] else torch.zeros_like(h[:, 0])],
            -1,
        )
        fmap = self.conv(grids)
        z = self.state_mlp(torch.cat([graph_embedding, fmap.mean((2, 3)), stage], -1))
        h_selected = (h * nodes[..., F - 1 :]).sum(1)
        return {
            "h": h,
            "fmap": fmap,
            "z": z,
            "h_selected": h_selected,
            "pos": x[:, -2:],
        }


class ComponentModel(nn.Module):
    """P(d | s): one logit per component; ``uniform`` makes it a random sampler."""

    def __init__(self, hidden: int, mode: str = "learned") -> None:
        """``mode``: ``learned`` (MLP head) or ``uniform`` (all logits 0)."""
        super().__init__()
        if mode not in ("learned", "uniform"):
            raise ValueError(f"Unknown component_model {mode!r}.")
        self.mode = mode
        self.head = _mlp(2 * hidden, hidden, 1) if mode == "learned" else None

    def forward(self, h: Tensor, z: Tensor) -> Tensor:
        """Return one logit per component, shape (B, N)."""
        if self.head is None:
            return torch.zeros(h.shape[:2], dtype=h.dtype, device=h.device)
        z_nodes = z[:, None].expand(-1, h.shape[1], -1)
        return self.head(torch.cat([h, z_nodes], -1)).squeeze(-1)


class SpatialModel(nn.Module):
    """P(x, y | d, s): an H x W logit map, conditioned on the chosen component."""

    def __init__(self, hidden: int, conv_channels: int) -> None:
        """Build the conv head that scores every grid cell."""
        super().__init__()
        c = conv_channels
        self.cond = nn.Linear(2 * hidden, c)
        self.head = nn.Sequential(
            nn.Conv2d(2 * c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, 1, 1)
        )

    def forward(self, fmap: Tensor, z: Tensor, h_selected: Tensor) -> Tensor:
        """Returns logits of shape (B, H, W)."""
        bias = self.cond(torch.cat([z, h_selected], -1))[:, :, None, None]
        return self.head(torch.cat([fmap, bias.expand_as(fmap)], 1)).squeeze(1)


class OrientationModel(nn.Module):
    """P(o | x, y, d, s): orientation logits given the component and its position."""

    def __init__(self, hidden: int, n_orientations: int) -> None:
        """Build the MLP head that scores each orientation."""
        super().__init__()
        self.head = _mlp(2 * hidden + 2, hidden, n_orientations)

    def forward(self, h: Tensor, z: Tensor, pos: Tensor) -> Tensor:
        """Returns logits of shape (B, N, No): one row per candidate component."""
        n = h.shape[1]
        z_nodes = z[:, None].expand(-1, n, -1)
        return self.head(torch.cat([z_nodes, h, pos[:, None].expand(-1, n, -1)], -1))


class PlacementNet(nn.Module):
    """Maps ``env.states2policy`` features to logits over ``env.action_space``."""

    def __init__(
        self,
        env: PlacementEnv,
        hidden: int = 64,
        conv_channels: int = 16,
        n_graph_layers: int = 2,
        component_model: str = "learned",
        surrogate_checkpoint: str | None = None,
    ) -> None:
        """Build the encoder and the three models."""
        super().__init__()
        self.encoder = StateEncoder(
            env,
            hidden,
            conv_channels,
            n_graph_layers,
            surrogate_checkpoint=surrogate_checkpoint,
        )
        self.component_model = ComponentModel(hidden, component_model)
        self.spatial_model = SpatialModel(hidden, conv_channels)
        self.orientation_model = OrientationModel(hidden, env.n_orientations)
        self.eos_head = nn.Linear(hidden, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Return logits in action-space order: components, cells, orientations, EOS."""
        e = self.encoder(x)
        component_logits = self.component_model(e["h"], e["z"])
        position_logits = self.spatial_model(e["fmap"], e["z"], e["h_selected"])
        orientation_logits = self.orientation_model(e["h"], e["z"], e["pos"])
        return torch.cat(
            [
                component_logits,
                position_logits.flatten(1),  # row-major (y, x), as in the env
                orientation_logits.flatten(1),  # (component, orientation)
                self.eos_head(e["z"]),
            ],
            dim=1,
        )


class PlacementPolicy(Policy):
    """Library ``Policy`` that adds the ``placement`` model type."""

    def __init__(
        self,
        config: Any,
        env: PlacementEnv,
        device: Any,
        float_precision: Any,
        base: Any = None,
    ) -> None:
        """Store the env, then let the library build the model."""
        self.env = env
        super().__init__(config, env, device, float_precision, base)

    def parse_config(self, config: Any) -> None:
        """Read the placement options from the policy config."""
        super().parse_config(config)
        config = config or {}
        self.conv_channels = int(config.get("conv_channels", 16))
        self.n_graph_layers = int(config.get("n_graph_layers", 2))
        self.component_model = str(config.get("component_model", "learned"))
        self.surrogate_checkpoint = config.get("surrogate_checkpoint")

    def instantiate(self) -> None:
        """Build ``PlacementNet`` for ``type: placement``, else defer to the library."""
        if self.type != "placement":
            super().instantiate()
            return
        self.model = PlacementNet(
            self.env,
            hidden=self.n_hid or 64,
            conv_channels=self.conv_channels,
            n_graph_layers=self.n_graph_layers,
            component_model=self.component_model,
            surrogate_checkpoint=self.surrogate_checkpoint,
        ).to(device=self.device, dtype=self.float)
        self.is_model = True
