"""Forward policy for ``PlacementEnv``, pluggable into the ``gflownet`` library.

Use it with ``policy._target_: ams_gfn.gflownet.policy.PlacementPolicy`` and
``policy.forward.type: placement``. Other types (``mlp``, ``uniform``, ...) fall
back to the library's ``Policy``, so the backward policy can stay uniform.

Structure (issue #5): a shared ``StateEncoder`` and three policy models,

- ``ComponentModel``:      P(d | s); learned, or uniform (a random sampler)
- ``SpatialModel``:     P(x, y | d, s), an H x W logit map over the grid
- ``OrientationModel``: P(o | x, y, d, s)

plus an EOS logit. One forward pass returns logits over the library's flat
action space ``[components | positions | (component, orientation) | EOS]``; the library
masks out everything but the current sub-step's actions.

The encoder sees the updated circuit graph (component nodes with placed / position /
orientation features, message passing along nets) and, through a ConvNet, the
occupancy grid and the map of the chosen component's placed net partners.

TODO: replace ``ComponentGraphEncoder`` with the GraphState encoder of issue #4.
"""

from typing import Any

import torch
from gflownet.policy.base import Policy
from torch import Tensor, nn

from ams_gfn.gflownet.env import PlacementEnv


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def component_adjacency(env: PlacementEnv) -> Tensor:
    """Row-normalised component-component connectivity (clique model over nets)."""
    adj = torch.as_tensor(env.connectivity, dtype=torch.float32)
    return adj / adj.sum(-1, keepdim=True).clamp(min=1e-12)


class ComponentGraphEncoder(nn.Module):
    """Residual message passing over the component-component connectivity."""

    def __init__(self, in_dim: int, hidden: int, n_layers: int, adjacency: Tensor):
        """``adjacency``: (N, N) connectivity matrix used to pass messages."""
        super().__init__()
        self.register_buffer("adj", adjacency)
        self.inp = _mlp(in_dim, hidden, hidden)
        self.layers = nn.ModuleList(
            _mlp(2 * hidden, hidden, hidden) for _ in range(n_layers)
        )

    def forward(self, nodes: Tensor) -> Tensor:
        """Return one embedding per component, shape (B, N, hidden)."""
        h = self.inp(nodes)
        for layer in self.layers:
            h = h + layer(torch.cat([h, self.adj @ h], dim=-1))
        return h


class StateEncoder(nn.Module):
    """Encodes a state into node embeddings, grid features and a state vector."""

    def __init__(
        self, env: PlacementEnv, hidden: int, conv_channels: int, n_graph_layers: int
    ) -> None:
        """Build the grid CNN, the graph encoder and the summary MLP."""
        super().__init__()
        self.H, self.W, self.N, self.F = env.policy_layout
        self.n_grid = env.n_grid_channels
        c = conv_channels
        self.graph = ComponentGraphEncoder(
            self.F, hidden, n_graph_layers, component_adjacency(env)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(self.n_grid, c, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(),
        )
        self.state_mlp = _mlp(hidden + c + 3, hidden, hidden)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Unflattens ``env.states2policy`` features and encodes them.

        Returns ``h`` (B, N, hidden) node embeddings, ``fmap`` (B, C, H, W) grid
        features, ``z`` (B, hidden) state embedding, ``h_selected`` (B, hidden)
        embedding of the chosen component (zeros if none) and ``pos`` (B, 2), the
        chosen position normalised to [0, 1].
        """
        B, H, W, N, F = x.shape[0], self.H, self.W, self.N, self.F
        g = self.n_grid * H * W
        grids = x[:, :g].reshape(B, self.n_grid, H, W)
        nodes = x[:, g : g + N * F].reshape(B, N, F)
        stage = x[:, g + N * F : g + N * F + 3]
        h = self.graph(nodes)
        fmap = self.conv(grids)
        z = self.state_mlp(torch.cat([h.mean(1), fmap.mean((2, 3)), stage], -1))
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
    ) -> None:
        """Build the encoder and the three models."""
        super().__init__()
        self.encoder = StateEncoder(env, hidden, conv_channels, n_graph_layers)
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
        ).to(device=self.device, dtype=self.float)
        self.is_model = True
