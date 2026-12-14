"""Placement GFlowNet that starts from a baseline layout instead of an empty grid.

``BaselineMovesEnv`` is ``PlacementEnv`` with another meaning for "unplaced":
every component starts at its baseline position, and the policy chooses which
ones to move. The sub-steps, the state and the policy network are the same:

1. choose a component that has not moved yet, or stop (EOS);
2. choose its new position, in a window around its baseline position;
3. choose its mirroring, relative to the baseline.

A component moves at most once, and never onto another one. Moving A then B
gives the same layout as B then A, so a state has several parents and P_B is
uniform over them.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from gflownet.utils.common import tfloat

from ams_gfn.gflownet.env import (
    _COMPONENT,
    _OFFSET,
    _STAGE,
    _X,
    _Y,
    Action,
    PlacementEnv,
    Stage,
    State,
)

# (x, y) signs of the orientations R0, MY, MX, R180.
MIRROR_SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))


class BaselineMovesEnv(PlacementEnv):
    """Move and mirror components of a baseline layout.

    In a state, ``x_i, y_i`` are cells of component ``i``'s window: the middle
    cell ``(radius, radius)`` is its baseline position. ``-1`` means that it has
    not moved. Orientation 0 keeps the baseline's mirroring.

    Args:
        names: Component names.
        sizes_nm: ``(width, height)`` per component.
        baseline_nm: ``(left, bottom)`` per component in the baseline.
        nets: As in ``PlacementEnv``.
        radius: Furthest move in x and in y, in steps.
        step_nm: ``(x, y)`` size of one step. Use a multiple of the routing
            tracks' pitch, so that moved components stay on the tracks.
        kwargs: Passed to ``PlacementEnv``.
    """

    def __init__(
        self,
        names: Sequence[str],
        sizes_nm: Sequence[Sequence[int]],
        baseline_nm: Sequence[Sequence[int]],
        nets: Sequence[Any] = (),
        radius: int = 4,
        step_nm: tuple[int, int] = (860, 840),
        **kwargs: Any,
    ) -> None:
        """Check the baseline and build the windows."""
        self.sizes_nm = np.asarray(sizes_nm, dtype=np.int64)
        self.baseline_nm = np.asarray(baseline_nm, dtype=np.int64)
        self.radius = int(radius)
        self.step_nm = tuple(int(v) for v in step_nm)
        side = 2 * self.radius + 1
        # Offset in nm of every cell of the window: (side, side, 2), [y, x].
        k = np.arange(side) - self.radius
        self.offsets_nm = np.stack(
            np.meshgrid(k * self.step_nm[0], k * self.step_nm[1]), -1
        )
        super().__init__(
            components=[{"name": n, "width": 1, "height": 1} for n in names],
            nets=nets,
            height=side,
            width=side,
            fixed_order=False,
            **kwargs,
        )
        for c in range(self.n_components):
            if not self.free_cells(self.source, c)[self.radius, self.radius]:
                raise ValueError("Components overlap in the baseline.")
        # Number of ways to move each component while the others stay put.
        self.n_options = [
            int(self.free_cells(self.source, c).sum()) * self.n_orientations - 1
            for c in range(self.n_components)
        ]

    def _get_max_trajectory_length(self) -> int:
        return 3 * self.n_components + 1

    def positions_nm(self, state: State | None = None) -> np.ndarray:
        """``(left, bottom)`` of every component, ``(N, 2)``."""
        u = np.asarray(self._get_state(state)[_OFFSET:]).reshape(-1, 3)
        moved = u[:, 0] >= 0
        out = self.baseline_nm.copy()
        out[moved] += (u[moved, :2] - self.radius) * np.array(self.step_nm)
        return out

    def free_cells(self, state: State, c: int) -> np.ndarray:
        """Boolean (H, W): where component ``c`` overlaps no other component."""
        pos = self.positions_nm(state)
        others = [i for i in range(self.n_components) if i != c]
        lo = (self.baseline_nm[c] + self.offsets_nm)[:, :, None]
        hi = lo + self.sizes_nm[c]
        lo2, hi2 = pos[others], pos[others] + self.sizes_nm[others]
        return ~((lo < hi2) & (lo2 < hi)).all(-1).any(-1)

    def get_mask_invalid_actions_forward(
        self, state: State | None = None, done: bool | None = None
    ) -> list[bool]:
        """True marks an invalid action."""
        state, done = self._get_state(state), self._get_done(done)
        mask = np.ones(self.action_space_dim, dtype=bool)
        if done:
            return mask.tolist()
        if state[_STAGE] == Stage.COMPONENT:
            mask[: self.n_components] = np.asarray(state[_OFFSET::3]) >= 0
            mask[self._eos_index] = False
        elif state[_STAGE] == Stage.POSITION:
            free = self.free_cells(state, state[_COMPONENT])
            mask[self._pos_offset : self._ori_offset] = ~free.reshape(-1)
        else:
            start = self._ori_offset + state[_COMPONENT] * self.n_orientations
            mask[start : start + self.n_orientations] = False
            if state[_X] == self.radius and state[_Y] == self.radius:
                # Same place, same mirroring: the component would not change.
                mask[start] = True
        return mask.tolist()

    def get_parents(
        self,
        state: State | None = None,
        done: bool | None = None,
        action: Action | None = None,
    ) -> tuple[list[State], list[Action]]:
        """Return the parents of a state, as in ``PlacementEnv``.

        A move can be undone only if the component's baseline position is free.
        """
        state, done = self._get_state(state), self._get_done(done)
        parents, actions = super().get_parents(state, done, action)
        if done or state[_STAGE] != Stage.COMPONENT:
            return parents, actions
        middle = (self.radius, self.radius)
        keep = [
            i for i, a in enumerate(actions) if self.free_cells(state, a[1])[middle]
        ]
        return [parents[i] for i in keep], [actions[i] for i in keep]

    def states2policy(self, states: Sequence[State]) -> torch.Tensor:
        """Same layout as ``PlacementEnv.states2policy``.

        The two grids are, for the chosen component, the blocked cells of its
        window and the distance from each cell to its net partners.
        """
        H, W, n, f = self.policy_layout
        g = self.n_grid_channels * H * W
        out = np.zeros((len(states), g + n * f + 5), dtype=np.float32)
        scale = 10_000.0  # nm
        for b, state in enumerate(states):
            nodes = np.zeros((n, f), dtype=np.float32)
            nodes[:, :2] = self.sizes_nm / scale
            for c, p in enumerate(self.placements(state)):
                if p is not None:
                    nodes[c, 2:5] = (
                        1.0,
                        (p.x - self.radius) / self.radius,
                        (p.y - self.radius) / self.radius,
                    )
                    nodes[c, 5 + p.orientation] = 1.0
            c = state[_COMPONENT]
            if c >= 0:
                nodes[c, f - 1] = 1.0
                out[b, : H * W] = ~self.free_cells(state, c).reshape(-1)
                weights = self.connectivity[c]
                if weights.sum() > 0:
                    centres = self.positions_nm(state) + self.sizes_nm / 2
                    mine = self.baseline_nm[c] + self.offsets_nm + self.sizes_nm[c] / 2
                    d = np.abs(mine[:, :, None] - centres).sum(-1) @ weights
                    out[b, H * W : g] = (d / weights.sum() / scale).reshape(-1)
            out[b, g : g + n * f] = nodes.reshape(-1)
            out[b, g + n * f + state[_STAGE]] = 1.0
            if state[_X] >= 0:
                out[b, -2:] = (state[_X] / W, state[_Y] / H)
        return tfloat(out, device=self.device, float_type=self.float)

    def decode(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions in nm and mirror signs, ``(B, N, 2)`` each.

        ``states``: output of ``states2proxy``.
        """
        u = states.round().long().cpu()
        moved = (u[..., 0] >= 0)[..., None]
        step, base = torch.tensor(self.step_nm), torch.tensor(self.baseline_nm)
        pos = torch.where(moved, base + (u[..., :2] - self.radius) * step, base)
        signs = torch.tensor(MIRROR_SIGNS)[u[..., 2].clamp(min=0)]
        return pos, signs
