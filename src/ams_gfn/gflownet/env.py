"""Sequential AMS device placement as a ``gflownet`` environment.

Like the library's Tetris env (also a sequential placement of pieces on a grid),
this subclasses ``GFlowNetEnv`` directly.

State (a flat list of ints):

    [stage, device, x, y, x_0, y_0, o_0, ..., x_{N-1}, y_{N-1}, o_{N-1}]

- ``stage``: which sub-action comes next (see ``Stage``).
- ``device`` / ``x, y``: the device and position chosen in the current
  macro-step, ``-1`` when not chosen yet.
- ``x_i, y_i, o_i``: ``U``, the committed placement of device ``i``, ``-1`` if
  unplaced.

``S_t = [O, D, G]`` are features derived from ``U`` in ``states2policy``: the
occupancy grid ``O``, the placed-device mask ``D``, and per-device node features
that the policy's graph encoder turns into ``G``.

Actions (tuples of 3 ints, one flat action space, TSDD Table 1):

- ``(0, d, 0)``: choose device ``d``.                    DEVICE -> POSITION
- ``(1, x, y)``: put the chosen device's corner at ``(x, y)``. POSITION -> ORIENTATION
- ``(2, d, o)``: commit device ``d`` with orientation ``o``. ORIENTATION -> DEVICE
- ``(-1, -1, -1)``: EOS, valid once every device is placed or at a dead end.

The device is repeated in orientation actions so that, with a learned order, the
parents of a committed state (one per placed device) are reached by distinct
backward actions, as the library requires.
"""

from collections.abc import Sequence
from enum import IntEnum
from typing import Any

import numpy as np
import torch
from gflownet.envs.base import GFlowNetEnv
from gflownet.utils.common import tfloat

from ams_gfn.gflownet.geometry import fit_mask, occupancy_grid
from ams_gfn.gflownet.spec import CircuitSpec, Placement

State = list[int]
Action = tuple[int, int, int]

# Positions in the state list: state[_STAGE] is the stage, state[_DEVICE] the
# chosen device, state[_X] / state[_Y] the chosen cell. The placements start at
# _OFFSET: device d is at state[_OFFSET + 3*d : _OFFSET + 3*d + 3] = [x, y, o].
_STAGE, _DEVICE, _X, _Y, _OFFSET = 0, 1, 2, 3, 4


class Stage(IntEnum):
    """Which sub-action the state is waiting for."""

    DEVICE = 0
    POSITION = 1
    ORIENTATION = 2


class PlacementEnv(GFlowNetEnv):
    """Place each device of a circuit on an ``H x W`` grid.

    Args:
        devices: Devices to place, as ``DeviceSpec`` or mappings with ``name``,
            ``width`` and ``height`` in grid cells.
        nets: Each net as the device indices it connects.
        net_names: Optional name per net (same order as ``nets``).
        circuit_name: Name of the circuit.
        height: Number of grid rows (H).
        width: Number of grid columns (W).
        cell_um: Physical size of one cell in micrometres.
            TODO: agree on a value.
        spacing: Minimum spacing between devices in cells (delta_DRC).
        orientation_swaps: One entry per orientation; ``True`` swaps the
            footprint's width and height. The default reads orientations 0..3 as
            N, FN, FS, S, the convention of ALIGN, which the OSIRIS router uses
            (no 90-degree rotations, so the footprint never changes). Use
            (False, True, False, True) for R0, R90, R180, R270.
            Checked on 60 OSIRIS layouts (all 5 families): tiles only use
            N, S, FS, FN.
        fixed_order: Place devices in a fixed order (one parent per state,
            P_B = 1). If false the policy chooses the order, and the backward
            policy spreads over the t placed devices.
        order: The fixed order. ``"connectivity"`` (default) starts from the
            most-connected device, then repeatedly takes the unplaced device
            most strongly connected to those already placed, so each device is
            placed after its net partners. This heuristic lets the policy put
            a device next to the devices it connects to, instead of placing
            them all and connecting them afterwards. ``"given"`` uses the
            device order.
        **kwargs: Passed to ``GFlowNetEnv`` (device, float_precision, ...).
    """

    def __init__(
        self,
        devices: Sequence[Any],
        nets: Sequence[Sequence[int]] = (),
        net_names: Sequence[str] = (),
        circuit_name: str = "circuit",
        height: int = 100,
        width: int = 100,
        cell_um: float = 0.1,
        spacing: int = 0,
        orientation_swaps: Sequence[bool] = (False, False, False, False),
        fixed_order: bool = True,
        order: str = "connectivity",
        **kwargs: Any,
    ) -> None:
        """Build the env; the arguments are described in the class docstring."""
        self.circuit = CircuitSpec.build(circuit_name, devices, nets, net_names)
        self.height = int(height)
        self.width = int(width)
        self.cell_um = float(cell_um)
        self.spacing = int(spacing)
        self.orientation_swaps = tuple(bool(s) for s in orientation_swaps)
        self.fixed_order = bool(fixed_order)
        if order not in ("connectivity", "given"):
            raise ValueError(f"Unknown order {order!r}.")
        self.order_mode = order
        # Clique-model connectivity: a net of k devices adds 1/(k-1) to each pair.
        # Used for the placement order and for the policy's partner map.
        self.connectivity = self._connectivity_matrix()
        self.order = self._placement_order()
        # Device -> its position in the order (used to find the last placed one).
        self._rank = {d: r for r, d in enumerate(self.order)}

        n, n_o = self.n_devices, self.n_orientations
        # Empty board: waiting for a device, nothing chosen, nothing placed.
        self.source: State = [int(Stage.DEVICE), -1, -1, -1] + [-1] * (3 * n)
        self.eos: Action = (-1, -1, -1)
        # Offsets of each action group in the flat action space, which is laid
        # out as [N device actions | H*W position actions | N*No orientation
        # actions | EOS] (see get_action_space).
        self._pos_offset = n
        self._ori_offset = n + self.height * self.width
        self._eos_index = self._ori_offset + n * n_o
        # Node features per device: w, h, placed, x, y, orientation one-hot, selected.
        self.n_node_features = 6 + n_o
        # Grid channels for the policy: occupancy, and net partners of the chosen
        # device (see states2policy).
        self.n_grid_channels = 2
        super().__init__(**kwargs)

    @property
    def n_devices(self) -> int:
        """Number of devices to place (N)."""
        return self.circuit.n_devices

    @property
    def n_orientations(self) -> int:
        """Number of orientations per device (No)."""
        return len(self.orientation_swaps)

    def footprint(self, device: int, orientation: int) -> tuple[int, int]:
        """``(width, height)`` of a device in cells, after orientation."""
        spec = self.circuit.devices[device]
        if self.orientation_swaps[orientation]:
            return spec.height, spec.width
        return spec.width, spec.height

    def _connectivity_matrix(self) -> np.ndarray:
        n = self.n_devices
        # w[i, j] = how strongly devices i and j are connected (0 = no shared net).
        w = np.zeros((n, n), dtype=np.float64)
        for net in self.circuit.nets:
            members = sorted(set(net))
            # A net with one device connects nothing.
            if len(members) < 2:
                continue
            # Big nets (e.g. a bias line to many devices) count less per pair.
            weight = 1.0 / (len(members) - 1)
            for i in members:
                for j in members:
                    if i != j:
                        w[i, j] += weight
        return w

    def _placement_order(self) -> list[int]:
        n = self.n_devices
        if self.order_mode == "given" or n == 0:
            return list(range(n))
        # Total connection strength of each device to all the others.
        degree = self.connectivity.sum(1)
        area = [d.width * d.height for d in self.circuit.devices]

        def key(d: int, links: float) -> tuple[float, float, int, int]:
            # Ties: more total connectivity, then larger device, then lower index.
            return (links, float(degree[d]), area[d], -d)

        order: list[int] = []
        remaining = set(range(n))
        while remaining:
            # Next device: the one most connected to the devices already in the
            # order. For the first pick nothing is placed, so links are 0 for
            # all and the most-connected device overall wins.
            best = max(
                remaining,
                key=lambda d: key(d, float(self.connectivity[d, order].sum())),
            )
            order.append(best)
            remaining.remove(best)
        return order

    def get_action_space(self) -> list[Action]:
        """All actions: devices, then grid cells, then orientations, then EOS."""
        n, n_o = self.n_devices, self.n_orientations
        actions: list[Action] = [(0, d, 0) for d in range(n)]
        actions += [(1, x, y) for y in range(self.height) for x in range(self.width)]
        actions += [(2, d, o) for d in range(n) for o in range(n_o)]
        actions.append(self.eos)
        return actions

    def _get_max_trajectory_length(self) -> int:
        # 3 sub-steps per device, plus EOS.
        return 3 * self.n_devices + 1

    def copy_state(self, state: State) -> State:
        """Cheap copy of a flat int-list state (overrides the generic deepcopy).

        Used by ``reset``/``set_state`` in library versions that have the
        ``copy_state`` hook; harmless on versions that do not.
        """
        return list(state)

    def placements(self, state: State | None = None) -> list[Placement | None]:
        """``U``: the committed placement of every device, ``None`` if unplaced."""
        return self.decode_placements(self._get_state(state)[_OFFSET:])

    def decode_placements(self, u: Sequence[float]) -> list[Placement | None]:
        """Decode a flat ``[x_0, y_0, o_0, ...]`` sequence (``-1`` = unplaced).

        Accepts the tail of a state or a flattened ``states2proxy`` row.
        """
        out: list[Placement | None] = []
        for d in range(self.n_devices):
            x, y, o = (int(v) for v in u[3 * d : 3 * d + 3])
            out.append(None if x < 0 else Placement(x, y, o))
        return out

    def placed_mask(self, state: State | None = None) -> np.ndarray:
        """``D``: boolean vector, True for placed devices."""
        return np.array([p is not None for p in self.placements(state)], dtype=bool)

    def is_complete(self, state: State | None = None) -> bool:
        """All devices placed and no macro-step in progress."""
        state = self._get_state(state)
        return state[_STAGE] == Stage.DEVICE and bool(self.placed_mask(state).all())

    def occupancy(self, state: State | None = None) -> np.ndarray:
        """``O``: boolean (H, W) occupancy grid of the committed placements."""
        rects = [
            (p.x, p.y, *self.footprint(d, p.orientation))
            for d, p in enumerate(self.placements(state))
            if p is not None
        ]
        return occupancy_grid(self.height, self.width, rects)

    def _fit_masks(self, occupancy: np.ndarray, device: int) -> np.ndarray:
        """Boolean (No, H, W): legal top-left cells per orientation."""
        return np.stack(
            [
                fit_mask(occupancy, *self.footprint(device, o), self.spacing)
                for o in range(self.n_orientations)
            ]
        )

    def _selectable_devices(self, state: State) -> list[int]:
        placements = self.placements(state)
        if self.fixed_order:
            # Only the first unplaced device in the order can be chosen.
            nxt = next((d for d in self.order if placements[d] is None), None)
            return [] if nxt is None else [nxt]
        return [d for d, p in enumerate(placements) if p is None]

    def get_mask_invalid_actions_forward(
        self, state: State | None = None, done: bool | None = None
    ) -> list[bool]:
        """True marks an invalid action."""
        state = self._get_state(state)
        done = self._get_done(done)
        # Start with every action invalid, then allow (set False) the valid ones.
        mask = np.ones(self.action_space_dim, dtype=bool)
        if done:
            return mask.tolist()

        occ = self.occupancy(state)
        stage = state[_STAGE]
        if stage == Stage.DEVICE:
            # Everything placed: the only valid action is EOS.
            if self.is_complete(state):
                mask[self._eos_index] = False
                return mask.tolist()
            # A device can be chosen only if it fits somewhere, in any orientation.
            for d in self._selectable_devices(state):
                mask[d] = not self._fit_masks(occ, d).any()
            if mask[: self.n_devices].all():
                # Dead end: no remaining device fits. Allow EOS so the trajectory
                # terminates; the proxy scores incomplete placements poorly.
                mask[self._eos_index] = False
        elif stage == Stage.POSITION:
            # A cell is valid if the chosen device fits there in at least one
            # orientation. reshape(-1) flattens (H, W) row by row, the same order
            # as the position actions.
            fits = self._fit_masks(occ, state[_DEVICE]).any(axis=0)
            mask[self._pos_offset : self._ori_offset] = ~fits.reshape(-1)
        else:
            # Orientation stage: only the orientations that fit at the chosen
            # cell, and only in the chosen device's block of actions.
            d, x, y = state[_DEVICE], state[_X], state[_Y]
            ok = self._fit_masks(occ, d)[:, y, x]
            start = self._ori_offset + d * self.n_orientations
            mask[start : start + self.n_orientations] = ~ok
        return mask.tolist()

    def get_parents(
        self,
        state: State | None = None,
        done: bool | None = None,
        action: Action | None = None,
    ) -> tuple[list[State], list[Action]]:
        """Return the states one step before ``state``, and the actions from each.

        Each parent undoes the last sub-step. A committed state has one parent
        per device that could have been placed last (only one with a fixed
        order).
        """
        state = self._get_state(state)
        done = self._get_done(done)
        # A finished state's parent is the same state before EOS.
        if done:
            return [state], [self.eos]

        stage = state[_STAGE]
        # Waiting for a position: undo "choose device" (forget the device).
        if stage == Stage.POSITION:
            parent = list(state)
            parent[_STAGE], parent[_DEVICE] = int(Stage.DEVICE), -1
            return [parent], [(0, state[_DEVICE], 0)]
        # Waiting for an orientation: undo "choose position" (forget x, y).
        if stage == Stage.ORIENTATION:
            parent = list(state)
            parent[_STAGE], parent[_X], parent[_Y] = int(Stage.POSITION), -1, -1
            return [parent], [(1, state[_X], state[_Y])]

        # Committed state: un-place one device. With a fixed order only the last
        # placed device can be removed; otherwise any placed device can.
        placed = [d for d, p in enumerate(self.placements(state)) if p is not None]
        if self.fixed_order and placed:
            placed = [max(placed, key=self._rank.__getitem__)]
        parents, actions = [], []
        for d in placed:
            # The parent is the state just before d was committed: d is unplaced
            # again and waiting for its orientation at (x, y).
            x, y, o = state[_OFFSET + 3 * d : _OFFSET + 3 * d + 3]
            parent = list(state)
            parent[_OFFSET + 3 * d : _OFFSET + 3 * d + 3] = [-1, -1, -1]
            parent[_STAGE], parent[_DEVICE] = int(Stage.ORIENTATION), d
            parent[_X], parent[_Y] = x, y
            parents.append(parent)
            actions.append((2, d, o))
        return parents, actions

    def step(
        self, action: Action, skip_mask_check: bool = False
    ) -> tuple[State, Action, bool]:
        """Apply ``action`` and return ``(new state, action, whether it was valid)``."""
        do_step, self.state, action = self._pre_step(
            action, skip_mask_check=skip_mask_check or self.skip_mask_check
        )
        if not do_step:
            return self.state, action, False
        if action == self.eos:
            self.done = True
            self.n_actions += 1
            return self.state, action, True

        kind, a, b = action
        state = list(self.state)
        if kind == 0:
            # Choose device a; next we wait for a position.
            state[_STAGE], state[_DEVICE] = int(Stage.POSITION), a
        elif kind == 1:
            # Choose cell (a, b) = (x, y); next we wait for an orientation.
            state[_STAGE], state[_X], state[_Y] = int(Stage.ORIENTATION), a, b
        else:
            # Commit device a at the chosen (x, y) with orientation b, then clear
            # the macro-step so the next device can be chosen.
            state[_OFFSET + 3 * a : _OFFSET + 3 * a + 3] = [state[_X], state[_Y], b]
            state[_STAGE:_OFFSET] = [int(Stage.DEVICE), -1, -1, -1]
        self.state = state
        self.n_actions += 1
        return self.state, action, True

    @property
    def policy_layout(self) -> tuple[int, int, int, int]:
        """``(H, W, N, F)`` used to unflatten ``states2policy`` in the policy."""
        return self.height, self.width, self.n_devices, self.n_node_features

    def partner_map(self, state: State | None = None) -> np.ndarray:
        """Float (H, W): where the chosen device's placed net partners sit.

        Each placed device sharing a net with the chosen device is drawn with its
        connection strength, normalised so the strongest partner is 1. All zeros
        when no device is chosen yet or none of its partners is placed.
        """
        state = self._get_state(state)
        grid = np.zeros((self.height, self.width), dtype=np.float32)
        d = state[_DEVICE]
        if d < 0:
            return grid
        weights = self.connectivity[d]
        top = weights.max()
        if top <= 0:
            return grid
        for j, p in enumerate(self.placements(state)):
            if p is None or weights[j] <= 0:
                continue
            w, h = self.footprint(j, p.orientation)
            region = grid[p.y : p.y + h, p.x : p.x + w]
            np.maximum(region, weights[j] / top, out=region)
        return grid

    def states2policy(self, states: Sequence[State]) -> torch.Tensor:
        """Turn states into the flat feature rows that the policy reads.

        Each row is::

            [O (H*W), partners (H*W), nodes (N*F), stage one-hot (3), x/W, y/H]

        ``O`` is the occupancy grid and ``partners`` is ``partner_map``. Node
        features: ``[w/W, h/H, placed, x/W, y/H, orientation one-hot, selected]``.
        """
        H, W, n, f = self.policy_layout
        # Length of the two grid channels together.
        g = self.n_grid_channels * H * W
        # Device sizes, divided by the grid size so they are in [0, 1].
        sizes = np.array(
            [[s.width / W, s.height / H] for s in self.circuit.devices],
            dtype=np.float32,
        )
        # One row per state: grids + node features + stage one-hot (3) + x, y (2).
        out = np.zeros((len(states), g + n * f + 5), dtype=np.float32)
        for b, state in enumerate(states):
            nodes = np.zeros((n, f), dtype=np.float32)
            nodes[:, :2] = sizes
            for d, p in enumerate(self.placements(state)):
                if p is not None:
                    # placed flag, position, and orientation one-hot.
                    nodes[d, 2:5] = (1.0, p.x / W, p.y / H)
                    nodes[d, 5 + p.orientation] = 1.0
            # Last feature marks the device chosen in the current macro-step.
            if state[_DEVICE] >= 0:
                nodes[state[_DEVICE], f - 1] = 1.0
            # Fill the row block by block, in the order of the docstring.
            out[b, : H * W] = self.occupancy(state).reshape(-1)
            out[b, H * W : g] = self.partner_map(state).reshape(-1)
            out[b, g : g + n * f] = nodes.reshape(-1)
            out[b, g + n * f + state[_STAGE]] = 1.0
            # Chosen cell, if any (the last two entries stay 0 otherwise).
            if state[_X] >= 0:
                out[b, -2:] = (state[_X] / W, state[_Y] / H)
        return tfloat(out, device=self.device, float_type=self.float)

    def states2proxy(self, states: Sequence[State]) -> torch.Tensor:
        """``(B, N, 3)`` tensor of ``(x, y, orientation)`` per device (-1: unplaced)."""
        u = [s[_OFFSET:] for s in states]
        return tfloat(u, device=self.device, float_type=self.float).reshape(
            len(states), self.n_devices, 3
        )

    def state2readable(self, state: State | None = None) -> str:
        """``"stage device x y | x,y,o x,y,o ..."``."""
        state = self._get_state(state)
        head = " ".join(str(v) for v in state[:_OFFSET])
        body = " ".join(
            ",".join(str(v) for v in state[_OFFSET + 3 * d : _OFFSET + 3 * d + 3])
            for d in range(self.n_devices)
        )
        return f"{head} | {body}"

    def readable2state(self, readable: str) -> State:
        """Inverse of ``state2readable``."""
        head, body = readable.split("|")
        state = [int(v) for v in head.split()]
        for triple in body.split():
            state += [int(v) for v in triple.split(",")]
        return state

    def placement_by_device(
        self, state: State | None = None
    ) -> dict[str, tuple[int, int, int]]:
        """Device name -> ``(x, y, orientation)`` in grid cells, placed devices only."""
        return {
            self.circuit.devices[d].name: (p.x, p.y, p.orientation)
            for d, p in enumerate(self.placements(state))
            if p is not None
        }

    def to_placement_dict(
        self,
        state: State | None = None,
        placements: Sequence[Placement | None] | None = None,
    ) -> dict[str, Any]:
        """JSON-serialisable placement in micrometres, to hand to the router.

        Pass ``placements`` (e.g. from ``decode_placements``) instead of a state
        when working from proxy tensors.

        TODO: OSIRIS takes per-tile offsets from its baseline layout, not
        absolute positions; convert here or in ``routing.OsirisRouter``, and
        switch to the data pipeline's Circuit <-> JSON converter once it lands.
        """
        if placements is None:
            placements = self.placements(state)
        devices = []
        for d, p in enumerate(placements):
            if p is None:
                continue
            w, h = self.footprint(d, p.orientation)
            devices.append(
                {
                    "name": self.circuit.devices[d].name,
                    "x_um": p.x * self.cell_um,
                    "y_um": p.y * self.cell_um,
                    "width_um": w * self.cell_um,
                    "height_um": h * self.cell_um,
                    "orientation": p.orientation,
                }
            )
        return {
            "circuit": self.circuit.name,
            "cell_um": self.cell_um,
            "devices": devices,
        }

    def to_circuit_graph(
        self,
        state: State | None = None,
        placements: Sequence[Placement | None] | None = None,
    ) -> dict[str, Any]:
        """The circuit graph updated with the current placement, as JSON-able dict.

        Device nodes carry their size and (if placed) position and orientation;
        nets list the device names they connect. This is the "circuit graph to
        JSON" output of issue #5.
        """
        if placements is None:
            placements = self.placements(state)
        cell = self.cell_um
        nodes = []
        for d, (spec, p) in enumerate(
            zip(self.circuit.devices, placements, strict=True)
        ):
            node: dict[str, Any] = {
                "name": spec.name,
                "width_um": spec.width * cell,
                "height_um": spec.height * cell,
                "placed": p is not None,
            }
            if p is not None:
                w, h = self.footprint(d, p.orientation)
                node.update(
                    x_um=p.x * cell,
                    y_um=p.y * cell,
                    placed_width_um=w * cell,
                    placed_height_um=h * cell,
                    orientation=p.orientation,
                )
            nodes.append(node)
        names = self.circuit.net_names or tuple(
            f"net{i}" for i in range(len(self.circuit.nets))
        )
        nets = [
            {"name": name, "devices": [self.circuit.devices[d].name for d in net]}
            for name, net in zip(names, self.circuit.nets, strict=True)
        ]
        return {
            "circuit": self.circuit.name,
            "cell_um": cell,
            "devices": nodes,
            "nets": nets,
        }
