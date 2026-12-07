"""Sequential AMS component placement as a ``gflownet`` environment.

Like the library's Tetris env (also a sequential placement of pieces on a grid),
this subclasses ``GFlowNetEnv`` directly.

State (a flat list of ints):

    [stage, component, x, y, x_0, y_0, o_0, ..., x_{N-1}, y_{N-1}, o_{N-1}]

- ``stage``: which sub-action comes next (see ``Stage``).
- ``component`` / ``x, y``: the component and position chosen in the current
  macro-step, ``-1`` when not chosen yet.
- ``x_i, y_i, o_i``: ``U``, the committed placement of component ``i``, ``-1``
  if unplaced. ``o_i`` is an index into ``env.orientations``.

``S_t = [O, D, G]`` are features derived from ``U`` in ``states2policy``: the
occupancy grid ``O``, the placed-component mask ``D``, and per-component node
features that the policy's graph encoder turns into ``G``.

Actions (tuples of 3 ints, one flat action space, TSDD Table 1):

- ``(0, c, 0)``: choose component ``c``.               COMPONENT -> POSITION
- ``(1, x, y)``: put its top-left corner at ``(x, y)``. POSITION -> ORIENTATION
- ``(2, c, o)``: commit ``c`` with orientation ``o``.  ORIENTATION -> COMPONENT
- ``(-1, -1, -1)``: EOS, valid once every component is placed or at a dead end.

The component is repeated in orientation actions so that, with a learned order,
the parents of a committed state (one per placed component) are reached by
distinct backward actions, as the library requires.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import IntEnum
from typing import Any

import numpy as np
import torch
from gflownet.envs.base import GFlowNetEnv
from gflownet.utils.common import tfloat
from torch_geometric.data import HeteroData

from ams_gfn.data.converters.pyg import CircuitHeteroDataConverter
from ams_gfn.data.enum import CircuitStage, Orientation, OrientationType, TerminalType
from ams_gfn.data.types import Circuit, PinConnection
from ams_gfn.gflownet.geometry import fit_mask, occupancy_grid
from ams_gfn.gflownet.spec import DEFAULT_SUPPLY_NETS, CircuitSpec, Placement

State = list[int]
Action = tuple[int, int, int]

# Positions in the state list: state[_STAGE] is the stage, state[_COMPONENT] the
# chosen component, state[_X] / state[_Y] the chosen cell. The placements start
# at _OFFSET: component c is at state[_OFFSET + 3*c : _OFFSET + 3*c + 3].
_STAGE, _COMPONENT, _X, _Y, _OFFSET = 0, 1, 2, 3, 4

# ALIGN's N, FN, FS, S: the only orientations the OSIRIS router uses (checked on
# 60 OSIRIS layouts, all 5 families). None is a 90-degree rotation, so the
# footprint never changes.
DEFAULT_ORIENTATIONS = (
    OrientationType.R0,
    OrientationType.MY,
    OrientationType.MX,
    OrientationType.R180,
)


def as_orientation(value: OrientationType | str | int) -> OrientationType:
    """Read an orientation given as ``OrientationType``, name (``"MY"``) or int."""
    if isinstance(value, OrientationType):
        return value
    if isinstance(value, str):
        return OrientationType[value.upper()]
    return OrientationType(int(value))


class Stage(IntEnum):
    """Which sub-action the state is waiting for."""

    COMPONENT = 0
    POSITION = 1
    ORIENTATION = 2


class PlacementEnv(GFlowNetEnv):
    """Place each component of a circuit on an ``H x W`` grid.

    Args:
        components: Components to place, as ``ComponentSpec`` or mappings with
            ``name``, ``width`` and ``height`` in grid cells.
        nets: Nets, as ``NetSpec``, mappings ``{name, components}`` or plain
            lists of component indices (then named ``net0``, ``net1``, ...).
        circuit_name: Name of the circuit.
        height: Number of grid rows (H).
        width: Number of grid columns (W).
        cell_um: Physical size of one cell in micrometres. Choose a multiple
            of the OSIRIS router's 0.1 um move quantum.
        spacing: Minimum spacing between components in cells (delta_DRC).
        orientations: The orientations the policy can choose from, as
            ``OrientationType`` (from ``ams_gfn.data.enum``), names or ints.
            Orientation action ``o`` means ``orientations[o]``. 90 and 270
            degree rotations swap the footprint's width and height. Default:
            R0, MY, MX, R180 (ALIGN's N, FN, FS, S), the ones OSIRIS uses.
        fixed_order: Place components in a fixed order (one parent per state,
            P_B = 1). If false the policy chooses the order, and the backward
            policy spreads over the t placed components.
        order: The fixed order. ``"connectivity"`` (default) starts from the
            most-connected component, then repeatedly takes the unplaced
            component most strongly connected to those already placed, so each
            component is placed after its net partners. This heuristic lets the
            policy put a component next to the components it connects to,
            instead of placing them all and connecting them afterwards.
            ``"given"`` uses the component order.
        circuit: The parsed circuit (``ams_gfn.data.types.Circuit``) behind
            ``components`` / ``nets``, same component order. Its graph is what
            the policy's GNN encodes. If None, a minimal one is built from the
            netlist (``CircuitSpec.to_circuit``). ``PlacementEnv.from_circuit``
            fills both from a parsed circuit.
        components_model_vocab: Component model name -> index (the data
            pipeline's ``components_model_vocab.yaml``). Unknown models get 0.
        **kwargs: Passed to ``GFlowNetEnv`` (device, float_precision, ...).
    """

    def __init__(
        self,
        components: Sequence[Any],
        nets: Sequence[Any] = (),
        circuit_name: str = "circuit",
        height: int = 100,
        width: int = 100,
        cell_um: float = 0.1,
        spacing: int = 0,
        orientations: Sequence[OrientationType | str | int] = DEFAULT_ORIENTATIONS,
        fixed_order: bool = True,
        order: str = "connectivity",
        circuit: Circuit | None = None,
        components_model_vocab: Mapping[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the env; the arguments are described in the class docstring."""
        self.circuit = CircuitSpec.build(circuit_name, components, nets)
        # The circuit with no placement: the start of every trajectory.
        if circuit is None:
            circuit = self.circuit.to_circuit()
        names = [c.name for c in circuit.components]
        if names != [c.name for c in self.circuit.components]:
            raise ValueError(
                "circuit.components must match components (same names, same order)."
            )
        self.base_circuit = replace(
            circuit,
            stage=CircuitStage.PLACEMENT,
            pin_connections=_netlist_pins(circuit),
        )
        self.components_model_vocab = dict(components_model_vocab or {})
        self._graph: HeteroData | None = None
        self.height = int(height)
        self.width = int(width)
        self.cell_um = float(cell_um)
        self.spacing = int(spacing)
        self.orientations = tuple(as_orientation(o) for o in orientations)
        if not self.orientations:
            raise ValueError("Need at least one orientation.")
        self.fixed_order = bool(fixed_order)
        if order not in ("connectivity", "given"):
            raise ValueError(f"Unknown order {order!r}.")
        self.order_mode = order
        # Clique-model connectivity: a net of k components adds 1/(k-1) to each
        # pair. Used for the placement order and for the policy's partner map.
        self.connectivity = self._connectivity_matrix()
        self.order = self._placement_order()
        # Component -> its position in the order (to find the last placed one).
        self._rank = {c: r for r, c in enumerate(self.order)}

        n, n_o = self.n_components, self.n_orientations
        # Empty board: waiting for a component, nothing chosen, nothing placed.
        self.source: State = [int(Stage.COMPONENT), -1, -1, -1] + [-1] * (3 * n)
        self.eos: Action = (-1, -1, -1)
        # Offsets of each action group in the flat action space, which is laid
        # out as [N component actions | H*W position actions | N*No orientation
        # actions | EOS] (see get_action_space).
        self._pos_offset = n
        self._ori_offset = n + self.height * self.width
        self._eos_index = self._ori_offset + n * n_o
        # Node features per component: w, h, placed, x, y, orientation one-hot,
        # selected.
        self.n_node_features = 6 + n_o
        # Grid channels for the policy: occupancy, and net partners of the chosen
        # component (see states2policy).
        self.n_grid_channels = 2
        super().__init__(**kwargs)

    @property
    def n_components(self) -> int:
        """Number of components to place (N)."""
        return self.circuit.n_components

    @property
    def n_orientations(self) -> int:
        """Number of orientations per component (No)."""
        return len(self.orientations)

    def footprint(self, component: int, orientation: int) -> tuple[int, int]:
        """``(width, height)`` of a component in cells, after orientation.

        ``orientation`` is an index into ``self.orientations``.
        """
        spec = self.circuit.components[component]
        if self.orientations[orientation].angle in (90, 270):
            return spec.height, spec.width
        return spec.width, spec.height

    def _connectivity_matrix(self) -> np.ndarray:
        n = self.n_components
        # w[i, j] = how strongly components i and j are connected (0 = no net).
        w = np.zeros((n, n), dtype=np.float64)
        for net in self.circuit.nets:
            members = sorted(set(net.components))
            # A net with one component connects nothing.
            if len(members) < 2:
                continue
            # Big nets (e.g. a bias line to many components) count less per pair.
            weight = 1.0 / (len(members) - 1)
            for i in members:
                for j in members:
                    if i != j:
                        w[i, j] += weight
        return w

    def _placement_order(self) -> list[int]:
        n = self.n_components
        if self.order_mode == "given" or n == 0:
            return list(range(n))
        # Total connection strength of each component to all the others.
        degree = self.connectivity.sum(1)
        area = [d.width * d.height for d in self.circuit.components]

        def key(d: int, links: float) -> tuple[float, float, int, int]:
            # Ties: more total connectivity, then larger component, then lower
            # index.
            return (links, float(degree[d]), area[d], -d)

        order: list[int] = []
        remaining = set(range(n))
        while remaining:
            # Next component: the one most connected to the components already in the
            # order. For the first pick nothing is placed, so links are 0 for
            # all and the most-connected component overall wins.
            best = max(
                remaining,
                key=lambda d: key(d, float(self.connectivity[d, order].sum())),
            )
            order.append(best)
            remaining.remove(best)
        return order

    def get_action_space(self) -> list[Action]:
        """All actions: components, then grid cells, then orientations, then EOS."""
        n, n_o = self.n_components, self.n_orientations
        actions: list[Action] = [(0, d, 0) for d in range(n)]
        actions += [(1, x, y) for y in range(self.height) for x in range(self.width)]
        actions += [(2, d, o) for d in range(n) for o in range(n_o)]
        actions.append(self.eos)
        return actions

    def _get_max_trajectory_length(self) -> int:
        # 3 sub-steps per component, plus EOS.
        return 3 * self.n_components + 1

    def copy_state(self, state: State) -> State:
        """Cheap copy of a flat int-list state (overrides the generic deepcopy).

        Used by ``reset``/``set_state`` in library versions that have the
        ``copy_state`` hook; harmless on versions that do not.
        """
        return list(state)

    def placements(self, state: State | None = None) -> list[Placement | None]:
        """``U``: the committed placement of every component, ``None`` if unplaced."""
        return self.decode_placements(self._get_state(state)[_OFFSET:])

    def decode_placements(self, u: Sequence[float]) -> list[Placement | None]:
        """Decode a flat ``[x_0, y_0, o_0, ...]`` sequence (``-1`` = unplaced).

        Accepts the tail of a state or a flattened ``states2proxy`` row.
        """
        out: list[Placement | None] = []
        for d in range(self.n_components):
            x, y, o = (int(v) for v in u[3 * d : 3 * d + 3])
            out.append(None if x < 0 else Placement(x, y, o))
        return out

    def placed_mask(self, state: State | None = None) -> np.ndarray:
        """``D``: boolean vector, True for placed components."""
        return np.array([p is not None for p in self.placements(state)], dtype=bool)

    def is_complete(self, state: State | None = None) -> bool:
        """All components placed and no macro-step in progress."""
        state = self._get_state(state)
        return state[_STAGE] == Stage.COMPONENT and bool(self.placed_mask(state).all())

    def occupancy(self, state: State | None = None) -> np.ndarray:
        """``O``: boolean (H, W) occupancy grid of the committed placements."""
        rects = [
            (p.x, p.y, *self.footprint(d, p.orientation))
            for d, p in enumerate(self.placements(state))
            if p is not None
        ]
        return occupancy_grid(self.height, self.width, rects)

    def _fit_masks(self, occupancy: np.ndarray, component: int) -> np.ndarray:
        """Boolean (No, H, W): legal top-left cells per orientation."""
        return np.stack(
            [
                fit_mask(occupancy, *self.footprint(component, o), self.spacing)
                for o in range(self.n_orientations)
            ]
        )

    def _selectable_components(self, state: State) -> list[int]:
        placements = self.placements(state)
        if self.fixed_order:
            # Only the first unplaced component in the order can be chosen.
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
        if stage == Stage.COMPONENT:
            # Everything placed: the only valid action is EOS.
            if self.is_complete(state):
                mask[self._eos_index] = False
                return mask.tolist()
            # A component can be chosen only if it fits somewhere, in any orientation.
            for d in self._selectable_components(state):
                mask[d] = not self._fit_masks(occ, d).any()
            if mask[: self.n_components].all():
                # Dead end: no remaining component fits. Allow EOS so the trajectory
                # terminates; the proxy scores incomplete placements poorly.
                mask[self._eos_index] = False
        elif stage == Stage.POSITION:
            # A cell is valid if the chosen component fits there in at least one
            # orientation. reshape(-1) flattens (H, W) row by row, the same order
            # as the position actions.
            fits = self._fit_masks(occ, state[_COMPONENT]).any(axis=0)
            mask[self._pos_offset : self._ori_offset] = ~fits.reshape(-1)
        else:
            # Orientation stage: only the orientations that fit at the chosen
            # cell, and only in the chosen component's block of actions.
            d, x, y = state[_COMPONENT], state[_X], state[_Y]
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
        per component that could have been placed last (only one with a fixed
        order).
        """
        state = self._get_state(state)
        done = self._get_done(done)
        # A finished state's parent is the same state before EOS.
        if done:
            return [state], [self.eos]

        stage = state[_STAGE]
        # Waiting for a position: undo "choose component" (forget the component).
        if stage == Stage.POSITION:
            parent = list(state)
            parent[_STAGE], parent[_COMPONENT] = int(Stage.COMPONENT), -1
            return [parent], [(0, state[_COMPONENT], 0)]
        # Waiting for an orientation: undo "choose position" (forget x, y).
        if stage == Stage.ORIENTATION:
            parent = list(state)
            parent[_STAGE], parent[_X], parent[_Y] = int(Stage.POSITION), -1, -1
            return [parent], [(1, state[_X], state[_Y])]

        # Committed state: un-place one component. With a fixed order only the last
        # placed component can be removed; otherwise any placed component can.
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
            parent[_STAGE], parent[_COMPONENT] = int(Stage.ORIENTATION), d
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
            # Choose component a; next we wait for a position.
            state[_STAGE], state[_COMPONENT] = int(Stage.POSITION), a
        elif kind == 1:
            # Choose cell (a, b) = (x, y); next we wait for an orientation.
            state[_STAGE], state[_X], state[_Y] = int(Stage.ORIENTATION), a, b
        else:
            # Commit component a at the chosen (x, y) with orientation b, then clear
            # the macro-step so the next component can be chosen.
            state[_OFFSET + 3 * a : _OFFSET + 3 * a + 3] = [state[_X], state[_Y], b]
            state[_STAGE:_OFFSET] = [int(Stage.COMPONENT), -1, -1, -1]
        self.state = state
        self.n_actions += 1
        return self.state, action, True

    @property
    def policy_layout(self) -> tuple[int, int, int, int]:
        """``(H, W, N, F)`` used to unflatten ``states2policy`` in the policy."""
        return self.height, self.width, self.n_components, self.n_node_features

    def partner_map(self, state: State | None = None) -> np.ndarray:
        """Float (H, W): where the chosen component's placed net partners sit.

        Each placed component sharing a net with the chosen component is drawn with its
        connection strength, normalised so the strongest partner is 1. All zeros
        when no component is chosen yet or none of its partners is placed.
        """
        state = self._get_state(state)
        grid = np.zeros((self.height, self.width), dtype=np.float32)
        d = state[_COMPONENT]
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
        # Component sizes, divided by the grid size so they are in [0, 1].
        sizes = np.array(
            [[s.width / W, s.height / H] for s in self.circuit.components],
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
            # Last feature marks the component chosen in the current macro-step.
            if state[_COMPONENT] >= 0:
                nodes[state[_COMPONENT], f - 1] = 1.0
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
        """``(B, N, 3)`` tensor of ``(x, y, orientation)`` per component (-1: none)."""
        u = [s[_OFFSET:] for s in states]
        return tfloat(u, device=self.device, float_type=self.float).reshape(
            len(states), self.n_components, 3
        )

    def state2readable(self, state: State | None = None) -> str:
        """``"stage component x y | x,y,o x,y,o ..."``."""
        state = self._get_state(state)
        head = " ".join(str(v) for v in state[:_OFFSET])
        body = " ".join(
            ",".join(str(v) for v in state[_OFFSET + 3 * d : _OFFSET + 3 * d + 3])
            for d in range(self.n_components)
        )
        return f"{head} | {body}"

    def readable2state(self, readable: str) -> State:
        """Inverse of ``state2readable``."""
        head, body = readable.split("|")
        state = [int(v) for v in head.split()]
        for triple in body.split():
            state += [int(v) for v in triple.split(",")]
        return state

    @classmethod
    def from_circuit(
        cls,
        circuit: Circuit,
        cell_um: float,
        ignore_nets: Sequence[str] = DEFAULT_SUPPLY_NETS,
        default_size_um: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> "PlacementEnv":
        """Build the env for a parsed circuit (``ams_gfn.data.types.Circuit``).

        Sizes and nets come from ``CircuitSpec.from_circuit``; the circuit
        itself is kept for the policy's graph encoder and ``to_circuit``.
        ``kwargs`` are the other env arguments (grid size, orientations, ...).
        """
        spec = CircuitSpec.from_circuit(circuit, cell_um, ignore_nets, default_size_um)
        return cls(**spec.env_kwargs(), cell_um=cell_um, circuit=circuit, **kwargs)

    @property
    def num_component_models(self) -> int:
        """Size of the component model vocabulary (index 0 = unknown model)."""
        return max(self.components_model_vocab.values(), default=0) + 1

    def circuit_graph(self) -> HeteroData:
        """The circuit as a PyG graph, from the data pipeline's converter.

        Built once from the unplaced circuit: the connectivity (components,
        nets, pin connections) and the component types never change during a
        trajectory. The policy adds the current placement to the component
        nodes itself (see ``policy.CircuitGraphEncoder``).
        """
        if self._graph is None:
            converter = CircuitHeteroDataConverter(self.components_model_vocab)
            self._graph = converter.convert(self.base_circuit)
        return self._graph

    def to_circuit(
        self,
        state: State | None = None,
        placements: Sequence[Placement | None] | None = None,
    ) -> Circuit:
        """The circuit updated with the placement of ``state``.

        Each placed component gets its position, orientation and placed size;
        unplaced ones keep ``None``. Like the data pipeline, ``x, y`` are the
        component's centre in micrometres relative to the grid centre, with
        ``y`` pointing up (grid rows point down). The orientation is the
        ``Orientation`` (angle, x reflection) of the chosen ``OrientationType``.
        """
        if placements is None:
            placements = self.placements(state)
        cell = self.cell_um
        components = []
        for c, (comp, p) in enumerate(
            zip(self.base_circuit.components, placements, strict=True)
        ):
            if p is None:
                components.append(
                    replace(comp, x=None, y=None, orientation=None, bw=None, bh=None)
                )
                continue
            w, h = self.footprint(c, p.orientation)
            o = self.orientations[p.orientation]
            components.append(
                replace(
                    comp,
                    x=(p.x + w / 2 - self.width / 2) * cell,
                    y=(self.height / 2 - p.y - h / 2) * cell,
                    orientation=Orientation(o.angle, o.x_reflection),
                    bw=w * cell,
                    bh=h * cell,
                )
            )
        by_name = {comp.name: comp for comp in components}
        # Point the pin connections at the updated components.
        pins: tuple[PinConnection, ...] = tuple(
            replace(pin, component=by_name.get(pin.component.name))
            if pin.component is not None
            else pin
            for pin in self.base_circuit.pin_connections
        )
        return replace(
            self.base_circuit,
            components=tuple(components),
            pin_connections=pins,
        )

    def placement_by_component(
        self, state: State | None = None
    ) -> dict[str, tuple[int, int, OrientationType]]:
        """Component name -> ``(x, y, orientation)`` for the placed components.

        ``x, y`` are in grid cells; the orientation is an ``OrientationType``.
        """
        return {
            self.circuit.components[d].name: (
                p.x,
                p.y,
                self.orientations[p.orientation],
            )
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

        ``target_x_um`` and ``target_y_um`` are chip-centred, with Y pointing
        up. ``OsirisRouter`` compares them with matched baseline GDS tile groups
        and translates them into OSIRIS' per-tile offsets.
        """
        if placements is None:
            placements = self.placements(state)
        components = []
        for d, p in enumerate(placements):
            if p is None:
                continue
            w, h = self.footprint(d, p.orientation)
            components.append(
                {
                    "name": self.circuit.components[d].name,
                    "x_um": p.x * self.cell_um,
                    "y_um": p.y * self.cell_um,
                    "target_x_um": (p.x + w / 2 - self.width / 2) * self.cell_um,
                    "target_y_um": (self.height / 2 - p.y - h / 2) * self.cell_um,
                    "width_um": w * self.cell_um,
                    "height_um": h * self.cell_um,
                    "orientation": self.orientations[p.orientation].name,
                }
            )
        return {
            "circuit": self.circuit.name,
            "cell_um": self.cell_um,
            "components": components,
        }

    def to_circuit_graph(
        self,
        state: State | None = None,
        placements: Sequence[Placement | None] | None = None,
    ) -> dict[str, Any]:
        """The circuit graph updated with the current placement, as JSON-able dict.

        Component nodes carry their size and (if placed) position and
        orientation (an ``OrientationType`` name such as ``"MY"``); nets list
        the component names they connect. This is the "circuit graph to JSON"
        output of issue #5.
        """
        if placements is None:
            placements = self.placements(state)
        cell = self.cell_um
        nodes = []
        for d, (spec, p) in enumerate(
            zip(self.circuit.components, placements, strict=True)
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
                    target_x_um=(p.x + w / 2 - self.width / 2) * cell,
                    target_y_um=(self.height / 2 - p.y - h / 2) * cell,
                    placed_width_um=w * cell,
                    placed_height_um=h * cell,
                    orientation=self.orientations[p.orientation].name,
                )
            nodes.append(node)
        nets = [
            {
                "name": net.name,
                "components": [self.circuit.components[c].name for c in net.components],
            }
            for net in self.circuit.nets
        ]
        return {
            "circuit": self.circuit.name,
            "cell_um": cell,
            "components": nodes,
            "nets": nets,
        }


def _netlist_pins(circuit: Circuit) -> tuple[PinConnection, ...]:
    """One pin connection per component terminal, from the netlist.

    Parsed circuits can miss pin connections (the GDSII matching skips some),
    but each component's ``terminals`` lists all its nets. At placement the
    pin positions are unknown anyway, so the netlist is enough. Terminals on
    nets the circuit does not list are skipped.
    """
    nets = {net.name: net for net in circuit.nets}
    return tuple(
        PinConnection(
            pin=nets[net_name],
            component=comp,
            terminal=TerminalType.__members__.get(term, TerminalType.UNKNOWN),
        )
        for comp in circuit.components
        for term, net_name in comp.terminals.items()
        if net_name in nets
    )
