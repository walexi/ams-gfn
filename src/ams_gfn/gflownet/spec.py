"""Description of the circuit to place.

Turns a list of components and nets into a clean, checked object. The names
follow the data pipeline (``ams_gfn.data.types``): a circuit has components,
and nets connect them.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from ams_gfn.data.enum import CircuitStage, DeviceType, TerminalType
from ams_gfn.data.types import Circuit, Component, Net, PinConnection

# Supply / bulk nets connect most components and carry no placement signal.
DEFAULT_SUPPLY_NETS = ("vdd", "vss", "gnd", "vcc", "vpwr", "vgnd", "vpb", "vnb")


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    """A component (transistor, or hierarchical block) to place.

    Attributes:
        name: Component identifier, as in the netlist.
        width: Unrotated footprint width in grid cells.
        height: Unrotated footprint height in grid cells.
    """

    name: str
    width: int
    height: int

    @classmethod
    def from_um(
        cls, name: str, bw: float, bh: float, cell_um: float
    ) -> "ComponentSpec":
        """Build a spec from a bounding box in micrometres (e.g. ``Component.bw/bh``).

        The footprint is rounded *up* so a component never overlaps its neighbours.
        """
        return cls(
            name, max(1, math.ceil(bw / cell_um)), max(1, math.ceil(bh / cell_um))
        )

    @classmethod
    def coerce(cls, value: "ComponentSpec | Mapping[str, Any]") -> "ComponentSpec":
        """Accept a ``ComponentSpec`` or a mapping such as a Hydra config entry."""
        if isinstance(value, ComponentSpec):
            return value
        return cls(str(value["name"]), int(value["width"]), int(value["height"]))


@dataclass(frozen=True, slots=True)
class NetSpec:
    """A net: a name and the components it connects.

    Attributes:
        name: Net name, as in the netlist.
        components: Indices of the connected components in
            ``CircuitSpec.components``.
    """

    name: str
    components: tuple[int, ...]

    @classmethod
    def coerce(
        cls, value: "NetSpec | Mapping[str, Any] | Sequence[int]", index: int
    ) -> "NetSpec":
        """Accept a ``NetSpec``, a mapping or a plain list of component indices.

        A mapping needs ``components`` and may have a ``name``. A plain list
        (or a mapping without a name) gets the name ``net{index}``.
        """
        if isinstance(value, NetSpec):
            return value
        if isinstance(value, Mapping):
            name = str(value.get("name", f"net{index}"))
            members = value["components"]
        else:
            name, members = f"net{index}", value
        return cls(name, tuple(int(c) for c in members))


@dataclass(frozen=True, slots=True)
class CircuitSpec:
    """Netlist-level description of the circuit.

    Attributes:
        name: Circuit name.
        components: Components to place (the placement order with ``order:
            given``).
        nets: Nets between the components.
    """

    name: str
    components: tuple[ComponentSpec, ...]
    nets: tuple[NetSpec, ...] = ()

    def __post_init__(self) -> None:
        """Check that every net only uses known component indices."""
        for net in self.nets:
            if any(not 0 <= c < len(self.components) for c in net.components):
                raise ValueError(
                    f"Net {net.name} {net.components} references an unknown "
                    "component index."
                )

    @classmethod
    def build(
        cls,
        name: str,
        components: Sequence[ComponentSpec | Mapping[str, Any]],
        nets: Sequence[NetSpec | Mapping[str, Any] | Sequence[int]] = (),
    ) -> "CircuitSpec":
        """Build a spec from components (specs or dicts) and nets.

        Each net can be a ``NetSpec``, a mapping ``{name, components}`` or a
        plain list of component indices (then named ``net0``, ``net1``, ...).
        """
        return cls(
            name,
            tuple(ComponentSpec.coerce(c) for c in components),
            tuple(NetSpec.coerce(net, i) for i, net in enumerate(nets)),
        )

    @classmethod
    def from_circuit(
        cls,
        circuit: Any,
        cell_um: float,
        ignore_nets: Sequence[str] = DEFAULT_SUPPLY_NETS,
        default_size_um: tuple[float, float] | None = None,
    ) -> "CircuitSpec":
        """Build a spec from a parsed circuit (``ams_gfn.data.types.Circuit``).

        Uses each component's ``name``, ``bw``/``bh`` (micrometres) and
        ``terminals`` (terminal -> net name). Components keep the circuit's
        order; nets are ordered by first appearance, so the result is
        reproducible. Nets in ``ignore_nets`` (case-insensitive, e.g. supplies)
        and nets with fewer than two components are dropped: they carry no
        placement signal.

        Args:
            circuit: Object with a ``name`` and ``components``.
            cell_um: Grid cell size in micrometres.
            ignore_nets: Net names to skip.
            default_size_um: ``(w, h)`` used for components without a layout
                size (``bw``/``bh`` <= 0). If None, such components raise.

        Raises:
            ValueError: If a component has no size and no default is given.
                SPICE-only circuits have no sizes; sizes come from the GDSII
                (``build_circuit``) or from the primitive generator.
        """
        ignored = {n.lower() for n in ignore_nets}
        components = []
        members: dict[str, list[int]] = {}
        for c, comp in enumerate(circuit.components):
            bw, bh = float(comp.bw), float(comp.bh)
            if bw <= 0 or bh <= 0:
                if default_size_um is None:
                    raise ValueError(
                        f"Component {comp.name} has no layout size (bw={bw}, "
                        f"bh={bh}); pass default_size_um or use a circuit "
                        "built with GDSII data."
                    )
                bw, bh = default_size_um
            components.append(ComponentSpec.from_um(str(comp.name), bw, bh, cell_um))
            for net_name in comp.terminals.values():
                if str(net_name).lower() in ignored:
                    continue
                comps = members.setdefault(str(net_name), [])
                if c not in comps:
                    comps.append(c)
        return cls(
            str(circuit.name),
            tuple(components),
            tuple(
                NetSpec(name, tuple(comps))
                for name, comps in members.items()
                if len(comps) >= 2
            ),
        )

    def to_circuit(self) -> Circuit:
        """A minimal ``ams_gfn.data.types.Circuit`` with this spec's netlist.

        Used when the env is built without a parsed circuit (e.g. the toy
        circuit in the configs): components get ``DeviceType.UNKNOWN`` and no
        model or electrical values, and each (component, net) pair becomes a
        pin connection with ``TerminalType.UNKNOWN``. Only the connectivity
        is real, which is what the policy's graph encoder needs.
        """
        terminals: list[dict[str, str]] = [{} for _ in self.components]
        for net in self.nets:
            for c in net.components:
                terminals[c][f"t{len(terminals[c])}"] = net.name
        components = tuple(
            Component(
                name=spec.name,
                device_type=DeviceType.UNKNOWN,
                model="",
                terminals=terms,
                width=0.0,
                length=0.0,
                nf=0.0,
                m=0.0,
                value=0.0,
            )
            for spec, terms in zip(self.components, terminals, strict=True)
        )
        nets = tuple(Net(name=net.name) for net in self.nets)
        pins = tuple(
            PinConnection(pin=n, component=components[c], terminal=TerminalType.UNKNOWN)
            for net, n in zip(self.nets, nets, strict=True)
            for c in dict.fromkeys(net.components)
        )
        return Circuit(self.name, components, nets, pins, CircuitStage.PLACEMENT)

    def env_kwargs(self) -> dict[str, Any]:
        """Keyword arguments describing this circuit for ``PlacementEnv``."""
        return {
            "components": list(self.components),
            "nets": list(self.nets),
            "circuit_name": self.name,
        }

    @property
    def n_components(self) -> int:
        """Number of components in the circuit."""
        return len(self.components)


class Placement(NamedTuple):
    """A committed placement. ``(x, y)`` is the top-left grid cell.

    ``orientation`` is the index of the orientation in
    ``PlacementEnv.orientations``, i.e. the action's orientation index.
    """

    x: int
    y: int
    orientation: int
