"""Description of the circuit to place.

Turns a list of devices and nets into a clean, checked object.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

# Supply / bulk nets connect most devices and carry no placement signal.
DEFAULT_SUPPLY_NETS = ("vdd", "vss", "gnd", "vcc", "vpwr", "vgnd", "vpb", "vnb")


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """A device (or hierarchical block) to place.

    Attributes:
        name: Device identifier, as in the netlist.
        width: Unrotated footprint width in grid cells.
        height: Unrotated footprint height in grid cells.
    """

    name: str
    width: int
    height: int

    @classmethod
    def from_um(cls, name: str, bw: float, bh: float, cell_um: float) -> "DeviceSpec":
        """Build a spec from a bounding box in micrometres (e.g. ``Component.bw/bh``).

        The footprint is rounded *up* so a device never overlaps its neighbours.
        """
        return cls(
            name, max(1, math.ceil(bw / cell_um)), max(1, math.ceil(bh / cell_um))
        )

    @classmethod
    def coerce(cls, value: "DeviceSpec | Mapping[str, Any]") -> "DeviceSpec":
        """Accept a ``DeviceSpec`` or a mapping such as a Hydra config entry."""
        if isinstance(value, DeviceSpec):
            return value
        return cls(str(value["name"]), int(value["width"]), int(value["height"]))


@dataclass(frozen=True, slots=True)
class CircuitSpec:
    """Netlist-level description of the circuit.

    Attributes:
        name: Circuit name.
        devices: Devices to place, in the placement order used with a fixed order.
        nets: Each net as the tuple of device indices it connects.
        net_names: Optional name per net, same order as ``nets``.
    """

    name: str
    devices: tuple[DeviceSpec, ...]
    nets: tuple[tuple[int, ...], ...] = ()
    net_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Check that net names and device indices are consistent."""
        if self.net_names and len(self.net_names) != len(self.nets):
            raise ValueError("net_names must have one entry per net.")
        for net in self.nets:
            if any(not 0 <= d < len(self.devices) for d in net):
                raise ValueError(f"Net {net} references an unknown device index.")

    @classmethod
    def build(
        cls,
        name: str,
        devices: Sequence[DeviceSpec | Mapping[str, Any]],
        nets: Sequence[Sequence[int]] = (),
        net_names: Sequence[str] = (),
    ) -> "CircuitSpec":
        """Build a spec from devices (specs or dicts) and nets (device indices)."""
        return cls(
            name,
            tuple(DeviceSpec.coerce(d) for d in devices),
            tuple(tuple(int(i) for i in net) for net in nets),
            tuple(str(n) for n in net_names),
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
        ``terminals`` (terminal -> net name). Devices keep the circuit's order;
        nets are ordered by first appearance, so the result is reproducible.
        Nets in ``ignore_nets`` (case-insensitive, e.g. supplies) and nets with
        fewer than two devices are dropped: they carry no placement signal.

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
        devices = []
        members: dict[str, list[int]] = {}
        for d, comp in enumerate(circuit.components):
            bw, bh = float(comp.bw), float(comp.bh)
            if bw <= 0 or bh <= 0:
                if default_size_um is None:
                    raise ValueError(
                        f"Component {comp.name} has no layout size (bw={bw}, "
                        f"bh={bh}); pass default_size_um or use a circuit "
                        "built with GDSII data."
                    )
                bw, bh = default_size_um
            devices.append(DeviceSpec.from_um(str(comp.name), bw, bh, cell_um))
            for net_name in comp.terminals.values():
                if str(net_name).lower() in ignored:
                    continue
                devs = members.setdefault(str(net_name), [])
                if d not in devs:
                    devs.append(d)
        kept = {name: devs for name, devs in members.items() if len(devs) >= 2}
        return cls(
            str(circuit.name),
            tuple(devices),
            tuple(tuple(devs) for devs in kept.values()),
            tuple(kept),
        )

    def env_kwargs(self) -> dict[str, Any]:
        """Keyword arguments describing this circuit for ``PlacementEnv``."""
        return {
            "devices": list(self.devices),
            "nets": [list(net) for net in self.nets],
            "net_names": list(self.net_names),
            "circuit_name": self.name,
        }

    @property
    def n_devices(self) -> int:
        """Number of devices in the circuit."""
        return len(self.devices)


class Placement(NamedTuple):
    """A committed placement. ``(x, y)`` is the top-left grid cell."""

    x: int
    y: int
    orientation: int
