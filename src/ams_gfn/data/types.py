"""Data types used to represent parsed circuit and layout data."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Self

from ams_gfn.data.enum import CircuitStage, DeviceType, Orientation, TerminalType


class CircuitStage(StrEnum):
    """Describe the level of physical information available for a circuit."""

    PLACEMENT = "placement"
    ROUTING = "routing"


@dataclass(frozen=True, slots=True)
class Component:
    """Represent a component parsed from a GDSII layout or SPICE netlist.

    Attributes:
        name: Component identifier from the source netlist or layout.
        device_type: Device category used to match SPICE and GDSII devices.
        model: Device model or passive component type.
        terminals: Mapping from terminal names to net names.
        width: Channel or passive width in micrometres.
        length: Channel or passive length in micrometres.
        nf: Total number of device fingers.
        m: Device multiplier, representing parallel instances.
        value: Nominal passive value; capacitors use femtofarads and resistors use
            ohms. MOSFETs use zero.
        x: Layout-centred X-coordinate in micrometres relative to the chip centre.
        y: Layout-centred Y-coordinate in micrometres relative to the chip centre.
        orientation: Layout placement orientation, including rotation and reflection.
        bw: Placed layout bounding-box width in micrometres.
        bh: Placed layout bounding-box height in micrometres.
        split_count: Number of layout subcells merged into this component.
        near: Nearest nearby component, when proximity links have been added.
    """

    name: str
    device_type: DeviceType
    model: str
    terminals: Mapping[str, Any]
    width: float
    length: float
    nf: float
    m: float
    value: float
    # placement/routing information
    x: float | None = None
    y: float | None = None
    orientation: Orientation | None = None
    bw: float | None = None
    bh: float | None = None
    split_count: float | None = None
    near: Self | None = None

    def __post_init__(self) -> None:
        """Store terminal mappings in an immutable view."""
        object.__setattr__(
            self,
            "terminals",
            MappingProxyType(dict(self.terminals)),
        )


@dataclass(frozen=True, slots=True)
class Net:
    """Represent a net parsed from a GDSII layout or SPICE netlist.

    Attributes:
        name: Net identifier.
        li1: Routed polygon area on Local Interconnect 1 in square micrometres.
        met1: Routed polygon area on Metal 1 in square micrometres.
        met2: Routed polygon area on Metal 2 in square micrometres.
        met3: Routed polygon area on Metal 3 in square micrometres.
        met4: Routed polygon area on Metal 4 in square micrometres.
        met5: Routed polygon area on Metal 5 in square micrometres.
        via_count: Number of vias crossing routing layers on this net.
        span_x: Routed-shape bounding-box width in micrometres.
        span_y: Routed-shape bounding-box height in micrometres.
        r: Resistance feature associated with the net, when available.
        c: Capacitance feature associated with the net, when available.
        is_port: Whether the net is declared as a top-level port in the SPICE
            subcircuit definition, represented as ``1.0`` or ``0.0``.
    """

    name: str

    # Routing features; None means routing data is unavailable.
    li1: float | None = None
    met1: float | None = None
    met2: float | None = None
    met3: float | None = None
    met4: float | None = None
    met5: float | None = None
    via_count: float | None = None
    span_x: float | None = None
    span_y: float | None = None

    # Electrical features; None means unavailable.
    r: float | None = None
    c: float | None = None

    is_port: float | None = None


@dataclass(frozen=True, slots=True)
class PinConnection:
    """Represent a connection between a component terminal and a net.

    Attributes:
        pin: Net connected to the component terminal.
        component: Component attached to the net, when layout matching is complete.
        x: Layout X-coordinate of the connection in micrometres.
        y: Layout Y-coordinate of the connection in micrometres.
        terminal: Component terminal type, such as ``D``, ``G``, ``S``, or ``B``.
    """

    pin: Net
    component: Component | None = None
    x: float | None = None
    y: float | None = None
    terminal: TerminalType | None = None


@dataclass(frozen=True, slots=True)
class Circuit:
    """Immutable intermediate representation of a parsed circuit.

    Attributes:
        name: Circuit or subcircuit name.
        components: Components extracted from the SPICE netlist and enriched with
            matching GDSII layout data when available.
        nets: Nets extracted from the SPICE netlist and enriched with layout data
            when available.
        pin_connections: Component-to-net connections extracted from the source
            files.
    """

    name: str
    components: tuple[Component, ...]
    nets: tuple[Net, ...]
    pin_connections: tuple[PinConnection, ...] = field(default_factory=tuple)
    stage: CircuitStage = CircuitStage.ROUTING
