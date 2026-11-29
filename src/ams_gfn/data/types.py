"""Data types used to represent parsed circuit and layout data."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Self


@dataclass(frozen=True, slots=True)
class Component:
    """Represent a component in a parsed GDSII.

    Attributes:
        name:        type of device
        device_type: 1.0 if "nfet" or "nmos" else 2.0
        model:
        terminals:
        width:       Channel width (or passive width) in microns (µm)
        length:      Channel length (or passive length) in microns (µm)
        nf:          Total number of fingers
        m:           Device multiplier (number of parallel instances)
        value:       Nominal component value for passives (fF for capacitors,
                     Ohms for resistors, and 0.0 for MOSFETs)
        x:           Physical X-coordinate of the device's center in microns (µm),
                     centered relative to the chip's midpoint
        y:           Physical Y-coordinate of the device's center in microns (µm),
                     centered relative to the chip's midpoint
        angles:      cell's placement rotation angle (sine_angle, cos_angle)
        bw:          Physical bounding-box width of the placed layout cell(s)
                     in microns (µm)
        bh:          Physical bounding-box height of the placed layout cell(s)
                     in microns (µm)
        mirror:      Reflection flag (1.0 if mirrored across the X-axis in GDSII,
                     0.0 otherwise)
        split_count: Number of separate physical layout subcells merged to form this
                     single SPICE device.
    """

    name: str
    device_type: float
    model: str
    terminals: Mapping[str, Any]
    width: float
    length: float
    nf: float
    m: float
    value: float
    x: float = 0
    y: float = 0
    angles: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    bw: float = 0.0
    bh: float = 0.0
    mirror: float | None = None
    split_count: float = 0.0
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
    """Represent a net in a parsed GDSII.

    Attributes:
        name: name of net
        li1:  Local Interconnect 1. The lowest, ultra-thin routing layer
              (made of titanium nitride) sitting directly above the silicon transistors.
        met1: Metal 1. Primary block-level routing and device pin connections
              (usually routed horizontally). The routing layer above li1.
        met2: Metal 2. Intermediate block-level routing that is stacked above met1
              (usually routed vertically).
        met3: Metal 3. Longer signal routing across analog blocks, local power/ground
              distribution, and bottom plate of MIM capacitors.
        met4: Metal 4. Global signals, clock/bias lines, power rails, and top plate
              / bottom plate of MIM capacitors.
        met5: Metal 5. Topmost, lowest-resistance layer used for chip-wide power grids
              (VDD/VSS), I/O pad connections, and top-plate MIM capacitors.
    """

    name: str
    li1: str = ""
    met1: str = ""
    met2: str = ""
    met3: str = ""
    met4: str = ""
    met5: str = ""
    via_count: float | None = None
    span_x: float | None = None
    span_y: float | None = None
    r: float = 0.0
    c: float = 0.0
    est_r_ohm: float | None = None
    est_c_ff: float | None = None
    is_port: float | None = None


@dataclass(frozen=True, slots=True)
class PinConnection:
    """Represent a component-to-pin connection.

    Attributes:
        compoent: Identifier of the component attached to the pin.
        pin: Name of the connected pin, such as ``drain``, ``source``, or
            ``gate``.
    """

    pin: Net
    component: Component | None = None
    x: float | None = None
    y: float | None = None
    terminal: str = ""


@dataclass(frozen=True, slots=True)
class Circuit:
    """Intermediate representation of a parsed GDSII file.

    Attributes:
        components: Components extracted from the source GDSII file.
    """

    name: str
    components: tuple[Component, ...]
    nets: tuple[Net, ...]
    pin_connections: tuple[PinConnection, ...] = field(default_factory=tuple)
