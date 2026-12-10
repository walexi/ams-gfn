"""Enumerations and value objects used by the data pipeline."""

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from math import isfinite
from typing import Literal, TypeAlias

CircuitFamily: TypeAlias = Literal[
    "ahuja_ota", "five_transistors_ota", "miller_ota", "ota_ff", "ota_lpf"
]


# PEX values span roughly 1e-10 to 1, so targets are stored as log10. The floor
# keeps a zero score finite; it sits below the smallest value in OSIRIS (3e-10).
PEX_LOG10_FLOOR = 1e-12


class CircuitStage(StrEnum):
    """Describe the level of physical information available for a circuit."""

    PLACEMENT = "placement"
    ROUTING = "routing"


class MissingValuePolicy(StrEnum):
    """Define how converters handle unavailable circuit features."""

    MASK = "mask"
    ZERO = "zero"
    ERROR = "error"


class TerminalType(IntEnum):
    """Encode component terminal roles as stable integer identifiers."""

    D = 0
    G = 1
    S = 2
    B = 3
    P = 4
    N = 5
    UNKNOWN = 6


class DeviceType(IntEnum):
    """Encode component categories as stable integer identifiers."""

    NFET = 0
    PFET = 1
    CAPACITOR = 2
    RESISTOR = 3
    INDUCTOR = 4
    UNKNOWN = 5


@dataclass(frozen=True, slots=True)
class Orientation:
    """Represent a layout rotation and optional X-axis reflection.

    Unlike :class:`OrientationType`, this value object supports arbitrary
    layout rotation angles rather than only Manhattan orientations.
    """

    angle: float
    x_reflection: bool = False

    def __post_init__(self) -> None:
        """Normalize the angle to the ``[0, 360)`` interval."""
        normalized_angle = float(self.angle) % 360
        if not isfinite(normalized_angle):
            raise ValueError(f"Orientation angle must be finite: {self.angle}")
        object.__setattr__(self, "angle", normalized_angle)

    @classmethod
    def from_layout(cls, angle: float, x_reflection: bool) -> "Orientation":
        """Create an orientation from raw layout transformation values."""
        return cls(angle=angle, x_reflection=x_reflection)


class OrientationType(IntEnum):
    """Encode the eight Manhattan orientations with unique identifiers."""

    R0 = 0
    R90 = 1
    R180 = 2
    R270 = 3
    MX = 4
    MXR90 = 5
    MY = 6
    MYR90 = 7

    @property
    def angle(self) -> int:
        """Return the counter-clockwise rotation angle in degrees."""
        return {
            OrientationType.R0: 0,
            OrientationType.R90: 90,
            OrientationType.R180: 180,
            OrientationType.R270: 270,
            OrientationType.MX: 0,
            OrientationType.MXR90: 90,
            OrientationType.MY: 180,
            OrientationType.MYR90: 270,
        }[self]

    @property
    def x_reflection(self) -> bool:
        """Return whether the orientation reflects across the X-axis."""
        return self in {
            OrientationType.MX,
            OrientationType.MXR90,
            OrientationType.MY,
            OrientationType.MYR90,
        }

    @classmethod
    def from_layout(cls, angle: float, x_reflection: bool) -> "OrientationType":
        """Create an orientation from a layout angle and reflection flag.

        Args:
            angle: Counter-clockwise rotation angle in degrees.
            x_reflection: Whether the layout transform reflects across the X-axis.

        Returns:
            The matching Manhattan orientation.

        Raises:
            ValueError: If ``angle`` is not a multiple of 90 degrees.
        """
        normalized_angle = float(angle) % 360
        if not normalized_angle.is_integer():
            raise ValueError(
                f"Unsupported Manhattan orientation: angle={angle}, "
                f"x_reflection={x_reflection}"
            )
        normalized_angle = int(normalized_angle)
        orientations = {
            (0, False): cls.R0,
            (90, False): cls.R90,
            (180, False): cls.R180,
            (270, False): cls.R270,
            (0, True): cls.MX,
            (90, True): cls.MXR90,
            (180, True): cls.MY,
            (270, True): cls.MYR90,
        }
        try:
            return orientations[(normalized_angle, x_reflection)]
        except KeyError as error:
            raise ValueError(
                f"Unsupported Manhattan orientation: angle={angle}, "
                f"x_reflection={x_reflection}"
            ) from error
