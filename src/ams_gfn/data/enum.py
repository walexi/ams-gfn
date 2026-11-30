"""Enumerations used by the data representation and conversion pipeline."""

from enum import StrEnum


class CircuitStage(StrEnum):
    """Describe the level of physical information available for a circuit."""

    PLACEMENT = "placement"
    ROUTING = "routing"


class MissingValuePolicy(StrEnum):
    """Define how converters handle unavailable circuit features."""

    MASK = "mask"
    ZERO = "zero"
    ERROR = "error"
