"""Parser for OSIRIS pre-layout SPICE netlists."""

from __future__ import annotations

import logging
from pathlib import Path

from ams_gfn.data.enum import CircuitStage, DeviceType
from ams_gfn.data.types import Circuit, Component, Net, PinConnection
from ams_gfn.utils.logging import get_logger, rank_zero_log

logger = get_logger(__name__)


UNIT_SCALE = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
}

SKY130_MIM_CAP_FF_PER_UM2 = 2.0


def parse_eng_value(value: str) -> float:
    """Parse a decimal value with an optional engineering suffix.

    Unknown suffixes are treated as unitless values. Malformed numeric text is
    converted to ``0.0`` so that a malformed component parameter does not abort
    the complete netlist parse.

    Args:
        value: Text containing a decimal number and optional suffix, such as
            ``"2.5u"`` or ``"10k"``.

    Returns:
        The numeric value after applying the engineering-prefix scale.
    """
    text = value.strip()
    suffix_start = next(
        (index for index, character in enumerate(text) if character.isalpha()),
        len(text),
    )
    number_text = text[:suffix_start]
    suffix = text[suffix_start:].lower()
    try:
        number = float(number_text)
    except ValueError:
        rank_zero_log(
            logger,
            logging.WARNING,
            "Could not parse SPICE engineering value %r; using 0.0",
            value,
        )
        return 0.0
    if suffix and suffix not in UNIT_SCALE:
        rank_zero_log(
            logger,
            logging.DEBUG,
            "Treating unknown SPICE suffix %r as unitless",
            suffix,
        )
    return number * UNIT_SCALE.get(suffix, 1.0)


def _component_parameters(tokens: list[str]) -> dict[str, float]:
    """Extract keyword parameters from a tokenized SPICE component line.

    Args:
        tokens: Whitespace-tokenized component-line fields.

    Returns:
        A mapping from lower-case parameter names to parsed numeric values.
    """
    parameters: dict[str, float] = {}
    for token in tokens:
        if "=" not in token:
            continue
        key, raw_value = token.split("=", 1)
        parameters[key.lower()] = parse_eng_value(raw_value)
    return parameters


def _component_geometry(
    parameters: dict[str, float],
) -> tuple[float, float, float, float]:
    """Extract MOSFET and passive geometry parameters.

    Width and length values are converted from metres to micrometres. Missing
    geometry parameters use zero for dimensions and one for multiplicities.

    Args:
        parameters: Parsed keyword parameters from a SPICE component line.

    Returns:
        A tuple containing width, length, finger count, and multiplier.
    """
    return (
        parameters.get("w", 0.0) * 1e6,
        parameters.get("l", 0.0) * 1e6,
        parameters.get("nf", 1.0),
        parameters.get("m", 1.0),
    )


def _parse_mosfet(
    name: str,
    positional_tokens: list[str],
    parameters: dict[str, float],
) -> tuple[Component, set[Net]]:
    """Parse a MOSFET component and collect its referenced nets.

    Args:
        name: Component identifier.
        positional_tokens: Non-keyword fields from the component line.
        parameters: Parsed keyword parameters from the component line.

    Returns:
        The parsed component and the set of nets referenced by its terminals.
    """
    terminals = {
        "D": positional_tokens[1],
        "G": positional_tokens[2],
        "S": positional_tokens[3],
        "B": positional_tokens[4],
    }
    model = positional_tokens[5].lower()
    dev_type = (
        DeviceType.NFET if "nfet" in model or "nmos" in model else DeviceType.PFET
    )
    width, length, fingers, multiplier = _component_geometry(parameters)
    return (
        Component(
            name,
            dev_type,
            model,
            terminals,
            width,
            length,
            fingers,
            multiplier,
            0.0,
        ),
        {Net(net_name) for net_name in terminals.values()},
    )


def _parse_capacitor(
    name: str,
    positional_tokens: list[str],
    parameters: dict[str, float],
) -> tuple[Component, set[Net]]:
    """Parse a capacitor component and collect its referenced nets.

    Capacitor values are stored in femtofarads. Values are taken from the
    explicit ``c`` parameter, inferred from dimensions, or read from the
    positional value field, in that order.

    Args:
        name: Component identifier.
        positional_tokens: Non-keyword fields from the component line.
        parameters: Parsed keyword parameters from the component line.

    Returns:
        The parsed component and the set of nets connected to its terminals.
    """
    terminals = {
        "P": positional_tokens[1],
        "N": positional_tokens[2],
    }
    model = positional_tokens[3].lower() if len(positional_tokens) >= 4 else "capacitor"
    width, length, fingers, multiplier = _component_geometry(parameters)
    if "c" in parameters:
        value = parameters["c"] * 1e15
    elif width > 0 and length > 0:
        value = width * length * SKY130_MIM_CAP_FF_PER_UM2
    elif len(positional_tokens) >= 4:
        value = parse_eng_value(positional_tokens[3]) * 1e15
    else:
        value = 0.0
    return (
        Component(
            name,
            DeviceType.CAPACITOR,
            model,
            terminals,
            width,
            length,
            fingers,
            multiplier,
            value,
        ),
        {Net(net_name) for net_name in terminals.values()},
    )


def _parse_resistor(
    name: str,
    positional_tokens: list[str],
    parameters: dict[str, float],
) -> tuple[Component, set[Net]]:
    """Parse a resistor component and collect its referenced nets.

    Args:
        name: Component identifier.
        positional_tokens: Non-keyword fields from the component line.
        parameters: Parsed keyword parameters from the component line.

    Returns:
        The parsed component and the set of nets connected to its terminals.
    """
    terminals = {"P": positional_tokens[1], "N": positional_tokens[2]}
    model = positional_tokens[3].lower() if len(positional_tokens) >= 4 else "resistor"
    width, length, fingers, multiplier = _component_geometry(parameters)
    if "r" in parameters:
        value = parameters["r"]
    elif len(positional_tokens) >= 4:
        value = parse_eng_value(positional_tokens[3])
    else:
        value = 0.0
    return (
        Component(
            name,
            DeviceType.RESISTOR,
            model,
            terminals,
            width,
            length,
            fingers,
            multiplier,
            value,
        ),
        {Net(net_name) for net_name in terminals.values()},
    )


def _extract_component(tokens: list[str]) -> tuple[Component, set[Net]]:
    """Extract one component and its referenced nets from SPICE tokens."""
    name = tokens[0]
    prefix = name.upper()
    positional_tokens = [token for token in tokens if "=" not in token]
    parameters = _component_parameters(tokens)

    if prefix.startswith(("M", "XM")) and len(positional_tokens) >= 6:
        return _parse_mosfet(name, positional_tokens, parameters)
    if prefix.startswith(("C", "XC")) and len(positional_tokens) >= 3:
        return _parse_capacitor(name, positional_tokens, parameters)
    if prefix.startswith(("R", "XR")) and len(positional_tokens) >= 3:
        return _parse_resistor(name, positional_tokens, parameters)
    raise ValueError(f"Unable to resolve component: {name}")


def parse_netlist(spice_path: Path) -> Circuit:
    """Parse an OSIRIS pre-layout SPICE netlist.

    Args:
        spice_path: Path to the SPICE netlist file.

    Returns:
        Parsed circuit containing immutable tuples of components, nets, and
        top-level pin connections.

    Raises:
        FileNotFoundError: If the netlist does not exist.
        ValueError: If a component line cannot be parsed.
    """
    path = Path(spice_path)
    if not path.is_file():
        message = f"Netlist file does not exist: {path}"
        rank_zero_log(logger, logging.ERROR, message)
        raise FileNotFoundError(message)

    rank_zero_log(
        logger, logging.DEBUG, "Reading pre-layout SPICE netlist file: %s", path
    )
    components: list[Component] = []
    nets: set[Net] = set()
    pin_connections: list[PinConnection] = []
    subckt_name = ""

    try:
        with path.open() as file:
            raw_lines = file.readlines()
    except OSError:
        rank_zero_log(
            logger, logging.ERROR, "Failed to read SPICE netlist file: %s", path
        )
        raise

    lines: list[str] = []
    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+") and lines:
            lines[-1] += " " + line[1:].strip()
        else:
            lines.append(line)

    for line in lines:
        tokens = line.split()
        head = tokens[0].lower()

        if head == ".subckt" and len(tokens) >= 2:
            subckt_name = tokens[1]
            port_nets = {Net(token) for token in tokens[2:]}
            pin_connections.extend([PinConnection(net) for net in port_nets])
            nets.update(port_nets)
            continue
        if head.startswith("."):
            continue

        try:
            component, component_nets = _extract_component(tokens)
        except ValueError:
            rank_zero_log(
                logger, logging.ERROR, "Failed to parse SPICE component line: %s", line
            )
            raise
        components.append(component)
        nets.update(component_nets)

    circuit = Circuit(
        name=subckt_name,
        components=tuple(components),
        nets=tuple(nets),
        pin_connections=tuple(pin_connections),
        stage=CircuitStage.PLACEMENT,
    )
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Parsed SPICE circuit %s: components=%d, nets=%d, pin_connections=%d",
        circuit.name or "<unnamed>",
        len(circuit.components),
        len(circuit.nets),
        len(circuit.pin_connections),
    )
    return circuit
