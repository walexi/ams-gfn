"""Build immutable circuits from SPICE and GDSII data."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from logging import Logger
from pathlib import Path
from typing import Any

from klayout import db

from ams_gfn.data.enum import CircuitStage, DeviceType, TerminalType
from ams_gfn.data.parsers.gdsii import parse_gdsii
from ams_gfn.data.parsers.spice import parse_netlist
from ams_gfn.data.types import Circuit, Component, Net, PinConnection
from ams_gfn.utils.logging import get_logger, rank_zero_log

logger: Logger = get_logger(__name__)


def build_circuit(
    spice_path: Path,
    gds_path: Path,
    proximity_radius_um: float = 15.0,
) -> Circuit:
    """Build an immutable circuit enriched with GDSII layout information.

    The SPICE netlist provides the circuit topology and component parameters.
    Each component terminal with a known net becomes a pin connection to its
    finalized net. Matching GDSII devices add placement, dimensions, routing
    geometry, and pin coordinates. Components that cannot be matched retain
    default layout values.

    Args:
        spice_path: Path to the source SPICE netlist.
        gds_path: Path to the source GDSII layout.
        proximity_radius_um: Maximum distance in micrometres for linking a
            component to nearby components.

    Returns:
        An immutable circuit containing enriched components, nets, and pin
        connections.

    Raises:
        FileNotFoundError: If either input file does not exist.
        ValueError: If the SPICE netlist contains an unsupported component line.
    """
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Building circuit from SPICE=%s and GDSII=%s",
        spice_path,
        gds_path,
    )
    parsed_circuit = parse_netlist(spice_path)
    gds_devices, net_geometry, (chip_cx, chip_cy, dbu) = parse_gdsii(gds_path)
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Parsed circuit inputs: components=%d, nets=%d, gds_devices=%d, routed_nets=%d",
        len(parsed_circuit.components),
        len(parsed_circuit.nets),
        len(gds_devices),
        len(net_geometry),
    )

    components, matched_boxes = _add_layout_geometry(
        parsed_circuit.components,
        gds_devices,
        net_geometry,
        dbu,
    )
    components = _add_proximity_links(components, proximity_radius_um)

    port_names = {pin.pin.name for pin in parsed_circuit.pin_connections}
    nets = tuple(
        _add_net_geometry(net, net_geometry.get(net.name), net.name in port_names)
        for net in parsed_circuit.nets
    )
    net_by_name = {net.name: net for net in nets}
    pin_connections = _attach_pin_connections(
        components,
        net_by_name,
        net_geometry,
        matched_boxes,
        chip_cx,
        chip_cy,
        dbu,
    )

    circuit = Circuit(
        name=parsed_circuit.name,
        components=components,
        nets=nets,
        pin_connections=pin_connections,
        stage=CircuitStage.ROUTING,
    )
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Built circuit %s: components=%d, nets=%d, pin_connections=%d",
        circuit.name,
        len(circuit.components),
        len(circuit.nets),
        len(circuit.pin_connections),
    )
    return circuit


def _add_layout_geometry(
    components: tuple[Component, ...],
    gds_devices: list[dict[str, Any]],
    net_geometry: dict[str, Any],
    dbu: float,
) -> tuple[tuple[Component, ...], tuple[Any | None, ...]]:
    """Match components to GDSII instances and apply layout geometry.

    Args:
        components: Components parsed from the SPICE netlist.
        gds_devices: Recognized device instances extracted from GDSII.
        net_geometry: Per-net GDSII routing geometry used for matching.
        dbu: Layout database-unit scale in micrometres.

    Returns:
        A tuple containing updated components and their matched bounding boxes.
    """
    used_gds: set[int] = set()
    updated_components: list[Component] = []
    matched_boxes: list[Any | None] = []

    for component in components:
        chosen = _choose_gds_devices(
            component,
            gds_devices,
            net_geometry,
            used_gds,
        )
        geometry, matched_box = _layout_values(chosen, dbu)
        if not chosen:
            rank_zero_log(
                logger,
                logging.WARNING,
                "No GDSII instance matched component %s (%s)",
                component.name,
                component.device_type.name,
            )
        matched_boxes.append(matched_box)

        updated_components.append(
            replace(
                component,
                x=geometry["x"],
                y=geometry["y"],
                bw=geometry["width"],
                bh=geometry["height"],
                orientation=geometry["orientation"],
                split_count=geometry["split_count"],
            )
        )

    return tuple(updated_components), tuple(matched_boxes)


def _choose_gds_devices(
    component: Component,
    gds_devices: list[dict[str, Any]],
    net_geometry: dict[str, Any],
    used_gds: set[int],
) -> list[tuple[int, dict[str, Any]]]:
    """Choose the best unused GDSII instances for one component.

    Candidates are ranked by terminal-net overlap and by whether MOS cell style
    markers match the component's diode-connected and four-terminal topology.
    Selected instances contribute their decoded finger counts and cannot be
    reused by another component.

    Args:
        component: SPICE component to match.
        gds_devices: Recognized GDSII device instances.
        net_geometry: Per-net routing regions used to score overlap.
        used_gds: Set of already-assigned GDSII device indices.

    Returns:
        Selected GDSII device indices and their device dictionaries.
    """
    candidates = []
    for index, gds_device in enumerate(gds_devices):
        if index in used_gds or gds_device["type_id"] != component.device_type:
            continue
        gds_region = db.Region(gds_device["bbox"])
        overlap_score = sum(
            1
            for net_name in component.terminals.values()
            if net_name in net_geometry
            and not (net_geometry[net_name]["region"] & gds_region).is_empty()
        )
        cell_name = gds_device["cell_name"].upper()
        style_score = 0
        if component.device_type in (DeviceType.NFET, DeviceType.PFET):
            terminals = component.terminals
            is_diode = terminals["D"] == terminals["G"]
            is_4t = terminals["S"] != terminals["B"]
            style_score = int(is_diode == ("DCL" in cell_name)) + int(
                is_4t == ("4T" in cell_name)
            )
        candidates.append((overlap_score + style_score, index, gds_device))

    chosen = []
    accumulated_nf = 0
    while accumulated_nf < component.nf and candidates:
        remaining_nf = component.nf - accumulated_nf
        exact_candidates = [
            candidate
            for candidate in candidates
            if candidate[2]["sub_nf"] == remaining_nf
        ]
        fitting_candidates = [
            candidate
            for candidate in candidates
            if candidate[2]["sub_nf"] < remaining_nf
        ]
        eligible_candidates = exact_candidates or fitting_candidates or candidates
        if not exact_candidates and not fitting_candidates:
            smallest_sub_nf = min(
                candidate[2]["sub_nf"] for candidate in eligible_candidates
            )
            eligible_candidates = [
                candidate
                for candidate in eligible_candidates
                if candidate[2]["sub_nf"] == smallest_sub_nf
            ]
        selected = max(eligible_candidates, key=lambda candidate: candidate[0])
        candidates.remove(selected)
        _, index, gds_device = selected
        chosen.append((index, gds_device))
        used_gds.add(index)
        accumulated_nf += gds_device["sub_nf"]
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Matched %d GDSII instance(s) to component %s",
        len(chosen),
        component.name,
    )
    return chosen


def _layout_values(
    chosen: list[tuple[int, dict[str, Any]]],
    dbu: float,
) -> tuple[dict[str, Any], Any | None]:
    """Calculate aggregate placement and bounding-box values.

    Args:
        chosen: Matched GDSII device indices and device dictionaries.
        dbu: Layout database-unit scale in micrometres.

    Returns:
        A tuple containing aggregate layout values and the merged bounding box.
        If no devices were matched, default values and ``None`` are returned.
    """
    if not chosen:
        return (
            {
                "x": 0.0,
                "y": 0.0,
                "width": 0.0,
                "height": 0.0,
                "orientation": None,
                "split_count": 0.0,
            },
            None,
        )

    center_x = sum(device["cx"] for _, device in chosen) / len(chosen)
    center_y = sum(device["cy"] for _, device in chosen) / len(chosen)
    merged_box = chosen[0][1]["bbox"].dup()
    for _, device in chosen[1:]:
        merged_box += device["bbox"]
    return (
        {
            "x": center_x,
            "y": center_y,
            "width": merged_box.width() * dbu,
            "height": merged_box.height() * dbu,
            "orientation": chosen[0][1]["orientation"],
            "split_count": float(len(chosen)),
        },
        merged_box,
    )


def _add_net_geometry(
    net: Net,
    geometry: dict[str, Any] | None,
    is_port: bool,
) -> Net:
    """Return a net enriched with GDSII routing geometry.

    Args:
        net: Net parsed from the SPICE netlist.
        geometry: Per-net GDSII geometry, or ``None`` when no layout match exists.
        is_port: Whether the net is a top-level circuit port.

    Returns:
        A new net containing the available routing areas, dimensions, and port
        flag. The input net is not mutated.
    """
    if geometry is None:
        rank_zero_log(
            logger, logging.DEBUG, "No routing geometry found for net %s", net.name
        )
        return replace(net, is_port=float(is_port))

    areas = geometry["areas"]
    return replace(
        net,
        li1=areas["li1"],
        met1=areas["met1"],
        met2=areas["met2"],
        met3=areas["met3"],
        met4=areas["met4"],
        met5=areas["met5"],
        via_count=geometry["via_count"],
        span_x=geometry["span_x"],
        span_y=geometry["span_y"],
        is_port=float(is_port),
    )


def _add_proximity_links(
    components: tuple[Component, ...],
    radius_um: float,
) -> tuple[Component, ...]:
    """Attach each component's nearest component within a distance radius.

    Args:
        components: Immutable component sequence to enrich.
        radius_um: Maximum linking distance in micrometres.

    Returns:
        A new tuple of components with their ``near`` references populated when
        a nearby component exists.
    """
    nearby_names: dict[str, str] = {}
    for component in components:
        if component.x is None or component.y is None:
            continue

        nearby: list[tuple[Component, float]] = []
        for other in components:
            if other.name == component.name or other.x is None or other.y is None:
                continue
            distance = math.hypot(other.x - component.x, other.y - component.y)
            if distance <= radius_um:
                nearby.append((other, distance))
        if nearby:
            nearest = min(nearby, key=lambda item: item[1])[0]
            nearby_names[component.name] = nearest.name

    rank_zero_log(
        logger,
        logging.DEBUG,
        "Added proximity links for %d of %d components within %.2f um",
        len(nearby_names),
        len(components),
        radius_um,
    )

    components_by_name = {component.name: component for component in components}
    updated_components = []
    for component in components:
        near_name = nearby_names.get(component.name)
        near = components_by_name[near_name] if near_name is not None else None
        updated_components.append(replace(component, near=near))
    return tuple(updated_components)


def _attach_pin_connections(
    components: tuple[Component, ...],
    net_by_name: dict[str, Net],
    net_geometry: dict[str, Any],
    matched_boxes: tuple[Any | None, ...],
    chip_cx: float,
    chip_cy: float,
    dbu: float,
) -> tuple[PinConnection, ...]:
    """Create one finalized connection for every component terminal.

    Args:
        components: Components enriched with GDSII layout information.
        net_by_name: Finalized nets keyed by net name.
        net_geometry: Per-net GDSII routing geometry.
        matched_boxes: Matched component bounding boxes in component order.
        chip_cx: Chip-centre X-coordinate in micrometres.
        chip_cy: Chip-centre Y-coordinate in micrometres.
        dbu: Layout database-unit scale in micrometres.

    Returns:
        Pin connections with finalized nets, components, and layout coordinates.
    """
    pin_connections: list[PinConnection] = []
    for index, component in enumerate(components):
        device_box = matched_boxes[index]
        for terminal, net_name in component.terminals.items():
            if net_name not in net_by_name:
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "Skipping pin connection for component %s terminal %s: "
                    "net %s was not found",
                    component.name,
                    terminal,
                    net_name,
                )
                continue

            pin_x, pin_y = _pin_offset(
                component,
                device_box,
                net_geometry.get(net_name),
                chip_cx,
                chip_cy,
                dbu,
            )
            pin_connections.append(
                PinConnection(
                    pin=net_by_name[net_name],
                    component=component,
                    x=pin_x,
                    y=pin_y,
                    terminal=TerminalType[terminal],
                )
            )

    return tuple(pin_connections)


def _pin_offset(
    component: Component,
    device_box: Any | None,
    geometry: dict[str, Any] | None,
    chip_cx: float,
    chip_cy: float,
    dbu: float,
) -> tuple[float, float]:
    """Calculate a component pin offset from an overlapping routing region.

    Args:
        component: Component whose pin offset is being calculated.
        device_box: Matched component bounding box, if available.
        geometry: Net geometry containing the routed region, if available.
        chip_cx: Chip-centre X-coordinate in micrometres.
        chip_cy: Chip-centre Y-coordinate in micrometres.
        dbu: Layout database-unit scale in micrometres.

    Returns:
        The X and Y offsets from the component centre in micrometres. ``(0.0,
        0.0)`` is returned when no overlapping region can be determined.
    """
    if device_box is None or geometry is None:
        return 0.0, 0.0

    pin_overlap = geometry["region"] & db.Region(device_box)
    if pin_overlap.is_empty():
        return 0.0, 0.0

    point = pin_overlap.bbox().center()
    return (
        (point.x * dbu - chip_cx) - component.x,
        (point.y * dbu - chip_cy) - component.y,
    )
