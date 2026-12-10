"""Parser for OSIRIS GDSII files."""

import itertools
import logging
import re
from logging import Logger
from pathlib import Path
from typing import Any

from klayout import db

from ams_gfn.data.enum import DeviceType, Orientation
from ams_gfn.utils.logging import get_logger, rank_zero_log

logger: Logger = get_logger(__name__)


def _classify_osiris_gds_cell(cell_name: str) -> tuple[DeviceType | None, int]:
    """Classify an OSIRIS subcell name and determine its finger count.

    Args:
        cell_name: OSIRIS subcell name, including its device type and dimensions.

    Returns:
        A tuple containing the numeric device type and the subcell finger count.
        MOS cell names with ``_Xn_Ym_`` dimensions encode ``2 * n * m`` fingers.
        The device type is ``None`` for unrecognized cells.
    """
    upper = cell_name.upper()
    nf_match = re.search(r"_X(\d+)_Y(\d+)_", upper)
    sub_nf = 2 * int(nf_match.group(1)) * int(nf_match.group(2)) if nf_match else 1

    if "NMOS" in upper or "NFET" in upper:
        return DeviceType.NFET, sub_nf
    if "PMOS" in upper or "PFET" in upper:
        return DeviceType.PFET, sub_nf
    if "CAP" in upper:
        return DeviceType.CAPACITOR, 1
    if "RES" in upper:
        return DeviceType.RESISTOR, 1
    return None, 1


def _build_layout_netlist(
    layout: Any, top_cell: Any, layers: dict[str, tuple[Any, Any, Any]]
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build the KLayout netlist and registered metal/via layers.

    Args:
        layout: KLayout layout containing the top-level cell.
        top_cell: Top-level KLayout cell to inspect.
        layers: Mapping from layer names to metal, via, and text layer IDs.

    Returns:
        A tuple containing the KLayout netlist object, registered metal layers, and
        registered via layers.
    """
    all_layer_ids = [
        lid for layer_ids in layers.values() for lid in layer_ids if lid is not None
    ]
    l2n = db.LayoutToNetlist(db.RecursiveShapeIterator(layout, top_cell, all_layer_ids))
    reg_metals: dict[str, Any] = {}
    reg_vias: dict[str, Any] = {}
    for name, (metal_id, via_id, text_id) in layers.items():
        metal = l2n.make_layer(metal_id, name)
        reg_metals[name] = metal
        l2n.connect(metal, l2n.make_text_layer(text_id))
        if via_id is not None:
            via = l2n.make_layer(via_id, f"via_{name}")
            reg_vias[name] = via
            l2n.connect(metal, via)
    stack_order = ["li1", "met1", "met2", "met3", "met4", "met5"]
    for lower, upper in itertools.pairwise(stack_order):
        l2n.connect(reg_vias[lower], reg_metals[upper])
    return l2n, reg_metals, reg_vias


def _extract_net_geometry(
    l2n: Any,
    top_cell: Any,
    reg_metals: dict[str, Any],
    reg_vias: dict[str, Any],
    dbu: float,
) -> dict[str, Any]:
    """Extract per-net metal area, routing dimensions, and regions.

    Args:
        l2n: KLayout layout-to-netlist extractor.
        top_cell: Top-level KLayout cell whose netlist is being inspected.
        reg_metals: Mapping from routing-layer names to KLayout metal layers.
        reg_vias: Mapping from routing-layer names to KLayout via layers.
        dbu: Layout database-unit scale in micrometres.

    Returns:
        A mapping from expanded net names to layer areas, via counts, bounding-box
        spans, and the combined KLayout region.
    """
    l2n.extract_netlist()
    top_circuit = l2n.netlist().circuit_by_name(top_cell.name)
    if not top_circuit:
        rank_zero_log(
            logger,
            logging.WARNING,
            "No extracted KLayout circuit found for cell %s",
            top_cell.name,
        )
        return {}
    net_geom: dict[str, Any] = {}
    for net in top_circuit.each_net():
        areas: dict[str, float] = {}
        via_count = 0
        combined_region = db.Region()
        for layer_name, metal in reg_metals.items():
            region = l2n.shapes_of_net(net, metal, True)
            combined_region += region
            area_um2 = region.area() * dbu**2
            areas[layer_name] = area_um2
            if layer_name in reg_vias:
                via_count += l2n.shapes_of_net(net, reg_vias[layer_name], True).count()
        bbox = combined_region.bbox()
        net_geom[net.expanded_name()] = {
            "areas": areas,
            "via_count": float(via_count),
            "span_x": bbox.width() * dbu if not bbox.empty() else 0.0,
            "span_y": bbox.height() * dbu if not bbox.empty() else 0.0,
            "region": combined_region,
        }
    rank_zero_log(
        logger, logging.DEBUG, "Extracted routing geometry for %d nets", len(net_geom)
    )
    return net_geom


def _extract_gds_devices(
    top_cell: Any, dbu: float, chip_cx: float, chip_cy: float
) -> list[dict[str, Any]]:
    """Extract recognized OSIRIS device instances from the top cell.

    Args:
        top_cell: Top-level KLayout cell containing device instances.
        dbu: Layout database-unit scale in micrometres.
        chip_cx: Chip-centre X-coordinate in micrometres.
        chip_cy: Chip-centre Y-coordinate in micrometres.

    Returns:
        Device dictionaries containing the recognized type, geometry, placement,
        and source cell name.
    """
    devices: list[dict[str, Any]] = []
    unrecognized_cells = 0

    def _walk(cell: Any, parent_trans: db.Trans) -> None:
        nonlocal unrecognized_cells
        for instance in cell.each_inst():
            child_cell = instance.cell
            cell_name = child_cell.name
            type_id, sub_nf = _classify_osiris_gds_cell(cell_name)

            # Iterate over each placement in case the instance is a KLayout array
            transforms = (
                list(instance.each_trans())
                if instance.is_regular_array()
                else [instance.trans]
            )
            for inst_trans in transforms:
                combined_trans = parent_trans * inst_trans
                if type_id is not None:
                    box = child_cell.bbox().transformed(combined_trans)
                    devices.append(
                        {
                            "cell_name": cell_name,
                            "type_id": type_id,
                            "sub_nf": sub_nf,
                            "cx": box.center().x * dbu - chip_cx,
                            "cy": box.center().y * dbu - chip_cy,
                            "w": box.width() * dbu,
                            "h": box.height() * dbu,
                            "orientation": Orientation.from_layout(
                                combined_trans.angle,
                                combined_trans.is_mirror(),
                            ),
                            "bbox": box,
                        }
                    )
                elif child_cell.child_instances() > 0:
                    _walk(child_cell, combined_trans)
                else:
                    unrecognized_cells += 1

    _walk(top_cell, db.Trans())
    if unrecognized_cells:
        rank_zero_log(
            logger,
            logging.DEBUG,
            "Skipped %d unrecognized GDSII leaf cells",
            unrecognized_cells,
        )
    rank_zero_log(
        logger, logging.DEBUG, "Extracted %d recognized GDSII devices", len(devices)
    )
    return devices


def parse_gdsii(gds_path: Path) -> tuple:
    """Parse a GDSII file into an intermediate representation.

    Args:
        gds_path: Path to the GDSII layout file.

    Raises:
        FileNotFoundError: If ``gds_path`` does not exist.
        OSError: If KLayout cannot read the file.

    Returns:
        A tuple containing the extracted device dictionaries, per-net geometry, and
        ``(chip_cx, chip_cy, dbu)`` layout metadata.
    """
    gds_path = Path(gds_path)
    if not gds_path.is_file():
        msg = f"GDSII file does not exist: {gds_path}"
        rank_zero_log(logger, logging.ERROR, msg)
        raise FileNotFoundError(msg)
    rank_zero_log(logger, logging.DEBUG, "Reading GDSII file: %s", gds_path)
    layout = db.Layout()
    try:
        layout.read(str(gds_path))
    except Exception:
        rank_zero_log(logger, logging.ERROR, "Failed to read GDSII file: %s", gds_path)
        raise
    top_cell = layout.top_cell()
    dbu = layout.dbu
    top_bbox = top_cell.bbox()
    chip_cx = top_bbox.center().x * dbu
    chip_cy = top_bbox.center().y * dbu
    layers = {
        "li1": (layout.layer(67, 20), layout.layer(67, 44), layout.layer(67, 5)),
        "met1": (layout.layer(68, 20), layout.layer(68, 44), layout.layer(68, 5)),
        "met2": (layout.layer(69, 20), layout.layer(69, 44), layout.layer(69, 5)),
        "met3": (layout.layer(70, 20), layout.layer(70, 44), layout.layer(70, 5)),
        "met4": (layout.layer(71, 20), layout.layer(71, 44), layout.layer(71, 5)),
        "met5": (layout.layer(72, 20), None, layout.layer(72, 5)),
    }
    l2n, reg_metals, reg_vias = _build_layout_netlist(layout, top_cell, layers)
    net_geom = _extract_net_geometry(l2n, top_cell, reg_metals, reg_vias, dbu)
    gds_devices = _extract_gds_devices(top_cell, dbu, chip_cx, chip_cy)
    rank_zero_log(
        logger,
        logging.DEBUG,
        "Parsed GDSII file %s: devices=%d, routed_nets=%d, dbu=%s",
        gds_path,
        len(gds_devices),
        len(net_geom),
        dbu,
    )
    return gds_devices, net_geom, (chip_cx, chip_cy, dbu)
