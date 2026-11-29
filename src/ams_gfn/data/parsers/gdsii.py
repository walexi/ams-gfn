"""Parser for OSIRIS GDSII files."""

import itertools
import re
from pathlib import Path
from typing import Any

from klayout import db

from ams_gfn.utils.logging import get_logger

logger = get_logger(__name__)

SKY130_RC_PARAMS = {
    "li1": {"r_sq": 12.8, "c_area": 0.037},
    "met1": {"r_sq": 0.125, "c_area": 0.026},
    "met2": {"r_sq": 0.125, "c_area": 0.017},
    "met3": {"r_sq": 0.047, "c_area": 0.012},
    "met4": {"r_sq": 0.047, "c_area": 0.009},
    "met5": {"r_sq": 0.029, "c_area": 0.007},
}


def _classify_osiris_gds_cell(cell_name: str) -> tuple[float | None, int]:
    """Maps OSIRIS subcell names (e.g., DCL_NMOS_S_..._X3_Y1_...) to (type_id, sub_nf).

    Args:
        cell_name (str): _description_

    Returns:
        tuple[float | None, int]: _description_
    """
    upper = cell_name.upper()
    nf_match = re.search(r"_X(\d+)_Y(\d+)_", upper)
    sub_nf = int(nf_match.group(1)) * int(nf_match.group(2)) if nf_match else 1

    if "NMOS" in upper:
        return 1.0, sub_nf
    if "PMOS" in upper:
        return 2.0, sub_nf
    if "CAP" in upper:
        return 3.0, 1
    if "RES" in upper:
        return 4.0, 1
    return None, 1


def _build_layout_netlist(
    layout: Any, top_cell: Any, layers: dict[str, tuple[Any, Any, Any]]
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build the KLayout netlist and registered metal/via layers.

    Args:
        layout (Any): _description_
        top_cell (Any): _description_
        layers (dict[str, tuple[Any, Any, Any]]): _description_

    Returns:
        tuple[Any, dict[str, Any], dict[str, Any]]: _description_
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
    """Extract per-net metal area, parasitic estimates, and regions.

    Args:
        l2n (Any): _description_
        top_cell (Any): _description_
        reg_metals (dict[str, Any]): _description_
        reg_vias (dict[str, Any]): _description_
        dbu (float): _description_

    Returns:
        dict[str, Any]: _description_
    """
    l2n.extract_netlist()
    top_circuit = l2n.netlist().circuit_by_name(top_cell.name)
    if not top_circuit:
        return {}
    net_geom: dict[str, Any] = {}
    for net in top_circuit.each_net():
        areas: dict[str, float] = {}
        est_r, est_c, via_count = 0.0, 0.0, 0
        combined_region = db.Region()
        for layer_name, metal in reg_metals.items():
            region = l2n.shapes_of_net(net, metal, True)
            combined_region += region
            area_um2 = region.area() * dbu**2
            perimeter_um = region.perimeter() * dbu
            areas[layer_name] = area_um2
            if area_um2 > 0:
                squares = max(1.0, (perimeter_um / 2.0) ** 2 / area_um2)
                est_r += squares * SKY130_RC_PARAMS[layer_name]["r_sq"]
                est_c += area_um2 * SKY130_RC_PARAMS[layer_name]["c_area"]
            if layer_name in reg_vias:
                via_count += l2n.shapes_of_net(net, reg_vias[layer_name], True).count()
        bbox = combined_region.bbox()
        net_geom[net.expanded_name()] = {
            "areas": areas,
            "via_count": float(via_count),
            "span_x": bbox.width() * dbu if not bbox.empty() else 0.0,
            "span_y": bbox.height() * dbu if not bbox.empty() else 0.0,
            "est_r_ohm": est_r,
            "est_c_ff": est_c,
            "region": combined_region,
        }
    return net_geom


def _extract_gds_devices(
    top_cell: Any, dbu: float, chip_cx: float, chip_cy: float
) -> list[dict[str, Any]]:
    """Extract recognized OSIRIS device instances from the top cell.

    Args:
        top_cell (Any): _description_
        dbu (float): _description_
        chip_cx (float): _description_
        chip_cy (float): _description_

    Returns:
        list[dict[str, Any]]: _description_
    """
    devices: list[dict[str, Any]] = []
    for instance in top_cell.each_inst():
        cell_name = instance.cell.name
        type_id, sub_nf = _classify_osiris_gds_cell(cell_name)
        if type_id is None:
            continue
        box = instance.bbox()
        devices.append(
            {
                "cell_name": cell_name,
                "type_id": type_id,
                "sub_nf": sub_nf,
                "cx": box.center().x * dbu - chip_cx,
                "cy": box.center().y * dbu - chip_cy,
                "w": box.width() * dbu,
                "h": box.height() * dbu,
                "angle": instance.trans.angle,
                "mirror": float(instance.trans.is_mirror()),
                "bbox": box,
            }
        )
    return devices


def parse_gdsii(gds_path: Path) -> tuple:
    """Parse a GDSII file into an intermediate representation.

    Args:
        gds_path (Path): _description_

    Raises:
        FileNotFoundError: _description_

    Returns:
        tuple: _description_
    """
    gds_path = Path(gds_path)
    if not gds_path.is_file():
        msg = f"GDSII file does not exist: {gds_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    logger.debug("Reading GDSII file: %s", gds_path)
    layout = db.Layout()
    try:
        layout.read(str(gds_path))
    except Exception:
        logger.exception("Failed to read GDSII file: %s", gds_path)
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
    logger.debug("Read GDSII file %s with %d cells", gds_path, len(gds_devices))
    return gds_devices, net_geom, (chip_cx, chip_cy, dbu)
