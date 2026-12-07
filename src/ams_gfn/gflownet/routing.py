"""Route complete placements through OSIRIS before surrogate scoring."""

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from torch import Tensor

from ams_gfn.data.builders.circuit import _choose_gds_devices
from ams_gfn.data.parsers.gdsii import parse_gdsii
from ams_gfn.data.types import Circuit
from ams_gfn.utils.logging import get_logger, rank_zero_info, rank_zero_warning

logger = get_logger(__name__)


@dataclass
class RoutedLayout:
    """A routed GDS file whose temporary workspace remains alive until scoring."""

    gds_path: Path
    _workspace: tempfile.TemporaryDirectory

    def cleanup(self) -> None:
        """Remove the per-candidate OSIRIS workspace."""
        self._workspace.cleanup()


class Router(Protocol):
    """Routes a placement into a routed layout."""

    def route(self, placement: dict[str, Any]) -> Any | None:
        """Return the routed layout, or ``None`` if the placement is unroutable.

        ``placement`` is ``PlacementEnv.to_placement_dict()`` or
        ``PlacementEnv.to_circuit_graph()``, depending on the proxy's ``export``.
        """
        ...


class LayoutScorer(Protocol):
    """Scores routed layouts, e.g. the surrogate GNN."""

    def score(self, layouts: Sequence[Any]) -> Tensor:
        """Return the predicted PEX values, shape ``(len(layouts), n_bands)``.

        One ``log10`` PEX value per frequency band (3 bands in OSIRIS), the same
        format as the dataset target ``y`` (``_pex_target`` in
        ``ams_gfn.data.datasets``). PEX is the RMSE between the pre- and
        post-layout frequency response (OSIRIS ``pex.py``): lower is better.
        """
        ...


class OsirisRouter:
    """Run OSIRIS ``schematic2layout`` and LVS in an isolated template copy.

    The template must be a prepared OSIRIS working directory containing its
    circuit netlist, ``.const.json`` and baseline GDS. ``baseline_gds`` is the
    path to that GDS relative to the template. GDS tiles matched to one SPICE
    component are translated together, preserving their internal geometry.
    OSIRIS' ``process_cell`` traversal order is used as the tile index order.
    """

    def __init__(
        self,
        circuit: Circuit,
        *,
        template_dir: str | Path,
        baseline_gds: str | Path,
        osiris_root: str | Path,
        tools_bin_dir: str | Path | None = None,
        pdk_dir: str | Path,
        schematic2layout: str = "schematic2layout",
        move_nm: int = 100,
        timeout_seconds: int = 600,
        require_lvs: bool = True,
    ) -> None:
        """Validate OSIRIS paths and map flattened GDS tiles to components."""
        self.circuit = circuit
        self.template_dir = Path(template_dir).expanduser().resolve()
        self.baseline_gds = Path(baseline_gds)
        if self.baseline_gds.is_absolute():
            raise ValueError("baseline_gds must be relative to template_dir")
        self.osiris_root = Path(osiris_root).expanduser().resolve()
        self.pdk_dir = Path(pdk_dir).expanduser().resolve()
        self.command_env = os.environ.copy()
        if tools_bin_dir is not None:
            tools_path = Path(tools_bin_dir).expanduser().resolve()
            if not tools_path.is_dir():
                raise FileNotFoundError(
                    f"OSIRIS tools bin directory not found: {tools_path}"
                )
            self.command_env["PATH"] = os.pathsep.join(
                [str(tools_path), self.command_env.get("PATH", "")]
            )
        executable = shutil.which(schematic2layout, path=self.command_env.get("PATH"))
        if executable is None and Path(schematic2layout).is_file():
            executable = str(Path(schematic2layout).expanduser().resolve())
        if executable is None:
            raise FileNotFoundError(
                f"schematic2layout executable not found: {schematic2layout}"
            )
        self.schematic2layout = executable
        lvs_script = self.osiris_root / "2_flow/5_reroute/2_reroute_lvs.sh"
        if not self.template_dir.is_dir():
            raise FileNotFoundError(
                f"OSIRIS template directory not found: {self.template_dir}"
            )
        if not (self.template_dir / self.baseline_gds).is_file():
            raise FileNotFoundError(
                f"Baseline GDS not found: {self.template_dir / self.baseline_gds}"
            )
        if not lvs_script.is_file():
            raise FileNotFoundError(
                f"OSIRIS reroute LVS script not found: {lvs_script}"
            )
        if not self.pdk_dir.is_dir():
            raise FileNotFoundError(f"OSIRIS PDK directory not found: {self.pdk_dir}")
        if move_nm <= 0 or timeout_seconds <= 0:
            raise ValueError("move_nm and timeout_seconds must be positive")
        self.require_lvs = require_lvs
        if self.require_lvs:
            missing_tools = [
                tool
                for tool in ("magic", "netgen")
                if shutil.which(tool, path=self.command_env.get("PATH")) is None
            ]
            if missing_tools:
                raise FileNotFoundError(
                    "OSIRIS LVS requires missing executable(s): "
                    f"{', '.join(missing_tools)}. Load/install these tools, or set "
                    "proxy.router.require_lvs=false for a routing smoke test only."
                )
        layer_file = self.template_dir / "3_pnr/inputs/layers.json"
        if not layer_file.is_file():
            raise FileNotFoundError(
                f"OSIRIS routing layer grid not found: {layer_file}"
            )
        layer_data = json.loads(layer_file.read_text(encoding="utf-8"))
        m2_layers = [
            layer
            for layer in layer_data.get("Abstraction", [])
            if layer.get("Layer") == "M2"
        ]
        if not m2_layers or int(m2_layers[0].get("Pitch", 0)) <= 0:
            raise ValueError(f"OSIRIS layer data has no valid M2 pitch: {layer_file}")
        self.m2_pin_pitch_nm = int(m2_layers[0]["Pitch"])
        self.lvs_script = lvs_script
        self.move_nm = move_nm
        self.timeout_seconds = timeout_seconds

        devices, net_geometry, _ = parse_gdsii(self.template_dir / self.baseline_gds)
        self.tiles_by_component: dict[str, list[int]] = {}
        used_tiles: set[int] = set()
        for component in circuit.components:
            matches = _choose_gds_devices(component, devices, net_geometry, used_tiles)
            if not matches:
                raise ValueError(
                    f"No OSIRIS GDS tile matched component {component.name}"
                )
            self.tiles_by_component[component.name] = [index for index, _ in matches]
        if len(used_tiles) != len(devices):
            raise ValueError(
                "OSIRIS baseline has unassigned GDS tiles; refusing to route an "
                "ambiguous SPICE-to-tile mapping"
            )
        self.devices = devices

    def _tile_offsets(self, placement: dict[str, Any]) -> list[tuple[int, int]]:
        records = {item["name"]: item for item in placement.get("components", [])}
        offsets: list[tuple[int, int] | None] = [None] * len(self.devices)
        for component_name, tile_indices in self.tiles_by_component.items():
            record = records.get(component_name)
            if record is None:
                raise ValueError(f"Placement is missing component {component_name}")
            if "target_x_um" not in record or "target_y_um" not in record:
                raise ValueError(
                    "Placement must include target_x_um and target_y_um; "
                    "use PlacementEnv.to_placement_dict()"
                )
            left = min(
                self.devices[index]["cx"] - self.devices[index]["w"] / 2
                for index in tile_indices
            )
            right = max(
                self.devices[index]["cx"] + self.devices[index]["w"] / 2
                for index in tile_indices
            )
            bottom = min(
                self.devices[index]["cy"] - self.devices[index]["h"] / 2
                for index in tile_indices
            )
            top = max(
                self.devices[index]["cy"] + self.devices[index]["h"] / 2
                for index in tile_indices
            )
            dx = round((float(record["target_x_um"]) - (left + right) / 2) * 1000)
            dy = round((float(record["target_y_um"]) - (bottom + top) / 2) * 1000)
            dx = round(dx / self.move_nm) * self.move_nm
            # ALIGN checks M2 pin centers against the PDK track pitch during LEF
            # generation; a generic 100 nm move can put an otherwise valid pin off-grid.
            dy = round(dy / self.m2_pin_pitch_nm) * self.m2_pin_pitch_nm
            for index in tile_indices:
                offsets[index] = (dx, dy)
        if any(offset is None for offset in offsets):
            missing = [index for index, offset in enumerate(offsets) if offset is None]
            raise ValueError(f"No SPICE component matched OSIRIS GDS tiles {missing}")
        return [offset for offset in offsets if offset is not None]

    def route(self, placement: dict[str, Any]) -> RoutedLayout | None:
        """Route one placement, optionally requiring LVS validation."""
        offsets = self._tile_offsets(placement)
        transformation = "".join(f"{dx},{dy};" for dx, dy in offsets)
        workspace = tempfile.TemporaryDirectory(prefix="ams_gfn_osiris_")
        work_dir = Path(workspace.name) / self.template_dir.name
        shutil.copytree(self.template_dir, work_dir)
        routed_gds = work_dir / self.baseline_gds

        tile_indices = [
            index for index, offset in enumerate(offsets) if offset != (0, 0)
        ] or [0]
        try:
            for tile_index in tile_indices:
                result = subprocess.run(
                    [
                        self.schematic2layout,
                        str(work_dir),
                        "-p",
                        str(self.pdk_dir),
                        "-w",
                        str(work_dir),
                        "--cell_to_move",
                        str(tile_index),
                        f"--transformation={transformation}",
                        "--flow_start=4_reroute",
                    ],
                    cwd=self.osiris_root,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    env=self.command_env,
                )
                if result.returncode != 0:
                    rank_zero_warning(
                        logger,
                        "OSIRIS routing failed for tile %d: %s",
                        tile_index,
                        result.stderr.strip() or result.stdout.strip(),
                    )
                    workspace.cleanup()
                    return None

            if self.require_lvs:
                lvs = subprocess.run(
                    ["bash", str(self.lvs_script), str(work_dir)],
                    cwd=self.osiris_root,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    env=self.command_env,
                )
                lvs_output = f"{lvs.stdout}\n{lvs.stderr}"
                if lvs.returncode != 0 or any(
                    message in lvs_output
                    for message in (
                        "Netlists do not match",
                        "Top level cell failed pin matching",
                    )
                ):
                    rank_zero_warning(
                        logger,
                        "OSIRIS LVS failed for %s: %s",
                        placement.get("circuit", "<unknown>"),
                        lvs_output.strip(),
                    )
                    workspace.cleanup()
                    return None
            else:
                rank_zero_warning(
                    logger,
                    "Skipping LVS for %s; use this only for pipeline smoke tests",
                    placement.get("circuit", "<unknown>"),
                )
            if not routed_gds.is_file():
                rank_zero_warning(logger, "OSIRIS did not produce %s", routed_gds)
                workspace.cleanup()
                return None

            rank_zero_info(
                logger,
                "OSIRIS routed %s (LVS required: %s)",
                placement.get("circuit", "<unknown>"),
                self.require_lvs,
            )
            return RoutedLayout(routed_gds, workspace)
        except (OSError, subprocess.SubprocessError):
            workspace.cleanup()
            logger.exception("OSIRIS route invocation failed")
            return None
