"""Route complete placements through OSIRIS before surrogate scoring."""

import itertools
import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from torch import Tensor

from ams_gfn.data.enum import OrientationType
from ams_gfn.data.types import Circuit
from ams_gfn.utils.logging import get_logger, rank_zero_log

logger = get_logger(__name__)

# ALIGN writes the placement it hands to the router here.
PLACER_DUMP = Path("3_pnr/__placer_dump__.json")
LAYERS_FILE = Path("3_pnr/inputs/layers.json")

# ALIGN's (sX, sY) mirror signs. It has no 90-degree rotations.
ORIENTATION_SIGNS = {
    OrientationType.R0: (1, 1),
    OrientationType.MY: (-1, 1),
    OrientationType.MX: (1, -1),
    OrientationType.R180: (-1, -1),
}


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

        One ``log(1 + PEX)`` value per frequency band (3 bands in OSIRIS), the
        unscaled dataset target ``y`` (``ams_gfn.data.datasets``). PEX is the
        RMSE between the pre- and post-layout frequency response (OSIRIS
        ``pex.py``): lower is better.
        """
        ...


class OsirisRouter:
    """Route placements with OSIRIS ``schematic2layout`` in a template copy.

    The template must be a prepared OSIRIS working directory: netlist,
    ``.const.json``, baseline GDS and ``.errors`` report, and ALIGN's
    ``3_pnr`` intermediates. ``baseline_gds`` is relative to the template.

    The tile positions are written into ALIGN's placer dump and OSIRIS is
    restarted at ``3_pnr:route``. ``--transformation`` is not used: it shifts the
    geometry inside each tile but leaves the tiles where they are.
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
        timeout_seconds: int = 600,
        require_lvs: bool = True,
    ) -> None:
        """Validate OSIRIS paths and map components to ALIGN instances."""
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
        if not (self.template_dir / PLACER_DUMP).is_file():
            raise FileNotFoundError(
                f"ALIGN placer dump not found: {self.template_dir / PLACER_DUMP}"
            )
        if not lvs_script.is_file():
            raise FileNotFoundError(
                f"OSIRIS reroute LVS script not found: {lvs_script}"
            )
        if not self.pdk_dir.is_dir():
            raise FileNotFoundError(f"OSIRIS PDK directory not found: {self.pdk_dir}")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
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
        self.lvs_script = lvs_script
        self.timeout_seconds = timeout_seconds
        # Tiles must sit on the vertical (M1) and horizontal (M2) routing tracks.
        self.pitch_nm = self._track_pitch()
        self.layout_name = self.baseline_gds.stem
        self.errors_file = self.baseline_gds.with_suffix(".errors")
        baseline_errors = self._count_errors(self.template_dir)
        if baseline_errors is None:
            raise FileNotFoundError(
                "OSIRIS baseline error report not found: "
                f"{self.template_dir / self.errors_file}"
            )
        self.baseline_errors = baseline_errors
        self._read_tiles(json.loads((self.template_dir / PLACER_DUMP).read_text()))

    def _track_pitch(self) -> tuple[int, int]:
        layer_file = self.template_dir / LAYERS_FILE
        if not layer_file.is_file():
            raise FileNotFoundError(
                f"OSIRIS routing layer grid not found: {layer_file}"
            )
        layers = json.loads(layer_file.read_text(encoding="utf-8"))
        pitch = {
            layer.get("Layer"): int(layer.get("Pitch") or 0)
            for layer in layers.get("Abstraction", [])
        }
        if pitch.get("M1", 0) <= 0 or pitch.get("M2", 0) <= 0:
            raise ValueError(f"OSIRIS layer data has no M1/M2 pitch: {layer_file}")
        return pitch["M1"], pitch["M2"]

    def _count_errors(self, work_dir: Path) -> tuple[int, int] | None:
        """``(shorts, opens)`` found by ALIGN, or ``None`` without a report."""
        path = work_dir / self.errors_file
        if not path.is_file():
            return None
        lines = path.read_text(encoding="utf-8").splitlines()
        return (
            sum(line.startswith("SHORT") for line in lines),
            sum(line.startswith("OPEN") for line in lines),
        )

    def _layout_module(self, dump: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """The baseline's alternative in a placer dump, and its only module."""
        alternatives = dict(dump[2])
        if self.layout_name not in alternatives:
            raise ValueError(f"ALIGN placer dump has no layout {self.layout_name}")
        alternative = alternatives[self.layout_name]
        if len(alternative["modules"]) != 1:
            raise ValueError("Hierarchical ALIGN placements are not supported")
        return alternative, alternative["modules"][0]

    def _read_tiles(self, dump: list[Any]) -> None:
        alternative, module = self._layout_module(dump)
        sizes = {
            leaf["concrete_name"]: (
                leaf["bbox"][2] - leaf["bbox"][0],
                leaf["bbox"][3] - leaf["bbox"][1],
            )
            for leaf in alternative["leaves"]
        }
        tiles = {
            instance["instance_name"].upper(): sizes[instance["concrete_template_name"]]
            for instance in module["instances"]
        }
        # ALIGN calls component M0 "X_M0".
        self.instance_names = {
            component.name: f"X_{component.name}".upper()
            for component in self.circuit.components
        }
        if set(self.instance_names.values()) != set(tiles):
            raise ValueError(
                "ALIGN instances do not match the circuit's components: "
                f"{sorted(set(self.instance_names.values()) ^ set(tiles))}"
            )
        self.tile_size_nm = {
            name: tiles[instance] for name, instance in self.instance_names.items()
        }
        for component in self.circuit.components:
            w, h = self.tile_size_nm[component.name]
            if component.bw is None or component.bh is None:
                continue
            if abs(component.bw * 1000 - w) > 1 or abs(component.bh * 1000 - h) > 1:
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "%s is %.2fx%.2f um in the circuit but %.2fx%.2f um in the "
                    "OSIRIS template; its placements may overlap",
                    component.name,
                    component.bw,
                    component.bh,
                    w / 1000,
                    h / 1000,
                )

    def _tile_rects(
        self, placement: dict[str, Any]
    ) -> dict[str, tuple[int, int, int, int]]:
        """On-track ``(left, bottom, right, top)`` in nm, starting at the origin."""
        records = {item["name"]: item for item in placement.get("components", [])}
        missing = sorted(set(self.tile_size_nm) - set(records))
        if missing:
            raise ValueError(f"Placement is missing components {missing}")
        corners = {}
        for name, (w, h) in self.tile_size_nm.items():
            record = records[name]
            if "target_x_um" not in record or "target_y_um" not in record:
                raise ValueError(
                    "Placement must include target_x_um and target_y_um; "
                    "use PlacementEnv.to_placement_dict()"
                )
            corners[name] = (
                round((record["target_x_um"] * 1000 - w / 2) / self.pitch_nm[0]),
                round((record["target_y_um"] * 1000 - h / 2) / self.pitch_nm[1]),
            )
        x0 = min(x for x, _ in corners.values())
        y0 = min(y for _, y in corners.values())
        rects = {}
        for name, (x, y) in corners.items():
            left, bottom = (x - x0) * self.pitch_nm[0], (y - y0) * self.pitch_nm[1]
            w, h = self.tile_size_nm[name]
            rects[name] = (left, bottom, left + w, bottom + h)
        return rects

    def _place(
        self,
        dump: list[Any],
        placement: dict[str, Any],
        rects: dict[str, tuple[int, int, int, int]],
    ) -> None:
        """Write the placement into an ALIGN placer dump."""
        _, module = self._layout_module(dump)
        instances = {i["instance_name"].upper(): i for i in module["instances"]}
        orientations = {
            item["name"]: OrientationType[item.get("orientation", "R0")]
            for item in placement["components"]
        }
        for name, (left, bottom, right, top) in rects.items():
            if orientations[name] not in ORIENTATION_SIGNS:
                raise ValueError(f"ALIGN cannot place {name} as {orientations[name]!r}")
            sx, sy = ORIENTATION_SIGNS[orientations[name]]
            # A mirrored tile extends left of / below its origin.
            instances[self.instance_names[name]]["transformation"] = {
                "oX": left if sx > 0 else right,
                "oY": bottom if sy > 0 else top,
                "sX": sx,
                "sY": sy,
            }
        px, py = self.pitch_nm
        module["bbox"] = [
            0,
            0,
            -(-max(r[2] for r in rects.values()) // px) * px,
            -(-max(r[3] for r in rects.values()) // py) * py,
        ]

    def route(self, placement: dict[str, Any]) -> RoutedLayout | None:
        """Route one placement; ``None`` if the result is not a valid layout.

        OSIRIS exits with 0 even when nets are shorted or open, so the result is
        checked. With ``require_lvs``, LVS decides. Without it, a layout is
        rejected if ALIGN reports more shorts or more opens than in the baseline.
        That is only a rough check: ALIGN reports opens in layouts that pass LVS
        (the baselines included), and misses some that do not.
        """
        rects = self._tile_rects(placement)
        for (a, ra), (b, rb) in itertools.combinations(rects.items(), 2):
            if ra[0] < rb[2] and rb[0] < ra[2] and ra[1] < rb[3] and rb[1] < ra[3]:
                rank_zero_log(
                    logger, logging.WARNING, "Cannot route: %s and %s overlap", a, b
                )
                return None
        workspace = tempfile.TemporaryDirectory(prefix="ams_gfn_osiris_")
        work_dir = Path(workspace.name) / self.template_dir.name
        shutil.copytree(self.template_dir, work_dir)
        routed_gds = work_dir / self.baseline_gds
        # So that a run without output is never mistaken for the baseline.
        routed_gds.unlink()
        (work_dir / self.errors_file).unlink()

        dump_path = work_dir / PLACER_DUMP
        dump = json.loads(dump_path.read_text(encoding="utf-8"))
        self._place(dump, placement, rects)
        dump_path.write_text(json.dumps(dump), encoding="utf-8")
        try:
            result = subprocess.run(
                [
                    self.schematic2layout,
                    str(work_dir),
                    "-p",
                    str(self.pdk_dir),
                    "-w",
                    str(work_dir),
                    "--flow_start=3_pnr:route",
                ],
                cwd=self.osiris_root,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                env=self.command_env,
            )
            if result.returncode != 0:
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "OSIRIS routing failed: %s",
                    result.stderr.strip() or result.stdout.strip(),
                )
                workspace.cleanup()
                return None
            errors = self._count_errors(work_dir)
            baseline = self.baseline_errors
            if errors is None or not routed_gds.is_file():
                rank_zero_log(
                    logger, logging.WARNING, "OSIRIS did not produce %s", routed_gds
                )
                workspace.cleanup()
                return None
            if not self.require_lvs and any(
                new > old for new, old in zip(errors, baseline, strict=True)
            ):
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "OSIRIS layout has %d shorts and %d opens (baseline: %d and %d)",
                    *errors,
                    *baseline,
                )
                workspace.cleanup()
                return None

            if self.require_lvs:
                # Netgen's report, missing if Magic or Netgen did not run.
                report = work_dir / "comp.out"
                report.unlink(missing_ok=True)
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
                if (
                    lvs.returncode != 0
                    or any(
                        message in lvs_output
                        for message in (
                            "Netlists do not match",
                            "Top level cell failed pin matching",
                        )
                    )
                    or not report.is_file()
                    or "Circuits match" not in report.read_text(errors="replace")
                ):
                    rank_zero_log(
                        logger,
                        logging.WARNING,
                        "OSIRIS LVS failed for %s: %s",
                        placement.get("circuit", "<unknown>"),
                        lvs_output.strip(),
                    )
                    workspace.cleanup()
                    return None
            else:
                rank_zero_log(
                    logger,
                    logging.WARNING,
                    "Skipping LVS for %s; use this only for pipeline smoke tests",
                    placement.get("circuit", "<unknown>"),
                )
            rank_zero_log(
                logger,
                logging.INFO,
                "OSIRIS routed %s (LVS required: %s)",
                placement.get("circuit", "<unknown>"),
                self.require_lvs,
            )
            return RoutedLayout(routed_gds, workspace)
        except (OSError, subprocess.SubprocessError):
            workspace.cleanup()
            logger.exception("OSIRIS route invocation failed")
            return None
