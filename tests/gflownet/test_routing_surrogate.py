"""Tests for OSIRIS routing and PEXGNN checkpoint inference adapters."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import HeteroData

import ams_gfn.gflownet.routing as routing_module
import ams_gfn.gflownet.surrogate as surrogate_module
from ams_gfn.gflownet.routing import OsirisRouter, RoutedLayout
from ams_gfn.gflownet.surrogate import PEXGNNSurrogateScorer
from ams_gfn.models.pex_gnn import (
    COMPONENT_FEATURES,
    NEAR_EDGE,
    NET_FEATURES,
    PEXGNN,
    PIN_EDGE,
    PIN_EDGE_REVERSE,
)


def _surrogate_graph() -> HeteroData:
    graph = HeteroData()
    graph["component"].x = torch.zeros((1, COMPONENT_FEATURES))
    graph["component"].device_type = torch.zeros(1, dtype=torch.long)
    graph["component"].model = torch.zeros(1, dtype=torch.long)
    graph["net"].x = torch.zeros((1, NET_FEATURES))
    graph[PIN_EDGE].edge_index = torch.tensor([[0], [0]])
    graph[PIN_EDGE].edge_attr = torch.zeros((1, 2))
    graph[PIN_EDGE].terminal_id = torch.zeros(1, dtype=torch.long)
    graph[PIN_EDGE_REVERSE].edge_index = torch.tensor([[0], [0]])
    graph[NEAR_EDGE].edge_index = torch.empty((2, 0), dtype=torch.long)
    graph[NEAR_EDGE].edge_attr = torch.zeros((1, 1))
    return graph


def test_pexgnn_scorer_restores_directory_checkpoint_and_batches_layouts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Restore best_model.ckpt and return three log10 PEX predictions per layout."""
    model = PEXGNN(1, hidden_dim=8, num_layers=1, dropout=0.0)
    checkpoint_dir = tmp_path / "surrogate"
    checkpoint_dir.mkdir()
    torch.save({"model": model.state_dict()}, checkpoint_dir / "best_model.ckpt")

    class FakeConverter:
        def __init__(self, *args, **kwargs):
            pass

        def convert(self, circuit):
            return _surrogate_graph()

    monkeypatch.setattr(surrogate_module, "CircuitHeteroDataConverter", FakeConverter)
    monkeypatch.setattr(surrogate_module, "build_circuit", lambda *args: object())
    scorer = PEXGNNSurrogateScorer(
        model,
        checkpoint_path=checkpoint_dir,
        spice_path=tmp_path / "design.sp",
        components_model_vocab={},
    )

    predictions = scorer.score([tmp_path / "a.gds", tmp_path / "b.gds"])

    assert predictions.shape == (2, 3)
    assert torch.isfinite(predictions).all()


def test_osiris_router_maps_group_offsets_and_checks_lvs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Translate all matched tiles and return a workspace only after LVS passes."""
    template = tmp_path / "template"
    template.mkdir()
    (template / "base.gds").write_bytes(b"baseline")
    layers_dir = template / "3_pnr/inputs"
    layers_dir.mkdir(parents=True)
    (layers_dir / "layers.json").write_text(
        '{"ScaleFactor": 1, "Abstraction": [{"Layer": "M2", "Pitch": 420}]}',
        encoding="utf-8",
    )
    osiris_root = tmp_path / "osiris"
    lvs_script = osiris_root / "2_flow/5_reroute/2_reroute_lvs.sh"
    lvs_script.parent.mkdir(parents=True)
    lvs_script.write_text("", encoding="utf-8")
    pdk_dir = tmp_path / "pdk"
    pdk_dir.mkdir()
    executable = tmp_path / "schematic2layout"
    executable.write_text("", encoding="utf-8")
    devices = [
        {"cx": -1.0, "cy": 0.0, "w": 2.0, "h": 1.0},
        {"cx": 1.0, "cy": 0.0, "w": 2.0, "h": 1.0},
    ]
    monkeypatch.setattr(
        routing_module,
        "parse_gdsii",
        lambda *args: (devices, {}, (0.0, 0.0, 0.001)),
    )

    def select_all(component, candidates, net_geometry, used_tiles):
        matches = []
        for index, tile in enumerate(candidates):
            if index not in used_tiles:
                used_tiles.add(index)
                matches.append((index, tile))
        return matches

    monkeypatch.setattr(routing_module, "_choose_gds_devices", select_all)
    original_which = routing_module.shutil.which
    monkeypatch.setattr(
        routing_module.shutil,
        "which",
        lambda command, path=None: (
            f"/mock/{command}"
            if command in {"magic", "netgen"}
            else original_which(command, path=path)
        ),
    )
    subprocess_calls = []

    def fake_run(command, **kwargs):
        subprocess_calls.append(command)
        return SimpleNamespace(returncode=0, stdout="LVS clean", stderr="")

    monkeypatch.setattr(routing_module.subprocess, "run", fake_run)
    router = OsirisRouter(
        SimpleNamespace(components=[SimpleNamespace(name="M1")]),
        template_dir=template,
        baseline_gds="base.gds",
        osiris_root=osiris_root,
        pdk_dir=pdk_dir,
        schematic2layout=str(executable),
    )

    routed = router.route(
        {
            "circuit": "test",
            "components": [{"name": "M1", "target_x_um": 2.0, "target_y_um": 1.22}],
        }
    )

    assert isinstance(routed, RoutedLayout)
    route_calls = [
        command for command in subprocess_calls if command[0] == str(executable)
    ]
    assert len(route_calls) == 2
    assert "--transformation=2000,1260;2000,1260;" in route_calls[0]
    assert (routed.gds_path).is_file()
    routed.cleanup()


def test_osiris_router_reports_missing_lvs_tools(tmp_path: Path, monkeypatch) -> None:
    """Fail before training when required Magic and Netgen executables are absent."""
    template = tmp_path / "template"
    template.mkdir()
    (template / "base.gds").touch()
    osiris_root = tmp_path / "osiris"
    lvs_script = osiris_root / "2_flow/5_reroute/2_reroute_lvs.sh"
    lvs_script.parent.mkdir(parents=True)
    lvs_script.touch()
    pdk_dir = tmp_path / "pdk"
    pdk_dir.mkdir()
    schematic2layout = tmp_path / "schematic2layout"
    schematic2layout.touch()
    original_which = routing_module.shutil.which
    monkeypatch.setattr(
        routing_module.shutil,
        "which",
        lambda command, path=None: (
            None
            if command in {"magic", "netgen"}
            else original_which(command, path=path)
        ),
    )

    with pytest.raises(FileNotFoundError, match="magic, netgen"):
        OsirisRouter(
            SimpleNamespace(components=[]),
            template_dir=template,
            baseline_gds="base.gds",
            osiris_root=osiris_root,
            pdk_dir=pdk_dir,
            schematic2layout=str(schematic2layout),
        )


def test_osiris_router_can_skip_lvs_for_smoke_test(tmp_path: Path, monkeypatch) -> None:
    """Return routed GDS in explicit smoke mode without invoking the LVS script."""
    template = tmp_path / "template"
    template.mkdir()
    (template / "base.gds").touch()
    layers_dir = template / "3_pnr/inputs"
    layers_dir.mkdir(parents=True)
    (layers_dir / "layers.json").write_text(
        '{"ScaleFactor": 1, "Abstraction": [{"Layer": "M2", "Pitch": 420}]}',
        encoding="utf-8",
    )
    osiris_root = tmp_path / "osiris"
    lvs_script = osiris_root / "2_flow/5_reroute/2_reroute_lvs.sh"
    lvs_script.parent.mkdir(parents=True)
    lvs_script.touch()
    pdk_dir = tmp_path / "pdk"
    pdk_dir.mkdir()
    executable = tmp_path / "schematic2layout"
    executable.touch()
    devices = [{"cx": 0.0, "cy": 0.0, "w": 2.0, "h": 1.0}]
    monkeypatch.setattr(
        routing_module, "parse_gdsii", lambda *args: (devices, {}, (0.0, 0.0, 0.001))
    )

    def select_single(component, candidates, geometry, used):
        if 0 in used:
            return []
        used.add(0)
        return [(0, candidates[0])]

    monkeypatch.setattr(routing_module, "_choose_gds_devices", select_single)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        (Path(command[1]) / "base.gds").touch()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(routing_module.subprocess, "run", fake_run)
    router = OsirisRouter(
        SimpleNamespace(components=[SimpleNamespace(name="M1")]),
        template_dir=template,
        baseline_gds="base.gds",
        osiris_root=osiris_root,
        pdk_dir=pdk_dir,
        schematic2layout=str(executable),
        require_lvs=False,
    )

    routed = router.route(
        {
            "circuit": "test",
            "components": [{"name": "M1", "target_x_um": 0.0, "target_y_um": 0.0}],
        }
    )

    assert isinstance(routed, RoutedLayout)
    assert len(calls) == 1
    routed.cleanup()
