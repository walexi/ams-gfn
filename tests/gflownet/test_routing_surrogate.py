"""Tests for OSIRIS routing and PEXGNN checkpoint inference adapters."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch_geometric.data import Batch, HeteroData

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
    """Restore best_model.ckpt and return three predictions per layout."""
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


def test_pexgnn_scorer_undoes_the_saved_target_scaling(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """With a scaler in the checkpoint, scores are unscaled log(1 + PEX) values."""
    model = PEXGNN(1, hidden_dim=8, num_layers=1, dropout=0.0)
    mean, std = torch.tensor([[0.1, 0.2, 0.3]]), torch.tensor([[2.0, 3.0, 4.0]])
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"model": model.state_dict(), "scaler": {"mean": mean, "std": std}},
        checkpoint,
    )

    class FakeConverter:
        def __init__(self, *args, **kwargs):
            pass

        def convert(self, circuit):
            return _surrogate_graph()

    monkeypatch.setattr(surrogate_module, "CircuitHeteroDataConverter", FakeConverter)
    monkeypatch.setattr(surrogate_module, "build_circuit", lambda *args: object())
    scorer = PEXGNNSurrogateScorer(
        model,
        checkpoint_path=checkpoint,
        spice_path=tmp_path / "design.sp",
        components_model_vocab={},
    )

    predictions = scorer.score([tmp_path / "a.gds"])

    with torch.no_grad():
        scaled = model(Batch.from_data_list([_surrogate_graph()]))
    assert torch.allclose(predictions, scaled * std + mean)


def _router(tmp_path: Path, **kwargs) -> OsirisRouter:
    """Router on a fake template with two tiles, M1 (860x420 nm) and M2 (same)."""
    template = tmp_path / "template"
    (template / "3_pnr/inputs").mkdir(parents=True)
    (template / "BASE_0.gds").write_bytes(b"baseline")
    (template / "BASE_0.errors").write_text("OPEN a\n", encoding="utf-8")
    (template / "3_pnr/inputs/layers.json").write_text(
        json.dumps(
            {
                "Abstraction": [
                    {"Layer": "M1", "Pitch": 430},
                    {"Layer": "M2", "Pitch": 420},
                ]
            }
        ),
        encoding="utf-8",
    )
    origin = {"oX": 0, "oY": 0, "sX": 1, "sY": 1}
    module = {
        "bbox": [0, 0, 860, 420],
        "instances": [
            {
                "instance_name": f"X_{name}",
                "concrete_template_name": "TILE",
                "transformation": origin,
            }
            for name in ("M1", "M2")
        ],
    }
    leaves = [{"concrete_name": "TILE", "bbox": [0, 0, 860, 420]}]
    alternative = {"modules": [module], "leaves": leaves}
    (template / "3_pnr/__placer_dump__.json").write_text(
        json.dumps(["BASE", {}, [["BASE_0", alternative]], {}]), encoding="utf-8"
    )
    lvs_script = tmp_path / "osiris/2_flow/5_reroute/2_reroute_lvs.sh"
    lvs_script.parent.mkdir(parents=True)
    lvs_script.touch()
    (tmp_path / "pdk").mkdir()
    executable = tmp_path / "schematic2layout"
    executable.touch()
    options = {"require_lvs": False, **kwargs}
    circuit: Any = SimpleNamespace(
        components=[
            SimpleNamespace(name=name, bw=0.86, bh=0.42) for name in ("M1", "M2")
        ]
    )
    return OsirisRouter(
        circuit,
        template_dir=template,
        baseline_gds="BASE_0.gds",
        osiris_root=tmp_path / "osiris",
        pdk_dir=tmp_path / "pdk",
        schematic2layout=str(executable),
        **options,
    )


def _placement(x: float = 2.0, y: float = 1.0, orientation: str = "R0") -> dict:
    """M1 centred on the origin, M2 centred on ``(x, y)`` um."""
    m1 = {"name": "M1", "target_x_um": 0.0, "target_y_um": 0.0, "orientation": "R0"}
    m2 = {"name": "M2", "target_x_um": x, "target_y_um": y, "orientation": orientation}
    return {"circuit": "test", "components": [m1, m2]}


def _fake_osiris(
    monkeypatch,
    errors: str | None,
    returncode: int = 0,
    lvs_report: str | None = None,
) -> list:
    """Fake OSIRIS: write ``errors`` and ``lvs_report``, record each call."""
    calls: list = []

    def run(command, **kwargs):
        if command[0] == "bash":
            calls.append((command, None))
            if lvs_report is not None:
                (Path(command[2]) / "comp.out").write_text(lvs_report)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        work_dir = Path(command[1])
        assert not (work_dir / "BASE_0.gds").exists()
        calls.append(
            (command, json.loads((work_dir / "3_pnr/__placer_dump__.json").read_text()))
        )
        if errors is not None:
            (work_dir / "BASE_0.gds").write_bytes(b"routed")
            (work_dir / "BASE_0.errors").write_text(errors, encoding="utf-8")
        return SimpleNamespace(returncode=returncode, stdout="", stderr="")

    monkeypatch.setattr(routing_module.subprocess, "run", run)
    return calls


def test_osiris_router_writes_tile_positions(tmp_path: Path, monkeypatch) -> None:
    """Tiles are written on-track in the placer dump and only routing is rerun."""
    router = _router(tmp_path)
    calls = _fake_osiris(monkeypatch, "OPEN b\n")

    routed = router.route(_placement(x=2.0, y=1.0, orientation="MY"))

    assert isinstance(routed, RoutedLayout)
    assert routed.gds_path.read_bytes() == b"routed"
    routed.cleanup()
    assert len(calls) == 1
    command, dump = calls[0]
    assert "--flow_start=3_pnr:route" in command
    assert not any("--transformation" in argument for argument in command)
    module = dump[2][0][1]["modules"][0]
    m1, m2 = (i["transformation"] for i in module["instances"])
    # M1's corner (-430, -210) snaps to (-1, 0) tracks (round half to even).
    # M2's corner (1570, 790) snaps to (4, 2) tracks. M1 then moves to x = 0.
    assert m1 == {"oX": 0, "oY": 0, "sX": 1, "sY": 1}
    # MY: the origin is the right edge of the tile.
    assert m2 == {"oX": 5 * 430 + 860, "oY": 2 * 420, "sX": -1, "sY": 1}
    assert module["bbox"] == [0, 0, 5 * 430 + 860, 2 * 420 + 420]


@pytest.mark.parametrize(
    ("errors", "returncode"),
    [
        ("OPEN a\nOPEN b\n", 0),  # one more open than the baseline
        ("SHORT a\n", 0),  # one more short
        (None, 0),  # no output
        ("", 1),  # crash
    ],
)
def test_osiris_router_rejects_bad_layouts(
    tmp_path: Path, monkeypatch, errors: str | None, returncode: int
) -> None:
    """Crashes, missing outputs and layouts worse than the baseline are unroutable."""
    router = _router(tmp_path)
    _fake_osiris(monkeypatch, errors, returncode)

    assert router.route(_placement()) is None


def test_osiris_router_rejects_overlap_without_routing(
    tmp_path: Path, monkeypatch
) -> None:
    """Overlapping tiles are never sent to OSIRIS."""
    router = _router(tmp_path)
    calls = _fake_osiris(monkeypatch, "")

    assert router.route(_placement(x=0.1, y=0.0)) is None
    assert calls == []


def test_osiris_router_rejects_rotations_and_missing_components(
    tmp_path: Path, monkeypatch
) -> None:
    """ALIGN has no 90-degree rotations, and every component must be placed."""
    router = _router(tmp_path)
    _fake_osiris(monkeypatch, "")

    with pytest.raises(ValueError, match="cannot place M2"):
        router.route(_placement(orientation="R90"))
    with pytest.raises(ValueError, match="missing components"):
        router.route({"components": []})


@pytest.mark.parametrize(
    ("lvs_report", "valid"),
    [
        ("Circuits match uniquely.", True),
        ("Netlists do not match.", False),
        (None, False),  # Magic or Netgen did not run
    ],
)
def test_osiris_router_lets_lvs_decide(
    tmp_path: Path, monkeypatch, lvs_report: str | None, valid: bool
) -> None:
    """With ``require_lvs``, LVS decides, even if ALIGN reports more opens."""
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
    router = _router(tmp_path, require_lvs=True)
    calls = _fake_osiris(monkeypatch, "OPEN a\nOPEN b\n", lvs_report=lvs_report)

    routed = router.route(_placement())

    assert (routed is not None) == valid
    if routed is not None:
        routed.cleanup()
    assert [command[0] for command, _ in calls] == [router.schematic2layout, "bash"]


def test_osiris_router_reports_missing_lvs_tools(tmp_path: Path, monkeypatch) -> None:
    """Fail before training when required Magic and Netgen executables are absent."""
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
        _router(tmp_path, require_lvs=True)
