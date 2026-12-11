"""test package is importable."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf


def test_package_is_importable() -> None:
    """Test to import package."""
    import ams_gfn  # noqa: F401


@pytest.mark.parametrize("mode", ["debug", "online"])
def test_training_logger_mode_controls_project_debug_logging(
    mode, monkeypatch, caplog
) -> None:
    """Enable project DEBUG logs in debug mode before constructing the bundle."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_model.py"
    spec = importlib.util.spec_from_file_location("ams_gfn_train_model", path)
    assert spec is not None and spec.loader is not None
    train_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_model)

    class FakeFactory:
        def __init__(self, **kwargs):
            logging.getLogger("ams_gfn.data").debug("building dataset")

        def build(self):
            return SimpleNamespace(
                trainer=SimpleNamespace(fit=lambda *args: None),
                model=None,
                dataloaders={},
                target_scaler=None,
            )

    project_logger = logging.getLogger("ams_gfn")
    monkeypatch.setattr(project_logger, "level", logging.NOTSET)
    monkeypatch.setattr(train_model, "build_wandb_logger", lambda config: None)
    monkeypatch.setattr(train_model, "TrainingFactory", FakeFactory)
    caplog.set_level(logging.INFO)
    caplog.handler.setLevel(logging.DEBUG)

    cfg = OmegaConf.create(
        {"logger": {"mode": mode}, "data": {}, "model": {}, "training": {}}
    )
    train_model.run_pipeline(cfg)

    assert ("building dataset" in caplog.messages) == (mode == "debug")
