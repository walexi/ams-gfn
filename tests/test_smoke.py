"""test package is importable."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

_TRAIN_MODEL_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_model.py"
_TRAIN_MODEL_SPEC = importlib.util.spec_from_file_location(
    "ams_gfn_train_model_script", _TRAIN_MODEL_PATH
)
assert _TRAIN_MODEL_SPEC is not None and _TRAIN_MODEL_SPEC.loader is not None
train_model = importlib.util.module_from_spec(_TRAIN_MODEL_SPEC)
_TRAIN_MODEL_SPEC.loader.exec_module(train_model)


def test_package_is_importable() -> None:
    """Test to import package."""
    import ams_gfn  # noqa: F401


def test_training_entrypoint_applies_seed_before_building_bundle(monkeypatch) -> None:
    """Seed random state before constructing the logger and training bundle."""
    events = []

    class FakeLogger:
        def finalize(self, status):
            events.append(("finalize", status))

    class FakeTrainer:
        def fit(self, model, dataloaders):
            events.append("fit")

    class FakeFactory:
        def __init__(self, **kwargs):
            events.append("factory")

        def build(self):
            return SimpleNamespace(
                trainer=FakeTrainer(), model=object(), dataloaders={}
            )

    monkeypatch.setattr(
        train_model,
        "seed_everything",
        lambda seed, workers: events.append(("seed", seed, workers)),
    )
    monkeypatch.setattr(
        train_model,
        "build_wandb_logger",
        lambda config: events.append("logger") or FakeLogger(),
    )
    monkeypatch.setattr(train_model, "TrainingFactory", FakeFactory)
    monkeypatch.setattr(train_model, "rank_zero_info", lambda *args: None)

    train_model.run_pipeline(
        OmegaConf.create(
            {
                "seed": 12345,
                "logger": {},
                "data": {},
                "model": {},
                "training": {},
            }
        )
    )

    assert events[:3] == [("seed", 12345, True), "logger", "factory"]
    assert events[-2:] == ["fit", ("finalize", "success")]
