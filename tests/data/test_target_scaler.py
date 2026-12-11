"""Tests for scaling three-band circuit targets."""

import pytest
import torch

from ams_gfn.data.constants import PEX_LOG10_FLOOR
from ams_gfn.data.target_scaler import TargetScaler


@pytest.fixture
def targets() -> torch.Tensor:
    """Return training targets with distinct statistics in each band."""
    return torch.tensor([[1.0, 3.0, 5.0], [3.0, 5.0, 5.0], [5.0, 7.0, 5.0]])


def test_fit_computes_per_band_statistics(targets: torch.Tensor) -> None:
    """Fit per-band means and sample deviations, clamping constant bands."""
    scaler = TargetScaler()

    assert scaler.fit(targets) is scaler
    assert torch.allclose(scaler.mean, torch.tensor([[3.0, 5.0, 5.0]]))
    torch.testing.assert_close(
        scaler.std, torch.tensor([[2.0, 2.0, PEX_LOG10_FLOOR]]), rtol=0, atol=0
    )


def test_scale_and_unscale_use_training_statistics(targets: torch.Tensor) -> None:
    """Center training data and restore separately scaled validation targets."""
    scaler = TargetScaler().fit(targets)
    validation = torch.tensor([[7.0, 1.0, 5.0]])

    assert torch.allclose(scaler.scale(targets).mean(dim=0), torch.zeros(3))
    scaled = scaler.scale(validation)
    assert torch.allclose(scaled, torch.tensor([[2.0, -2.0, 0.0]]))
    assert torch.allclose(scaler.unscale(scaled), validation)


@pytest.mark.parametrize("method", ["scale", "unscale", "state_dict"])
def test_operations_require_fitting(method: str) -> None:
    """Reject scaling, unscaling, and exporting before fitting."""
    scaler = TargetScaler()
    operation = getattr(scaler, method)

    with pytest.raises(RuntimeError, match="fitted"):
        if method == "state_dict":
            operation()
        else:
            operation(torch.zeros(1, 3))


@pytest.mark.parametrize("method", ["fit", "scale", "unscale"])
def test_operations_reject_invalid_types_and_shapes(method: str) -> None:
    """Accept only tensors with a batch dimension and three bands."""
    scaler = TargetScaler()
    operation = getattr(scaler, method)

    with pytest.raises(TypeError, match="torch.Tensor"):
        operation([[1.0, 2.0, 3.0]])
    for data in (torch.zeros(3), torch.zeros(2, 2), torch.zeros(1, 3, 1)):
        with pytest.raises(ValueError, match="shape"):
            operation(data)


def test_state_dict_round_trip(targets: torch.Tensor) -> None:
    """Restore the fitted statistics and obtain identical scaled targets."""
    scaler = TargetScaler().fit(targets)
    restored = TargetScaler()

    restored.load_state_dict(scaler.state_dict())

    assert torch.equal(restored.scale(targets), scaler.scale(targets))
    assert torch.allclose(restored.unscale(restored.scale(targets)), targets)


@pytest.mark.parametrize(
    "state", [{}, {"mean": torch.zeros(1, 3)}, {"std": torch.ones(1, 3)}]
)
def test_load_state_dict_requires_both_statistics(state: dict) -> None:
    """Reject states that do not contain both fitted statistics."""
    with pytest.raises(ValueError, match="mean.*std"):
        TargetScaler().load_state_dict(state)
