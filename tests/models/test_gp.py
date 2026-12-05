"""Tests for the probabilistic surrogate interface and the GP surrogate API."""

import numpy as np
import pytest
import torch

from ams_gfn.models.base import (
    ProbabilisticSurrogate,
    moves_to_features,
)
from ams_gfn.models.gp import GPSurrogate


def test_moves_to_features_flattens_and_converts_to_um() -> None:
    """(n_tiles, 2) moves in nm become a flat [dx_0, dy_0, ...] vector in µm."""
    moves = np.array([[100, 0], [0, -200], [500, 600]])
    x = moves_to_features(moves, n_tiles=3)
    assert torch.allclose(x, torch.tensor([0.1, 0.0, 0.0, -0.2, 0.5, 0.6]))


def test_moves_to_features_baseline_is_zero() -> None:
    """The baseline layout (moves.npy holds None) has no move."""
    assert torch.equal(moves_to_features(None, n_tiles=11), torch.zeros(22))


def test_moves_to_features_rejects_wrong_shape() -> None:
    """Moves for the wrong number of tiles raise ValueError."""
    with pytest.raises(ValueError):
        moves_to_features(np.zeros((5, 2)), n_tiles=11)


def test_gp_surrogate_follows_the_interface() -> None:
    """GPSurrogate has fit / update / predict, like any ProbabilisticSurrogate."""
    assert isinstance(GPSurrogate(), ProbabilisticSurrogate)


def test_gp_surrogate_rejects_unknown_kernel() -> None:
    """Only the supported kernels are accepted."""
    with pytest.raises(ValueError):
        GPSurrogate(kernel="linear")


def test_gp_surrogate_is_a_module() -> None:
    """GPSurrogate is an nn.Module, so it can be called like any model."""
    assert isinstance(GPSurrogate(), torch.nn.Module)
