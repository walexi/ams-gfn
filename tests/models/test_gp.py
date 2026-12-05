"""Tests for the probabilistic surrogate interface and the GP surrogate API."""

import numpy as np
import pytest
import torch
from gpytorch.kernels import MaternKernel, RBFKernel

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


def toy_data(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth 3-output function of 4 inputs in [-0.5, 0.6] (like moves in µm)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 4, generator=g) * 1.1 - 0.5
    y = torch.stack(
        [
            torch.sin(3 * x[:, 0]) + x[:, 1],
            x[:, 2] ** 2 - x[:, 3],
            10.0 + 5.0 * x[:, 0] * x[:, 3],
        ],
        dim=1,
    )
    return x, y


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_gp_learns_a_smooth_function(kernel: str) -> None:
    """On held-out points, the GP is far better than predicting the mean."""
    x, y = toy_data(60)
    x_test, y_test = toy_data(200, seed=1)
    gp = GPSurrogate(kernel=kernel)
    gp.fit(x, y)
    pred = gp.predict(x_test)
    assert pred.mean.shape == pred.std.shape == (200, 3)
    gp_error = ((pred.mean - y_test) ** 2).mean(0)
    baseline_error = ((y.mean(0) - y_test) ** 2).mean(0)
    assert (gp_error < 0.1 * baseline_error).all()


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
@pytest.mark.parametrize("lengthscale_prior", [True, False])
def test_gp_kernel_and_prior_options(kernel: str, lengthscale_prior: bool) -> None:
    """Each kernel works with and without the lengthscale prior."""
    x, y = toy_data(20)
    gp = GPSurrogate(kernel=kernel, lengthscale_prior=lengthscale_prior)
    gp.fit(x, y)
    assert gp.predict(x).mean.shape == (20, 3)
    assert gp.model is not None
    for model in gp.model.models:
        expected = MaternKernel if kernel == "matern52" else RBFKernel
        assert isinstance(model.covar_module, expected)
        priors = [name for name, *_ in model.covar_module.named_priors()]
        assert bool(priors) == lengthscale_prior


def test_gp_std_is_small_on_data_and_large_far_away() -> None:
    """The GP is sure near its training points and unsure far from them."""
    x, y = toy_data(40)
    gp = GPSurrogate()
    gp.fit(x, y)
    near = gp.predict(x[:5]).std
    far = gp.predict(torch.full((5, 4), 5.0)).std
    assert (far > 10 * near).all()


def test_gp_update_adds_data_and_improves() -> None:
    """Update keeps the old data, adds the new, and lowers the test error."""
    x, y = toy_data(10)
    x_new, y_new = toy_data(50, seed=2)
    x_test, y_test = toy_data(200, seed=1)
    gp = GPSurrogate()
    gp.fit(x, y)
    before = ((gp(x_test) - y_test) ** 2).mean()
    gp.update(x_new, y_new)
    after = ((gp(x_test) - y_test) ** 2).mean()
    assert gp.train_x is not None and gp.train_x.shape == (60, 4)
    assert after < before


def test_gp_call_returns_the_mean_in_the_input_dtype() -> None:
    """gp(x) is predict(x).mean, with the dtype of x."""
    x, y = toy_data(20)
    gp = GPSurrogate()
    gp.fit(x, y)
    out = gp(x[:3])
    assert out.dtype == torch.float32
    assert torch.equal(out, gp.predict(x[:3]).mean)


@pytest.mark.parametrize("seed", range(5))
def test_gp_single_fit_does_not_get_stuck(seed: int) -> None:
    """One fit is enough: no output collapses to "everything is noise".

    Without BoTorch's lengthscale prior, a single fit sometimes explained one
    of these outputs entirely as noise and predicted only its mean.
    """
    x, y = toy_data(60, seed=10 + seed)
    x_test, y_test = toy_data(200, seed=1)
    gp = GPSurrogate()
    gp.fit(x, y)
    error = ((gp(x_test) - y_test) ** 2).mean(0)
    assert (error < 0.05 * ((y.mean(0) - y_test) ** 2).mean(0)).all()


def test_gp_must_be_fitted_first() -> None:
    """Predicting or updating before fit raises a clear error."""
    gp = GPSurrogate()
    x, y = toy_data(5)
    with pytest.raises(RuntimeError, match="fit"):
        gp.predict(x)
    with pytest.raises(RuntimeError, match="fit"):
        gp.update(x, y)


@pytest.mark.parametrize(
    "x, y",
    [
        (torch.zeros(5), torch.zeros(5, 3)),  # x not 2-D
        (torch.zeros(5, 4), torch.zeros(5, 2)),  # wrong number of targets
        (torch.zeros(5, 4), torch.zeros(4, 3)),  # different N
        (torch.zeros(1, 4), torch.zeros(1, 3)),  # a single point
        (torch.full((5, 4), float("nan")), torch.zeros(5, 3)),  # NaN
    ],
)
def test_gp_fit_rejects_bad_data(x: torch.Tensor, y: torch.Tensor) -> None:
    """Badly shaped or non-finite data raise ValueError."""
    with pytest.raises(ValueError):
        GPSurrogate().fit(x, y)


def test_gp_predict_rejects_wrong_feature_count() -> None:
    """Inputs with another number of features than the training data fail."""
    x, y = toy_data(10)
    gp = GPSurrogate()
    gp.fit(x, y)
    with pytest.raises(ValueError):
        gp.predict(torch.zeros(3, 5))
