"""Gaussian process surrogate for active learning (issue #15).

Role: the GP is the active learning judge. The GFlowNet samples placements,
the GP predicts their PEX with an uncertainty (``std``), the most uncertain /
promising ones go to the real simulation, and their true PEX values are added
with ``update``. The GP is only ever fitted on true PEX values (from
simulation): the OSIRIS variants and the simulated active learning picks.

Design:

- One GP per circuit instance (e.g. ``miller_ota_645``): its inputs only mean
  something for one fixed circuit.
- Input: the per-tile moves from the baseline layout, in µm
  (``base.moves_to_features``), ``D = 2 * n_tiles``. The router is deterministic
  given a placement, so the PEX after routing is a function of the moves.
- Target: the PEX per band, as in the dataset ``y``, shape ``(N, 3)``.
- Training data, for one instance: its ~100 OSIRIS variants, plus the layouts
  added by active learning. The dataset is small, so an exact GP is fine.
"""

import copy
import math

import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor, nn

from ams_gfn.models.base import SurrogatePrediction

# Hyperparameter bounds. Inputs are scaled to [0, 1] and targets standardised,
# so the same bounds suit every circuit.
LENGTHSCALE_BOUNDS = (0.005, 20.0)
NOISE_BOUNDS = (1e-6, 1.0)


class GPSurrogate(nn.Module):
    """Exact GP, one independent output per PEX band.

    In practice 3 independent GPs (BoTorch ``ModelListGP``), one per band, all
    taking the same input. Each has a constant mean and a scaled Matérn 5/2 (or
    RBF) kernel with one lengthscale per input. Inputs are scaled to [0, 1] and
    targets standardised inside the model; predictions come back in the
    original units. Fitting maximises the marginal likelihood on all the
    training data at once (no mini-batches), so the training script calls
    ``fit`` instead of the training loop.

    Follows ``base.ProbabilisticSurrogate``. It is an ``nn.Module``, so
    ``gp(x)`` returns the predicted mean like any model (e.g. for the trainer's
    validation and test metrics); ``predict`` also gives the std.

    Args:
        n_targets: Number of outputs (3 PEX bands).
        kernel: ``"matern52"`` or ``"rbf"``, with one lengthscale per input.
        n_restarts: Fits per output, from random hyperparameters after the
            first; the one with the highest marginal likelihood is kept.
    """

    def __init__(
        self, n_targets: int = 3, kernel: str = "matern52", n_restarts: int = 5
    ) -> None:
        """Store the settings; the model is built in ``fit``."""
        super().__init__()
        if kernel not in ("matern52", "rbf"):
            raise ValueError(f"Unknown kernel {kernel!r}.")
        if n_restarts < 1:
            raise ValueError("n_restarts must be at least 1.")
        self.n_targets = n_targets
        self.kernel = kernel
        self.n_restarts = n_restarts
        self.train_x: Tensor | None = None
        self.train_y: Tensor | None = None
        self.model: ModelListGP | None = None

    def fit(self, x: Tensor, y: Tensor) -> None:
        """Fit on ``x`` ``(N, D)`` and ``y`` ``(N, n_targets)``.

        Replaces any previous training data.

        Raises:
            ValueError: If the shapes do not match, there are fewer than 2
                points, or the data contains NaN / inf.
        """
        x, y = self._check(x, y)
        self.train_x, self.train_y = x, y
        models = [self._fit_one(x, y[:, k : k + 1]) for k in range(self.n_targets)]
        self.model = ModelListGP(*models)
        self.model.eval()

    def update(self, x_new: Tensor, y_new: Tensor) -> None:
        """Append newly labelled layouts to the training data and refit.

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if self.train_x is None or self.train_y is None:
            raise RuntimeError("Call fit before update.")
        x_new, y_new = self._check(x_new, y_new, min_points=1)
        if x_new.shape[1] != self.train_x.shape[1]:
            raise ValueError(
                f"x_new has {x_new.shape[1]} features, the GP was fitted on "
                f"{self.train_x.shape[1]}."
            )
        self.fit(torch.cat([self.train_x, x_new]), torch.cat([self.train_y, y_new]))

    def predict(self, x: Tensor) -> SurrogatePrediction:
        """Return the predictive mean and std, each ``(len(x), n_targets)``.

        The std is the GP's uncertainty about the true PEX (observation noise
        excluded), which is what active learning ranks layouts by. Results have
        the dtype of ``x``.

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if self.model is None or self.train_x is None:
            raise RuntimeError("Call fit before predict.")
        if x.dim() != 2 or x.shape[1] != self.train_x.shape[1]:
            raise ValueError(
                f"Expected x of shape (N, {self.train_x.shape[1]}), "
                f"got {tuple(x.shape)}."
            )
        with torch.no_grad():
            posterior = self.model.posterior(x.to(torch.float64))
            mean = posterior.mean
            std = posterior.variance.clamp_min(0.0).sqrt()
        return SurrogatePrediction(mean.to(x.dtype), std.to(x.dtype))

    def forward(self, x: Tensor) -> Tensor:
        """Predicted mean ``(len(x), n_targets)``, so ``gp(x)`` works like a model."""
        return self.predict(x).mean

    def _check(
        self, x: Tensor, y: Tensor, min_points: int = 2
    ) -> tuple[Tensor, Tensor]:
        """Validate shapes and values; return float64 copies."""
        if x.dim() != 2:
            raise ValueError(f"x must have shape (N, D), got {tuple(x.shape)}.")
        if y.dim() != 2 or y.shape != (x.shape[0], self.n_targets):
            raise ValueError(
                f"y must have shape ({x.shape[0]}, {self.n_targets}), "
                f"got {tuple(y.shape)}."
            )
        if x.shape[0] < min_points:
            raise ValueError(f"Need at least {min_points} points, got {x.shape[0]}.")
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("x and y must not contain NaN or inf.")
        return x.detach().to(torch.float64), y.detach().to(torch.float64)

    def _build(self, x: Tensor, y: Tensor) -> SingleTaskGP:
        """One GP for one target column ``y`` ``(N, 1)``."""
        d = x.shape[1]
        lengthscale = Interval(*LENGTHSCALE_BOUNDS)
        base: MaternKernel | RBFKernel
        if self.kernel == "matern52":
            base = MaternKernel(
                nu=2.5, ard_num_dims=d, lengthscale_constraint=lengthscale
            )
        else:
            base = RBFKernel(ard_num_dims=d, lengthscale_constraint=lengthscale)
        return SingleTaskGP(
            x,
            y,
            covar_module=ScaleKernel(base),
            likelihood=GaussianLikelihood(noise_constraint=Interval(*NOISE_BOUNDS)),
            input_transform=Normalize(d=d),
            outcome_transform=Standardize(m=1),
        )

    def _fit_one(self, x: Tensor, y: Tensor) -> SingleTaskGP:
        """Fit one GP, keeping the best of ``n_restarts`` fits."""
        model = self._build(x, y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        initial = copy.deepcopy(model.state_dict())
        best_value, best_state = -math.inf, None
        for restart in range(self.n_restarts):
            model.load_state_dict(initial)
            if restart > 0:
                _randomize(model)
            try:
                fit_gpytorch_mll(mll)
            except ModelFittingError:
                continue
            value = _mll_value(mll)
            if value > best_value:
                best_value, best_state = value, copy.deepcopy(model.state_dict())
        if best_state is None:
            raise RuntimeError("GP fitting failed for every restart.")
        model.load_state_dict(best_state)
        model.eval()
        return model


def _mll_value(mll: ExactMarginalLogLikelihood) -> float:
    """Marginal log likelihood of the training data under the current fit."""
    model = mll.model
    model.train()
    with torch.no_grad():
        output = model(*model.train_inputs)
        value = float(mll(output, model.train_targets).sum())
    model.eval()
    return value


def _randomize(model: SingleTaskGP) -> None:
    """Draw a random starting point for the hyperparameters (multi-start fit)."""
    with torch.no_grad():
        kernel = model.covar_module
        shape = kernel.base_kernel.lengthscale.shape
        kernel.base_kernel.lengthscale = torch.empty(shape).uniform_(0.05, 2.0)
        kernel.outputscale = torch.empty(()).uniform_(0.1, 2.0)
        model.likelihood.noise = torch.empty(1).uniform_(1e-4, 0.1)
