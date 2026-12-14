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

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.models.utils.gpytorch_modules import (
    get_covar_module_with_dim_scaled_prior,
)
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, RBFKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor, nn

from ams_gfn.models.base import SurrogatePrediction

# Smallest lengthscale allowed, on inputs scaled to [0, 1]; BoTorch's value.
MIN_LENGTHSCALE = 2.5e-2


class GPSurrogate(nn.Module):
    """Exact GP, one independent output per PEX band.

    In practice 3 independent GPs (BoTorch ``ModelListGP``), one per band, all
    taking the same input. Each is BoTorch's default ``SingleTaskGP``: constant
    mean, RBF (or Matérn 5/2) kernel with one lengthscale per input, and a
    lengthscale prior that grows with the number of inputs ( meaning the more
    inputs there are, the longer the lengthscales should be a priori.)
    (Hvarfner et al., 2024).

    The prior suits our case, ~22 inputs and ~100 layouts, and keeps the fit
    out of bad local optima, so one fit is enough. It can be turned off
    (``lengthscale_prior=False``) to compare; everything else stays the same.

    Inputs are scaled to [0, 1] and targets standardised inside the model;
    predictions come back in the original units.

    Fitting maximises the marginal likelihood on all the
    training data at once, so the training script calls
    ``fit`` instead of the training loop.

    Follows ``base.ProbabilisticSurrogate``. It is an ``nn.Module``, so
    ``gp(x)`` returns the predicted mean like any model (e.g. for the trainer's
    validation and test metrics); ``predict`` also gives the std.

    Args:
        n_targets: Number of outputs (3 PEX bands).
        kernel: ``"rbf"`` (BoTorch's default) or ``"matern52"``.
        lengthscale_prior: Use BoTorch's dimension-scaled lengthscale prior.
            Without it, the lengthscales are fitted by maximum likelihood
            alone, which can get stuck explaining the data as noise.
    """

    def __init__(
        self,
        n_targets: int = 3,
        kernel: str = "rbf",
        lengthscale_prior: bool = True,
    ) -> None:
        """Store the settings; the model is built in ``fit``."""
        super().__init__()
        if kernel not in ("rbf", "matern52"):
            raise ValueError(f"Unknown kernel {kernel!r}.")
        self.lengthscale_prior = lengthscale_prior
        self.n_targets = n_targets
        self.kernel = kernel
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

    def _fit_one(self, x: Tensor, y: Tensor) -> SingleTaskGP:
        """Build and fit one GP for one target column ``y`` ``(N, 1)``."""
        d = x.shape[1]
        covar_module: MaternKernel | RBFKernel
        if self.lengthscale_prior:
            # Lengthscale prior grows with the number of inputs
            # (Hvarfner et al., 2024).
            covar_module = get_covar_module_with_dim_scaled_prior(
                ard_num_dims=d, use_rbf_kernel=self.kernel == "rbf"
            )
        else:
            # Same kernel and minimum lengthscale as BoTorch's, without prior.
            # Without the prior, the minimum is needed for numerical stability.
            min_lengthscale = GreaterThan(MIN_LENGTHSCALE)
            if self.kernel == "rbf":
                covar_module = RBFKernel(
                    ard_num_dims=d, lengthscale_constraint=min_lengthscale
                )
            else:
                covar_module = MaternKernel(
                    nu=2.5, ard_num_dims=d, lengthscale_constraint=min_lengthscale
                )

        model = SingleTaskGP(
            x,
            y,
            covar_module=covar_module,
            input_transform=Normalize(d=x.shape[1]),
            outcome_transform=Standardize(m=1),
        )
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        model.eval()
        return model
