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

The GP itself will be implemented with BoTorch / GPyTorch.
"""

from torch import Tensor, nn

from ams_gfn.models.base import SurrogatePrediction


class GPSurrogate(nn.Module):
    """Exact GP, one independent output per PEX band.

    In practice 3 independent GPs (e.g. BoTorch ``ModelListGP``), one per band,
    all taking the same input. Fitting maximises the marginal likelihood on all
    the training data at once (no mini-batches), so the training script calls
    ``fit`` instead of the training loop.

    Follows ``base.ProbabilisticSurrogate``. It is an ``nn.Module``, so
    ``gp(x)`` returns the predicted mean like any model (e.g. for the trainer's
    validation and test metrics); ``predict`` also gives the std.

    Args:
        n_targets: Number of outputs (3 PEX bands).
        kernel: ``"matern52"`` or ``"rbf"``, with one lengthscale per input.
        n_restarts: Random restarts of the hyperparameter fit (best one kept).
    """

    def __init__(
        self, n_targets: int = 3, kernel: str = "matern52", n_restarts: int = 1
    ) -> None:
        """Store the settings; the model is built in ``fit``."""
        super().__init__()
        if kernel not in ("matern52", "rbf"):
            raise ValueError(f"Unknown kernel {kernel!r}.")
        self.n_targets = n_targets
        self.kernel = kernel
        self.n_restarts = n_restarts
        self.train_x: Tensor | None = None
        self.train_y: Tensor | None = None

    def fit(self, x: Tensor, y: Tensor) -> None:
        """Fit on ``x`` ``(N, D)`` and ``y`` ``(N, n_targets)``."""
        raise NotImplementedError

    def update(self, x_new: Tensor, y_new: Tensor) -> None:
        """Append newly labelled layouts to the training data and refit."""
        raise NotImplementedError

    def predict(self, x: Tensor) -> SurrogatePrediction:
        """Return the predictive mean and std, each ``(len(x), n_targets)``."""
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Predicted mean ``(len(x), n_targets)``, so ``gp(x)`` works like a model."""
        return self.predict(x).mean
