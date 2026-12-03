"""Gaussian process surrogate for active learning (issue #15).

API for Ola

The GP itself will be implemented with BoTorch / GPyTorch.

Design:

- One GP per circuit instance (e.g. ``miller_ota_645``): within an instance only
  the placement changes, and the GFlowNet places one fixed circuit.

- Input: the per-tile moves from the baseline layout, in µm
  (``surrogate.moves_to_features``), ``D = 2 * n_tiles``.


- Target: the ``log10`` PEX per band, (3 values), ``(N, 3)``, as in the dataset.

- for one instance, the gp training data has about 100 OSIRIS variants per instance plus the layouts added by active
  learning, dataset is relatively small so using an exact GP is fine.
"""

from collections.abc import Sequence
from typing import Any

from torch import Tensor

from ams_gfn.active_learning.surrogate import SurrogatePrediction


class GPSurrogate:
    """Exact GP, one independent output per PEX band.

    In practice 3 independent GPs (e.g. BoTorch ``ModelListGP``), one per band,
    all taking the same input. ``predict`` returns the 3 bands, ``(N, 3)``; they
    are averaged into one energy later using ``OsirisSurrogateProxy``.

    Follows ``surrogate.ProbabilisticSurrogate``. Fitting maximises the marginal
    likelihood on all the training data.

    Args:
        n_targets: Number of outputs (3 PEX bands).
        kernel: ``"matern52"`` or ``"rbf"``, with one lengthscale per input.
        n_restarts: Random restarts of the hyperparameter fit (best one kept).
    """

    def __init__(
        self, n_targets: int = 3, kernel: str = "matern52", n_restarts: int = 1
    ) -> None:
        """Store the settings; the model is built in ``fit``."""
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

    def score(self, layouts: Sequence[Any]) -> Tensor:
        """``LayoutScorer`` for ``OsirisSurrogateProxy``: predicted mean ``(B, 3)``.

        ``layouts`` must already be feature vectors (``moves_to_features``).
        """
        raise NotImplementedError
