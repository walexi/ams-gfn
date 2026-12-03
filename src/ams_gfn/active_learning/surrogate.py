"""Interface shared by the surrogates used in active learning.

A surrogate predicts the PEX target of a layout and how unsure it is. The GNN
(issue #1) and the GP (issue #15) both follow ``ProbabilisticSurrogate``, so the
trainer (issue #2) and the active learning loop can use either one.

Targets use the dataset format (``_pex_target`` in ``ams_gfn.data.datasets``):
one ``log10`` PEX value per frequency band, shape ``(N, 3)``.
"""

from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor

# OSIRIS moves are in nm and features are in µm so they are of order 1.
NM_PER_UM = 1000.0


class SurrogatePrediction(NamedTuple):
    """Predictive mean and standard deviation, each of shape ``(N, n_targets)``."""

    mean: Tensor
    std: Tensor


@runtime_checkable
class ProbabilisticSurrogate(Protocol):
    """A model that is fitted on labelled layouts and predicts with uncertainty.

    ``x`` is a float tensor of shape ``(N, D)`` (one feature vector per layout)
    and ``y`` has shape ``(N, n_targets)``.
    """

    def fit(self, x: Tensor, y: Tensor) -> None:
        """Fit on the full training set (replaces any previous data)."""
        ...

    def update(self, x_new: Tensor, y_new: Tensor) -> None:
        """Add newly labelled layouts (active learning) and refit."""
        ...

    def predict(self, x: Tensor) -> SurrogatePrediction:
        """Predict the mean and standard deviation of each target."""
        ...


def moves_to_features(moves: np.ndarray | None, n_tiles: int) -> Tensor:
    """Turn one OSIRIS ``moves.npy`` array into a GP input vector.

    Args:
        moves: ``(n_tiles, 2)`` array of per-tile ``dx, dy`` offsets in nm from
            the baseline layout, or ``None`` for the baseline itself
            (``variant_0``, where nothing moved).
        n_tiles: Number of tiles of the circuit (e.g. 11 for the Miller OTA).

    Returns:
        A float tensor of shape ``(2 * n_tiles,)``: ``[dx_0, dy_0, dx_1, ...]``
        in µm.

    Raises:
        ValueError: If ``moves`` does not have shape ``(n_tiles, 2)``.
    """
    if moves is None:
        return torch.zeros(2 * n_tiles)
    arr = np.asarray(moves, dtype=np.float64)
    if arr.shape != (n_tiles, 2):
        raise ValueError(f"Expected moves of shape ({n_tiles}, 2), got {arr.shape}")
    return torch.tensor(arr.reshape(-1) / NM_PER_UM, dtype=torch.float)
