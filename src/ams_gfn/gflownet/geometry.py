"""Grid geometry helpers shared by the environment and the proxies.

Grids are indexed ``[y, x]`` with shape ``(H, W)``. A component at ``(x, y)`` with
size ``(w, h)`` covers rows ``y..y+h-1`` and columns ``x..x+w-1``.

Example: a 4 x 6 grid (H=4, W=6) with component A at x=0, y=0, size w=2, h=1,
so A covers columns 0..1 of row 0::

    occupancy_grid(height=4, width=6, rects=[(0, 0, 2, 1)])

          x=0 1 2 3 4 5
    y=0     1 1 0 0 0 0
    y=1     0 0 0 0 0 0
    y=2     0 0 0 0 0 0
    y=3     0 0 0 0 0 0

The occupancy grid is a boolean (4, 6) array: True = occupied, False = free.
``fit_mask`` then gives where a 2x1 component can have its top-left corner
(True = fits). Column 5 is free but the component would stick out of the grid::

    occupancy (True = taken)      fit_mask(occ, w=2, h=1) (True = fits)
    1 1 0 0 0 0                   0 0 1 1 1 0
    0 0 0 0 0 0                   1 1 1 1 1 0
    0 0 0 0 0 0                   1 1 1 1 1 0
    0 0 0 0 0 0                   1 1 1 1 1 0
"""

from collections.abc import Iterable

import numpy as np


def occupancy_grid(
    height: int, width: int, rects: Iterable[tuple[int, int, int, int]]
) -> np.ndarray:
    """Boolean (H, W) grid with every ``(x, y, w, h)`` rectangle marked occupied."""
    occ = np.zeros((height, width), dtype=bool)
    for x, y, w, h in rects:
        occ[y : y + h, x : x + w] = True
    return occ


def fit_mask(occupancy: np.ndarray, w: int, h: int, spacing: int = 0) -> np.ndarray:
    """Where a ``w x h`` component can be placed, given the occupancy grid.

    Returns a boolean (H, W) grid: True at the top-left cells where the component
    fits, False elsewhere.

    The footprint must lie inside the grid, and the footprint grown by ``spacing``
    cells on every side must not touch an occupied cell. The halo may extend past
    the grid boundary and a component can sit against the edge of the grid.
    A gap is only needed between components.
    """
    # Height and width of the grid.
    H, W = occupancy.shape
    # Start with "the component fits nowhere" (all False); valid positions are
    # set to True at the end.
    mask = np.zeros((H, W), dtype=bool)

    # A component bigger than the grid fits nowhere.
    if w > W or h > H:
        return mask

    d = spacing
    # Add a border of d free cells around the grid, so a component's halo can
    # stick out past the edge. Convert True/False to 1/0 so cells can be summed.
    padded = np.pad(occupancy, d).astype(np.int32)

    # Summed-area table: ii[r, c] = number of occupied cells in the block
    # padded[0:r, 0:c]. The extra first row and column of zeros stand for
    # "empty block", so the formula below also works at the top and left edges.
    ii = np.zeros((H + 2 * d + 1, W + 2 * d + 1), dtype=np.int32)
    ii[1:, 1:] = padded.cumsum(0).cumsum(1)

    # Size of the area to check: the component plus its halo on every side.
    hh, ww = h + 2 * d, w + 2 * d

    # Occupied cells under the component (plus halo) for every top-left position
    # at once: big block - block above - block to the left + top-left block
    # (added back because it was subtracted twice).
    counts = ii[hh:, ww:] - ii[:-hh, ww:] - ii[hh:, :-ww] + ii[:-hh, :-ww]

    # The component fits where no occupied cell is in the way (count == 0). Only
    # positions that keep the whole component inside the grid are written; the
    # others stay False.
    mask[: H - h + 1, : W - w + 1] = counts == 0
    return mask
