"""Shared test setup for the GFlowNet tests.

pytest loads this file automatically before the tests in this folder, so every
test can use the ``make_env`` fixture without importing it.

It defines a small toy circuit (8 transistors of 3 x 2 cells, 5 signal nets)
and ``make_env``, which builds a ``PlacementEnv`` for it on a 10 x 10 grid.
Tests change any setting by passing it, e.g. ``make_env(spacing=1)``.

The whole folder is skipped if the ``gflownet`` library is not installed.
"""

from typing import Any

import pytest

# Skip these tests (instead of failing) when the gflownet library is missing.
pytest.importorskip("gflownet")

from ams_gfn.gflownet.env import PlacementEnv

# Toy Miller OTA: M1..M8 as 3x2-cell components, signal nets as component indices.
COMPONENTS = [{"name": f"M{i}", "width": 3, "height": 2} for i in range(1, 9)]
# Same nets as configs/gflownet/env/ams_placement.yaml: tail (M1, M2, M5),
# mirror (M1, M3, M4), first-stage out (M2, M4, M6), output (M6, M7),
# bias (M5, M7, M8).
NETS = [(0, 1, 4), (0, 2, 3), (1, 3, 5), (5, 6), (4, 6, 7)]


@pytest.fixture
def make_env():
    """Return a function that builds the toy env; keyword args override defaults."""

    def _make(**kwargs) -> PlacementEnv:
        params: dict[str, Any] = {
            "components": COMPONENTS,
            "nets": NETS,
            "height": 10,
            "width": 10,
            # Most tests reason about the netlist order;
            # test_order_and_partners.py covers the connectivity order.
            "order": "given",
        }
        params.update(kwargs)
        return PlacementEnv(**params)

    return _make
