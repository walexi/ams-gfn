"""Interfaces for the end-of-trajectory evaluation: route, then score.

Issue #5: a complete placement is exported as JSON, routed by the OSIRIS router
(``schematic2layout``) into a routed layout, and the routed layout is scored by
the surrogate model (predicted PEX score). ``OsirisSurrogateProxy`` (in
``proxy.py``) wires these together; the concrete router and scorer are injected
so each can be developed and tested separately.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from torch import Tensor


class Router(Protocol):
    """Routes a placement into a routed layout."""

    def route(self, placement: dict[str, Any]) -> Any | None:
        """Return the routed layout, or ``None`` if the placement is unroutable.

        ``placement`` is ``PlacementEnv.to_placement_dict()`` or
        ``PlacementEnv.to_circuit_graph()``, depending on the proxy's ``export``.
        """
        ...


class LayoutScorer(Protocol):
    """Scores routed layouts, e.g. the surrogate GNN."""

    def score(self, layouts: Sequence[Any]) -> Tensor:
        """Return the predicted PEX values, shape ``(len(layouts), n_bands)``.

        One ``log10`` PEX value per frequency band (3 bands in OSIRIS), the same
        format as the dataset target ``y`` (``_pex_target`` in
        ``ams_gfn.data.datasets``). PEX is the RMSE between the pre- and
        post-layout frequency response (OSIRIS ``pex.py``): lower is better.
        """
        ...


class OsirisRouter:
    """Routes placements with the OSIRIS router, ``schematic2layout``.

    Todo:
      - Convert the placement into per-tile offsets from the baseline layout
        (tiles are the layout cells: 11 for the Miller OTA, including C0 and R0).
      - Run ``schematic2layout`` and LVS headless; parse the routed layout
        (via the Circuit <-> JSON converter from the data pipeline).
      - Return ``None`` when routing or LVS fails.
    """

    def __init__(
        self,
        schematic2layout: str = "schematic2layout",
        pdk_dir: str | None = None,
    ) -> None:
        """Store the path to ``schematic2layout`` and the PDK directory."""
        self.schematic2layout = schematic2layout
        self.pdk_dir = pdk_dir

    def route(self, placement: dict[str, Any]) -> Any | None:
        """Not implemented yet (see the class TODO)."""
        raise NotImplementedError("OSIRIS routing is not wired in yet.")
