"""Proxies (the reward side) for ``PlacementEnv``.

In the library a proxy returns a value per terminal state, and the configured
``reward_function`` turns it into a reward. Both proxies here return an
*energy* (lower is better), so use ``reward_function: exponential`` with a
negative ``beta``: R = alpha * exp(beta * energy).
"""

from typing import Any

import torch
from gflownet.proxy.base import Proxy
from torch import Tensor

from ams_gfn.gflownet.routing import LayoutScorer, Router


class HPWLProxy(Proxy):
    """Baseline energy: mean normalised half-perimeter wirelength.

    Each net's HPWL is measured between the centres of its placed components and
    divided by (W + H). Incomplete placements (dead ends) add
    ``unplaced_penalty`` per unplaced component, so they get a low reward.
    """

    def __init__(self, unplaced_penalty: float = 1.0, **kwargs: Any) -> None:
        """``unplaced_penalty``: energy added per unplaced component."""
        super().__init__(**kwargs)
        self.unplaced_penalty = unplaced_penalty

    def setup(self, env: Any = None) -> None:
        """Read the nets, grid size and footprints from the env."""
        if env is None:
            return
        self.nets = [list(net.components) for net in env.circuit.nets]
        self.norm = float(env.width + env.height)
        # (N, No, 2) footprint (w, h) per component and orientation.
        self.footprints = torch.tensor(
            [
                [env.footprint(d, o) for o in range(env.n_orientations)]
                for d in range(env.n_components)
            ],
            dtype=self.float,
            device=self.device,
        )

    def __call__(self, states: Tensor) -> Tensor:
        """``states``: ``(B, N, 3)`` from ``PlacementEnv.states2proxy``."""
        placed = states[..., 0] >= 0  # (B, N)
        o = states[..., 2].clamp(min=0).long()
        n_idx = torch.arange(states.shape[1], device=states.device)
        wh = self.footprints[n_idx[None], o]  # (B, N, 2)
        centres = states[..., :2] + wh / 2

        hpwl = torch.zeros(states.shape[0], dtype=self.float, device=states.device)
        counted = torch.zeros_like(hpwl)
        for net in self.nets:
            c = centres[:, net]  # (B, k, 2)
            m = placed[:, net]  # (B, k)
            hi = c.masked_fill(~m[..., None], float("-inf")).amax(1)
            lo = c.masked_fill(~m[..., None], float("inf")).amin(1)
            ok = m.sum(1) >= 2
            span = (hi - lo).sum(-1) / self.norm
            hpwl = hpwl + torch.where(ok, span, torch.zeros_like(span))
            counted = counted + ok.to(self.float)
        energy = hpwl / counted.clamp(min=1.0)
        return energy + self.unplaced_penalty * (~placed).sum(1).to(self.float)


class OsirisSurrogateProxy(Proxy):
    """Route each complete placement, then score it with the surrogate (issue #5).

    Energy = the mean over frequency bands of the surrogate's predicted
    ``log(1 + PEX)`` values (lower is better). In OSIRIS, PEX values are between
    about 1e-10 and 1, so the energy is between 0 and about 0.7.
    Incomplete placements (dead ends) and unroutable ones get
    ``unroutable_energy``.

    Use ``reward_function: exponential`` with a negative ``beta``. Training uses
    the log-reward ``log(alpha) + beta * energy`` and is safe for any ``beta``,
    but plain rewards ``exp(beta * energy)`` overflow in float32 once
    ``beta * energy`` passes ~88 (e.g. ``beta = -10`` with energy -10), so keep
    ``beta`` around -1 to -5.

    Args:
        router: Has ``route(placement_json) -> routed layout | None``
            (see ``routing.Router``); e.g. ``routing.OsirisRouter``.
        scorer: Has ``score(layouts) -> (B, n_bands)`` ``log(1 + PEX)`` values (see
            ``routing.LayoutScorer``); e.g. the surrogate of issue #1.
        export: What is sent to the router: ``"placement"`` for
            ``env.to_placement_dict()`` or ``"circuit_graph"`` for
            ``env.to_circuit_graph()`` (the two options in issue #5).
        unroutable_energy: Energy for dead ends and unroutable placements.
            Should be worse (higher) than any realistic energy, i.e. above 0.
    """

    def __init__(
        self,
        router: Router,
        scorer: LayoutScorer,
        export: str = "placement",
        unroutable_energy: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """Store the router, the scorer and the export format."""
        super().__init__(**kwargs)
        if export not in ("placement", "circuit_graph"):
            raise ValueError(f"Unknown export {export!r}.")
        self.router = router
        self.scorer = scorer
        self.export = export
        self.unroutable_energy = unroutable_energy

    def setup(self, env: Any = None) -> None:
        """Keep the env, used to export placements to JSON."""
        if env is not None:
            self.env = env

    def __call__(self, states: Tensor) -> Tensor:
        """``states``: ``(B, N, 3)`` from ``PlacementEnv.states2proxy``."""
        energy = torch.full(
            (states.shape[0],),
            float(self.unroutable_energy),
            dtype=self.float,
            device=self.device,
        )
        routed_idx, routed = [], []
        for b, row in enumerate(states.reshape(states.shape[0], -1).tolist()):
            placements = self.env.decode_placements(row)
            if any(p is None for p in placements):
                continue  # dead end: not a complete placement
            if self.export == "placement":
                payload = self.env.to_placement_dict(placements=placements)
            else:
                payload = self.env.to_circuit_graph(placements=placements)
            layout = self.router.route(payload)
            if layout is not None:
                routed_idx.append(b)
                routed.append(layout)
        if routed:
            # (B, n_bands) log(1 + PEX) per band -> one energy per layout.
            log_pex = self.scorer.score(routed)
            energy[torch.tensor(routed_idx, device=self.device)] = log_pex.mean(
                dim=-1
            ).to(device=self.device, dtype=self.float)
        return energy
