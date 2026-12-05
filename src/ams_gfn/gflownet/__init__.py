"""GFlowNet components for AMS placement, built on the ``gflownet`` library.

- ``env.PlacementEnv``: the environment (states, actions, masks, parents).
- ``policy.PlacementPolicy``: the forward policy model.
- ``proxy.HPWLProxy`` / ``proxy.OsirisSurrogateProxy``: the reward side.

Hydra configs live in ``configs/gflownet/``; see ``docs/gflownet.md``.
"""
