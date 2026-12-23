"""ChipDesign environment for GFlowNet training."""

from typing import Optional, Tuple, cast

import torch
from gfn.actions import Actions
from gfn.env import DiscreteEnv, DiscreteStates
from torch_geometric.data import Batch

from ams_gfn.gflownet.states import ChipDesignStates


class ChipDesign(DiscreteEnv):
    """Chip design environment for GFlowNet training."""

    def __init__(self, scorer, **hparams):
        """Store the scorer and reward scaling parameters."""
        # self.device = device
        self.scorer = scorer
        self.reward_beta = hparams.get("reward_beta", 1.0)

    def make_states_class(self) -> type[ChipDesignStates]:
        """Creates the ChipDesignStates class."""
        env = self

        class BaseChipDesignStates(ChipDesignStates):
            state_shape = env.state_shape
            s0 = env.s0
            sf = env.sf
            n_actions = env.n_actions

        return BaseChipDesignStates

    def close(self) -> None:
        """Closes the PlacementCost subprocess to free resources."""
        if hasattr(self, "plc") and self.plc is not None:
            self.plc.close()

    def __del__(self) -> None:
        """Release environment resources."""
        self.close()

    def update_masks(self, states: ChipDesignStates) -> None:
        """Updates the forward and backward masks of the states."""
        batch_shape = states.batch_shape
        n = states.tensor.shape[:-1].numel()  # flat batch size

        if n == 0:
            states.forward_masks = torch.zeros(
                *batch_shape, self.n_actions, dtype=torch.bool, device=self.device
            )
            states.backward_masks = torch.zeros(
                *batch_shape, self.n_actions - 1, dtype=torch.bool, device=self.device
            )
            return

        flat_tensor = states.tensor.reshape(n, -1)
        flat_node_idx = states.current_node_idx.reshape(n)
        flat_is_sink = states.is_sink_state.reshape(n)

        fwd = torch.zeros(n, self.n_actions, dtype=torch.bool, device=self.device)
        bwd = torch.zeros(n, self.n_actions - 1, dtype=torch.bool, device=self.device)

        for i in range(n):
            if flat_is_sink[i]:
                continue

            state_tensor = flat_tensor[i]
            current_node_idx = flat_node_idx[i].item()

            if current_node_idx >= self.n_macros:  # All macros placed
                fwd[i, -1] = True  # Only exit is possible
            else:
                self._apply_state_to_plc(state_tensor)
                node_to_place = self._hard_macro_indices[int(current_node_idx)]
                mask = self.plc.get_node_mask(node_to_place)
                mask = torch.tensor(mask, dtype=torch.bool, device=self.device)
                fwd[i, : self.n_grid_cells] = mask

            if current_node_idx > 0:
                last_placed_loc = state_tensor[int(current_node_idx - 1)].item()
                assert last_placed_loc >= 0, "Last placed location should be >= 0"
                bwd[i, int(last_placed_loc)] = True

        states.forward_masks = fwd.reshape(*batch_shape, self.n_actions)
        states.backward_masks = bwd.reshape(*batch_shape, self.n_actions - 1)

    def reset(
        self,
        batch_shape: int | Tuple[int, ...],
        random: bool = False,
        sink: bool = False,
        seed: Optional[int] = None,
        conditions: Optional[torch.Tensor] = None,
    ) -> ChipDesignStates:
        """Resets the environment and computes initial masks."""
        states = super().reset(batch_shape, random, sink, seed, conditions=conditions)
        states = cast(ChipDesignStates, states)
        self.update_masks(states)
        return states

    def _step(self, states: DiscreteStates, actions: Actions) -> ChipDesignStates:
        """Wraps parent _step and updates masks."""
        new_states = super()._step(states, actions)
        new_states = cast(ChipDesignStates, new_states)
        self.update_masks(new_states)
        return new_states

    def _backward_step(
        self, states: DiscreteStates, actions: Actions
    ) -> ChipDesignStates:
        """Wraps parent _backward_step and updates masks."""
        new_states = super()._backward_step(states, actions)
        new_states = cast(ChipDesignStates, new_states)
        self.update_masks(new_states)
        return new_states

    def step(self, states: ChipDesignStates, actions: Actions) -> ChipDesignStates:
        """Performs a forward step in the environment."""
        batch_shape = states.batch_shape
        n = states.tensor.shape[:-1].numel()

        if n == 0:
            return self.States(
                tensor=states.tensor.clone(),
                current_node_idx=states.current_node_idx.clone(),
            )

        flat_tensor = states.tensor.reshape(n, self.n_macros).clone()
        flat_node_idx = states.current_node_idx.reshape(n).clone()
        flat_actions = actions.tensor.reshape(n, actions.tensor.shape[-1])
        flat_is_exit = actions.is_exit.reshape(n)

        non_exit = ~flat_is_exit
        if torch.any(non_exit):
            rows = torch.arange(n, device=self.device)[non_exit]
            cols = flat_node_idx[non_exit]
            flat_tensor[rows, cols] = flat_actions[non_exit].squeeze(-1)

        if torch.any(flat_is_exit):
            flat_tensor[flat_is_exit] = self.sf

        flat_node_idx[non_exit] += 1

        return self.States(
            tensor=flat_tensor.reshape(*batch_shape, self.n_macros),
            current_node_idx=flat_node_idx.reshape(*batch_shape),
        )

    def backward_step(
        self, states: ChipDesignStates, actions: Actions
    ) -> ChipDesignStates:
        """Performs a backward step in the environment."""
        batch_shape = states.batch_shape
        n = states.tensor.shape[:-1].numel()

        flat_tensor = states.tensor.reshape(n, self.n_macros).clone()
        flat_node_idx = states.current_node_idx.reshape(n)

        rows = torch.arange(n, device=self.device)
        cols = flat_node_idx - 1
        flat_tensor[rows, cols] = -1

        new_node_idx = flat_node_idx - 1
        return self.States(
            tensor=flat_tensor.reshape(*batch_shape, self.n_macros),
            current_node_idx=new_node_idx.reshape(*batch_shape),
        )

    @torch.no_grad()
    def log_reward(self, final_states: DiscreteStates) -> torch.Tensor:
        """Computes the log reward for a batch of final states.

        Args:
            final_states (DiscreteStates): Final placements and conditions.

        Returns:
            torch.Tensor: A tensor of log rewards for each state in the batch.
        """
        batch_size = final_states.tensor.shape[0]
        placements = final_states.tensor[:, :-2].view(batch_size, self.max_devices, 3)
        graphs = final_states.conditions.graphs

        surrogate_inputs = []
        for b in range(batch_size):
            g = graphs[b].clone()
            num_devs = g["component"].num_nodes

            g = self._augment_graph_with_placement(g, placements[b, :num_devs].float())
            routed_graph = self._route_graph(g)
            # (Optional) Recompute spatial k-NN edges if your surrogate uses them
            surrogate_inputs.append(routed_graph)

        surrogate_batch = Batch.from_data_list(surrogate_inputs).to(final_states.device)

        # Predict circuit quality / parasitic cost (shape: (B,))
        pred_cost = self.surrogate_model(surrogate_batch).squeeze(-1)

        # Convert cost to log-reward: log R(x) = -beta * cost (or +beta * quality)
        # Clamp to avoid extreme numerical values in Trajectory Balance loss
        log_r = (-self.reward_beta * pred_cost).clamp(min=-20.0, max=0.0)
        return log_r

    def _augment_graph_with_placement(self, g, arg1): ...

    def _route_graph(self, g): ...
