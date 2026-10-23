"""An agent that plays uniformly random legal actions."""
import numpy as np  # Array maths for masks and actions

from agents.base import Agent  # The abstract base class every agent inherits from


class RandomAgent(Agent):
    """Picks a random legal option for each component of each cell's action."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)  # Seeded RNG so the agent's choices are reproducible

    def act(self, obs, mask):
        """See Agent.act for input/output shapes. obs is unused by this agent."""
        num_cells = mask.shape[0]  # Here: 16*16 = 256
        action = np.zeros((num_cells, 7), dtype=np.int32)  # Default every component to 0 (NOOP / first option)
        for c in range(num_cells):  # Loop over each map cell
            # Split this cell's 78-long mask into its 7 component masks and handle each one
            for k, component_mask in enumerate(self.split_mask(mask[c])):
                valid = np.flatnonzero(component_mask)  # Indices of the legal options for this component
                if len(valid):  # Only choose if something is legal; otherwise leave the 0 default
                    action[c, k] = self.rng.choice(valid)  # Uniformly pick one of the legal options
        return action.reshape(-1)  # Flatten to (256*7 = 1792,)
