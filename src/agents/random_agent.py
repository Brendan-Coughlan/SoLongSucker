import numpy as np

from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, name: str, state_size: int, action_size: int, seed: int | None = None):
        super().__init__(name, state_size, action_size)

        self.rng = np.random.default_rng(seed)

    def act(self, observation, action_mask=None, explore=True):
        if action_mask is None:
            return int(self.rng.integers(self.action_size))

        if action_mask.shape != (self.action_size,):
            raise ValueError("Invalid action mask shape.")

        valid_actions = np.flatnonzero(action_mask)

        if len(valid_actions) == 0:
            raise ValueError("No valid actions available.")

        return int(self.rng.choice(valid_actions))