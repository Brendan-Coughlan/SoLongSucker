from abc import ABC, abstractmethod
import numpy as np

class BaseAgent(ABC):
    def __init__(self, name: str, state_size: int, action_size: int):
        self.name = name
        self.state_size = state_size
        self.action_size = action_size

    @abstractmethod
    def act(self, observation: np.ndarray, action_mask: np.ndarray | None = None, explore: bool = True) -> int:
        pass