from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool
    truncated: bool
    next_action_mask: np.ndarray


@dataclass
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminateds: np.ndarray
    truncateds: np.ndarray
    next_action_masks: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity=None, seed=None):
        if capacity is not None and capacity <= 0:
            raise ValueError("Capacity must be a positive integer.")

        self.capacity = capacity
        self.memory = []
        self.position = 0
        self.rng = np.random.default_rng(seed)


    def __len__(self):
        return len(self.memory)


    def add(self, state, action, reward, next_state, terminated, truncated, next_action_mask):
        transition = Transition(
            state=np.array(state, copy=True, dtype=np.float32),
            action=int(action),
            reward=float(reward),
            next_state=np.array(next_state, copy=True, dtype=np.float32),
            terminated=bool(terminated),
            truncated=bool(truncated),
            next_action_mask=np.array(next_action_mask, copy=True, dtype=bool)
        )

        if self.capacity is None:
            self.memory.append(transition)
            return

        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory[self.position] = transition

        self.position = (self.position + 1) % self.capacity


    def sample(self, batch_size):
        if not 0 < batch_size <= len(self.memory):
            raise ValueError("Batch size must be a positive integer and less than or equal to the number of elements in the buffer.")

        indices = self.rng.choice(len(self.memory), size=batch_size, replace=False)

        transitions = [self.memory[i] for i in indices]

        return ReplayBatch(
            states=np.stack([t.state for t in transitions]),
            actions=np.array([t.action for t in transitions]),
            rewards=np.array([t.reward for t in transitions]),
            next_states=np.stack([t.next_state for t in transitions]),
            terminateds=np.array([t.terminated for t in transitions]),
            truncateds=np.array([t.truncated for t in transitions]),
            next_action_masks=np.stack([t.next_action_mask for t in transitions])
        )


    def clear(self):
        self.memory.clear()
        self.position = 0


def get_mask(env, masking_mode):
    if env.done:
        return np.zeros(env.action_space.n, dtype=bool)

    if masking_mode == "none":
        return np.ones(env.action_space.n, dtype=bool)

    if masking_mode == "phase":
        return env.get_phase_mask()

    if masking_mode == "full":
        return env.get_action_mask()

    raise ValueError(f"Unknown masking mode: {masking_mode}")