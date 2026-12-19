import numpy as np
import pytest

from agents.random_agent import RandomAgent
from agents.value_based_agent import ValueBasedAgent


class DummyValueAgent(ValueBasedAgent):
    def learn(self, batch):
        return 0.0


def test_random_action():
    agent = RandomAgent("Random", 509, 10, seed=42)

    observation = np.zeros(509)

    for _ in range(100):
        action = agent.act(observation)
        assert 0 <= action < 10


def test_masked_random_action():
    agent = RandomAgent("Random", 509, 10, seed=42)

    observation = np.zeros(509)

    mask = np.zeros(10, dtype=bool)
    mask[[2, 4, 7]] = True

    for _ in range(100):
        action = agent.act(observation, mask)
        assert action in [2, 4, 7]


def test_empty_action_mask():
    agent = RandomAgent("Random", 509, 10)

    observation = np.zeros(509)
    mask = np.zeros(10, dtype=bool)

    with pytest.raises(ValueError):
        agent.act(observation, mask)


def test_random_agent_reproducibility():
    agent_a = RandomAgent("A", 509, 10, seed=42)
    agent_b = RandomAgent("B", 509, 10, seed=42)

    observation = np.zeros(509)

    for _ in range(100):
        assert agent_a.act(observation) == agent_b.act(observation)


def test_value_agent_action_mask():
    agent = DummyValueAgent(
        "Test",
        state_size=509,
        action_size=10,
        epsilon=1.0,
        seed=42
    )

    observation = np.zeros(509)

    mask = np.zeros(10, dtype=bool)
    mask[[2, 4, 7]] = True

    for _ in range(100):
        action = agent.act(observation, mask)

        assert action in [2, 4, 7]


def test_greedy_action():
    agent = DummyValueAgent("Test", 509, 10)

    weights = [
        np.zeros_like(w)
        for w in agent.model.get_weights()
    ]

    # Set output biases to known Q-values.
    weights[-1] = np.arange(10, dtype=np.float32)

    agent.model.set_weights(weights)

    observation = np.zeros(509)

    mask = np.ones(10, dtype=bool)
    mask[9] = False

    action = agent.act(
        observation,
        mask,
        explore=False
    )

    assert action == 8


def test_epsilon_decay():
    agent = DummyValueAgent(
        "Test",
        509,
        10,
        epsilon=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.5
    )

    agent.decay_epsilon()
    assert agent.epsilon == 0.5

    for _ in range(10):
        agent.decay_epsilon()

    assert agent.epsilon == 0.1


def test_target_synchronization():
    agent = DummyValueAgent("Test", 509, 10)

    new_weights = [
        np.ones_like(weight)
        for weight in agent.model.get_weights()
    ]

    agent.model.set_weights(new_weights)
    agent.update_target_model()

    for online, target in zip(
        agent.model.get_weights(),
        agent.target_model.get_weights()
    ):
        np.testing.assert_array_equal(
            online,
            target
        )