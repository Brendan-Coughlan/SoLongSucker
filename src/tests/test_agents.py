import numpy as np
import pytest

from src.agents.random_agent import RandomAgent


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