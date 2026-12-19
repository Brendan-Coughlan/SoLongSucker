import numpy as np
import pytest
import tensorflow as tf

from agents.random_agent import RandomAgent
from agents.value_based_agent import ValueBasedAgent
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.dueling_dqn_agent import DuelingDQNAgent
from training.replay_buffer import ReplayBuffer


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


@pytest.mark.parametrize(
    "agent_class",
    [DQNAgent, DDQNAgent, DuelingDQNAgent]
)
def test_network_output(agent_class):
    agent = agent_class("Test", 509, 10)

    states = np.zeros(
        (4, 509),
        dtype=np.float32
    )

    q_values = agent.model(
        states,
        training=False
    )

    assert q_values.shape == (4, 10)


@pytest.mark.parametrize(
    "agent_class",
    [DQNAgent, DDQNAgent, DuelingDQNAgent]
)
def test_agent_learning(agent_class):
    agent = agent_class("Test", 509, 10)

    buffer = ReplayBuffer(seed=42)

    for _ in range(32):
        buffer.add(
            state=np.zeros(509),
            action=0,
            reward=5.0,
            next_state=np.ones(509),
            terminated=True,
            truncated=False,
            next_action_mask=np.zeros(10, dtype=bool)
        )

    previous_weights = [
        w.copy() for w in agent.model.get_weights()
    ]

    loss = agent.learn(buffer.sample(32))

    assert np.isfinite(loss)
    assert loss >= 0

    assert any(
        not np.array_equal(old, new)
        for old, new in zip(
            previous_weights,
            agent.model.get_weights()
        )
    )


@pytest.mark.parametrize(
    "agent_class, expected",
    [
        (DQNAgent, 4.7),
        (DDQNAgent, 3.8)
    ]
)
def test_next_q_values(agent_class, expected):
    agent = agent_class("Test", 509, 4)

    online_weights = [
        np.zeros_like(w)
        for w in agent.model.get_weights()
    ]

    target_weights = [
        np.zeros_like(w)
        for w in agent.target_model.get_weights()
    ]

    online_weights[-1] = np.array(
        [2.1, 5.2, 3.6, 4.3],
        dtype=np.float32
    )

    target_weights[-1] = np.array(
        [2.6, 3.8, 4.7, 4.1],
        dtype=np.float32
    )

    agent.model.set_weights(online_weights)
    agent.target_model.set_weights(target_weights)

    states = tf.zeros((1, 509))
    masks = tf.ones((1, 4), dtype=tf.bool)

    next_q = agent._next_q_values(states, masks)

    assert float(next_q.numpy()[0]) == pytest.approx(expected)