import numpy as np
import pytest

from src.training.replay_buffer import ReplayBuffer


def add_transition(buffer, action=0):
    buffer.add(
        state=np.zeros(509),
        action=action,
        reward=5.0,
        next_state=np.ones(509),
        terminated=False,
        truncated=False,
        next_action_mask=np.ones(10, dtype=bool)
    )


def test_add_transition():
    buffer = ReplayBuffer()

    add_transition(buffer)

    assert len(buffer) == 1


def test_capacity():
    buffer = ReplayBuffer(capacity=3)

    for i in range(5):
        add_transition(buffer, action=i)

    assert len(buffer) == 3

    actions = {
        transition.action
        for transition in buffer.memory
    }

    assert actions == {2, 3, 4}


def test_sample_batch():
    buffer = ReplayBuffer(seed=42)

    for i in range(10):
        add_transition(buffer, action=i)

    batch = buffer.sample(4)

    assert batch.states.shape == (4, 509)
    assert batch.actions.shape == (4,)
    assert batch.rewards.shape == (4,)
    assert batch.next_states.shape == (4, 509)
    assert batch.terminateds.shape == (4,)
    assert batch.truncateds.shape == (4,)
    assert batch.next_action_masks.shape == (4, 10)

    assert len(set(batch.actions)) == 4


def test_insufficient_experiences():
    buffer = ReplayBuffer()

    add_transition(buffer)

    with pytest.raises(ValueError):
        buffer.sample(32)


def test_clear():
    buffer = ReplayBuffer()

    add_transition(buffer)
    buffer.clear()

    assert len(buffer) == 0


def test_reproducibility():
    buffer_a = ReplayBuffer(seed=42)
    buffer_b = ReplayBuffer(seed=42)

    for i in range(10):
        add_transition(buffer_a, action=i)
        add_transition(buffer_b, action=i)

    batch_a = buffer_a.sample(5)
    batch_b = buffer_b.sample(5)

    np.testing.assert_array_equal(
        batch_a.actions,
        batch_b.actions
    )