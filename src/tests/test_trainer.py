from agents.random_agent import RandomAgent
from agents.dqn_agent import DQNAgent
from environment.so_long_sucker_env import SoLongSuckerEnv
from training.trainer import Trainer


def test_random_training():
    env = SoLongSuckerEnv(max_steps=200)

    agent = RandomAgent(
        name="Random",
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        seed=42
    )

    trainer = Trainer(env, agent, masking_mode="full")

    results = trainer.train(num_episodes=5, seed=42)

    assert len(results) == 5
    assert trainer.total_updates == 0

    for result in results:
        assert result["illegal_actions"] == 0
        assert result["terminated"] or result["truncated"]
        assert result["steps"] <= 200


def test_dqn_training():
    env = SoLongSuckerEnv(max_steps=10)

    agent = DQNAgent(
        "DQN",
        env.observation_space.shape[0],
        env.action_space.n,
        seed=42
    )

    trainer = Trainer(
        env,
        agent,
        masking_mode="full",
        batch_size=2,
        train_interval=1,
        target_update_interval=1,
        seed=42
    )

    results = trainer.train(num_episodes=3, seed=42)

    assert len(results) == 3
    assert len(trainer.buffer) > 0
    assert trainer.total_updates > 0
    assert agent.epsilon < 0.5

    for result in results:
        assert result["illegal_actions"] == 0


def test_bounded_replay_buffer():
    env = SoLongSuckerEnv(max_steps=10)

    agent = DQNAgent(
        "DQN",
        env.observation_space.shape[0],
        env.action_space.n,
        seed=42
    )

    trainer = Trainer(
        env,
        agent,
        masking_mode="full",
        batch_size=2,
        buffer_capacity=5,
        train_interval=1
    )

    trainer.train(num_episodes=3, seed=42)

    assert len(trainer.buffer) <= 5