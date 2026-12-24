import numpy as np

from environment.so_long_sucker_env import SoLongSuckerEnv
from agents.random_agent import RandomAgent
from agents.dqn_agent import DQNAgent
from evaluation.evaluator import Evaluator
from evaluation.metrics import compute_game_metrics, compute_player_metrics


def test_random_evaluation():
    env = SoLongSuckerEnv(max_steps=200)

    agents = {
        letter: RandomAgent(
            "Random", env.observation_space.shape[0], env.action_space.n, seed=42 + i
        )
        for i, letter in enumerate(env.PLAYER_LETTERS)
    }

    evaluator = Evaluator(
        env, agents, masking_modes={letter: "full" for letter in agents}
    )
    results = evaluator.evaluate(num_episodes=5, seed=10000)

    assert len(results) == 5

    for result in results:
        assert result["illegal_actions"] == 0
        assert result["steps"] <= 200
        assert result["terminated"] or result["truncated"]

        assert sum(result["player_actions"].values()) == result["steps"]

    metrics = compute_game_metrics(results)

    assert metrics["episodes"] == 5
    assert metrics["illegal_action_rate"] == 0

    player_metrics = compute_player_metrics(results)

    assert sum(m["wins"] for m in player_metrics.values()) == metrics["completed_games"]


def test_evaluation_does_not_train():
    env = SoLongSuckerEnv(max_steps=20)

    agent = DQNAgent("DQN", env.observation_space.shape[0], env.action_space.n, seed=42)

    previous_weights = [w.copy() for w in agent.model.get_weights()]

    previous_epsilon = agent.epsilon

    evaluator = Evaluator(env, agents={letter: agent for letter in env.PLAYER_LETTERS})
    evaluator.evaluate(num_episodes=3, seed=10000)

    for before, after in zip(previous_weights, agent.model.get_weights()):
        np.testing.assert_array_equal(before, after)

    assert agent.epsilon == previous_epsilon