from environment.so_long_sucker_env import SoLongSuckerEnv

from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent

from evaluation.evaluator import Evaluator
from evaluation.metrics import (
    compute_game_metrics,
    compute_player_metrics,
    compute_phase_metrics,
)


def main():
    env = SoLongSuckerEnv(max_steps=200)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    dqn = DQNAgent("DQN", state_size, action_size, seed=42)

    dqn.load("models/dqn.weights.h5")

    agents = {
        "A": dqn,
        "B": RandomAgent("Random", state_size, action_size, seed=43),
        "C": RandomAgent("Random", state_size, action_size, seed=44),
        "D": RandomAgent("Random", state_size, action_size, seed=45),
    }

    evaluator = Evaluator(
        env=env,
        agents=agents,
        masking_modes={"A": "phase", "B": "phase", "C": "phase", "D": "phase"},
    )

    results = evaluator.evaluate(num_episodes=100, seed=10000, log_interval=10)

    print("\nGame Metrics")

    for key, value in compute_game_metrics(results).items():
        print(f"{key}: {value}")

    print("\nPlayer Metrics")

    for player, metrics in compute_player_metrics(results).items():
        print(f"\nPlayer {player} ({agents[player].name})")

        for key, value in metrics.items():
            print(f"  {key}: {value}")

    print("\nIllegal Actions by Phase")
    print(compute_phase_metrics(results))

    env.close()


if __name__ == "__main__":
    main()
