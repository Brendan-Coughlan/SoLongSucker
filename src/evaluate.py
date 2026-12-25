from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent
from environment.so_long_sucker_env import SoLongSuckerEnv
from evaluation.evaluator import Evaluator
from evaluation.metrics import (
    compute_game_metrics,
    compute_player_metrics
)


def main():
    conditions = [
        ("phase", 0.00),
        ("phase", 0.05),
        ("phase", 0.10),
        ("full", 0.00)
    ]

    for masking_mode, epsilon in conditions:

        env = SoLongSuckerEnv(
            max_steps=200,
            expanded_observation=False
        )

        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        agent = DQNAgent(
            name="DQN",
            state_size=state_size,
            action_size=action_size,
            seed=42
        )

        agent.load(
            "results/dqn_phase_100/trial_001/model.weights.h5"
        )

        agent.epsilon = epsilon

        agents = {
            "A": agent,
            "B": RandomAgent("Random", state_size, action_size, seed=43),
            "C": RandomAgent("Random", state_size, action_size, seed=44),
            "D": RandomAgent("Random", state_size, action_size, seed=45)
        }

        evaluator = Evaluator(
            env=env,
            agents=agents,
            masking_modes={
                "A": masking_mode,
                "B": "phase",
                "C": "phase",
                "D": "phase"
            },
            explore=epsilon > 0
        )

        results = evaluator.evaluate(
            num_episodes=100,
            seed=10000,
            log_interval=100
        )

        game_metrics = compute_game_metrics(results)
        player_metrics = compute_player_metrics(results)

        print("\n" + "=" * 50)
        print(f"Masking: {masking_mode}")
        print(f"Epsilon: {epsilon}")
        print("=" * 50)

        print(f"Completion rate: {game_metrics['completion_rate']:.2%}")
        print(f"Truncation rate: {game_metrics['truncation_rate']:.2%}")
        print(f"Mean steps: {game_metrics['mean_steps']:.2f}")

        print("\nDQN Performance:")
        print(f"Win rate: {player_metrics['A']['win_rate']:.2%}")
        print(f"Mean reward: {player_metrics['A']['mean_reward']:.2f}")
        print(f"Illegal action rate: {player_metrics['A']['illegal_action_rate']:.2%}")

        env.close()


if __name__ == "__main__":
    main()