from experiments.config import ExperimentConfig
from experiments.experiment import Experiment


def main():
    config = ExperimentConfig(
        name="dqn_initial_test",
        agent_type="DQN",
        masking_mode="phase",
        num_trials=2,
        num_episodes=10,
        evaluation_episodes=5,
        log_interval=1,
        base_seed=42
    )

    experiment = Experiment(config)
    summary = experiment.run()

    print("\nExperiment Summary")
    print("-" * 40)

    print(
        f"Mean win rate: "
        f"{summary['mean_win_rate']:.2%}"
    )

    print(
        f"Mean reward: "
        f"{summary['mean_reward']:.2f}"
    )


if __name__ == "__main__":
    main()