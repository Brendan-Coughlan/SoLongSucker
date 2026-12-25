from experiments.config import ExperimentConfig
from experiments.experiment import Experiment


def main():
    config = ExperimentConfig(
        name="dqn_phase_100",
        agent_type="DQN",
        masking_mode="phase",
        num_trials=2,
        num_episodes=100,
        evaluation_episodes=25,
        log_interval=10
    )

    experiment = Experiment(config)
    summary = experiment.run()

    print(summary)


if __name__ == "__main__":
    main()
