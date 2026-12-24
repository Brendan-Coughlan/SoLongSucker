from dataclasses import asdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from agents.random_agent import RandomAgent
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.dueling_dqn_agent import DuelingDQNAgent
from agents.value_based_agent import ValueBasedAgent

from environment.so_long_sucker_env import SoLongSuckerEnv

from training.trainer import Trainer

from evaluation.evaluator import Evaluator
from evaluation.metrics import (
    compute_game_metrics,
    compute_player_metrics,
    compute_focal_metrics,
)

from experiments.config import ExperimentConfig
from experiments.storage import save_json

AGENT_REGISTRY = {
    "Random": RandomAgent,
    "DQN": DQNAgent,
    "DDQN": DDQNAgent,
    "DuelingDQN": DuelingDQNAgent,
}


class Experiment:
    def __init__(self, config: ExperimentConfig, output_dir="results"):
        self.config = config

        self.output_dir = Path(output_dir) / config.name

    def _create_environment(self):
        return SoLongSuckerEnv(
            max_steps=self.config.max_steps,
            expanded_observation=self.config.expanded_observation,
        )

    def _create_agent(self, env, seed):
        agent_class = AGENT_REGISTRY[self.config.agent_type]

        return agent_class(
            name=self.config.agent_type,
            state_size=env.observation_space.shape[0],
            action_size=env.action_space.n,
            seed=seed,
            **self.config.agent_kwargs,
        )

    def run_trial(self, trial_index):
        config = self.config

        seed = config.base_seed + trial_index

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        env = self._create_environment()
        agent = self._create_agent(env, seed)

        trial_output_dir = self.output_dir / f"trial_{trial_index + 1:03d}"
        trial_output_dir.mkdir(parents=True, exist_ok=False)

        try:
            trainer = Trainer(
                env=env,
                agent=agent,
                masking_mode=config.masking_mode,
                batch_size=config.batch_size,
                train_interval=config.train_interval,
                target_update_interval=config.target_update_interval,
                buffer_capacity=config.buffer_capacity,
                seed=seed,
            )

            training_results = trainer.train(
                num_episodes=config.num_episodes,
                seed=seed,
                log_interval=config.log_interval,
            )

            save_json(training_results, trial_output_dir / "training.json")

            if isinstance(agent, ValueBasedAgent):
                agent.save(str(trial_output_dir / "model.weights.h5"))

            evaluation_results = self._evaluate_agent(agent, seed)

            metrics = {
                "game": compute_game_metrics(evaluation_results),
                "players": compute_player_metrics(evaluation_results),
                "focal": compute_focal_metrics(evaluation_results),
            }

            save_json(evaluation_results, trial_output_dir / "evaluation.json")

            save_json(metrics, trial_output_dir / "metrics.json")

            return {"trial": trial_index + 1, "seed": seed, "metrics": metrics}

        finally:
            env.close()

    def _evaluate_agent(self, agent, seed):
        config = self.config
        env = self._create_environment()

        results = []

        try:
            for position, focal_player in enumerate(env.PLAYER_LETTERS):
                agents = {}

                for i, letter in enumerate(env.PLAYER_LETTERS):
                    if letter == focal_player:
                        agents[letter] = agent
                    else:
                        agents[letter] = RandomAgent(
                            name=f"Random",
                            state_size=env.observation_space.shape[0],
                            action_size=env.action_space.n,
                            seed=seed + 100000 + position * 4 + i,
                        )

                evaluator = Evaluator(
                    env=env,
                    agents=agents,
                    masking_modes={letter: config.masking_mode for letter in agents},
                )

                position_results = evaluator.evaluate(
                    num_episodes=config.evaluation_episodes,
                    seed=seed + 100000,
                    log_interval=config.log_interval,
                )

                for result in position_results:
                    result["focal_player"] = focal_player

                results.extend(position_results)

            return results
        finally:
            env.close()

    def run(self):
        self.output_dir.mkdir(parents=True, exist_ok=False)

        save_json(asdict(self.config), self.output_dir / "config.json")

        trials = []

        for trial_index in range(self.config.num_trials):
            print(f"\nTrial {trial_index + 1}/" f"{self.config.num_trials}")

            result = self.run_trial(trial_index)
            trials.append(result)

        win_rates = [trial["metrics"]["focal"]["win_rate"] for trial in trials]
        mean_rewards = [trial["metrics"]["focal"]["mean_reward"] for trial in trials]

        summary = {
            "experiment": self.config.name,
            "num_trials": len(trials),
            "mean_win_rate": float(np.mean(win_rates)),
            "std_win_rate": float(np.std(win_rates)),
            "mean_reward": float(np.mean(mean_rewards)),
            "std_reward": float(np.std(mean_rewards)),
            "trials": trials,
        }

        save_json(summary, self.output_dir / "summary.json")

        return summary
