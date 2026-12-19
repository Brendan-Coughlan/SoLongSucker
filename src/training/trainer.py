import time
import numpy as np

from agents.base_agent import BaseAgent
from agents.value_based_agent import ValueBasedAgent
from training.replay_buffer import ReplayBuffer


def get_mask(env, masking_mode):
    if env.done:
        return np.zeros(env.action_space.n, dtype=bool)

    if masking_mode == "none":
        return np.ones(env.action_space.n, dtype=bool)

    if masking_mode == "phase":
        return env.get_phase_mask()

    if masking_mode == "full":
        return env.get_action_mask()

    raise ValueError(f"Unknown masking mode: {masking_mode}")


class Trainer:
    def __init__(
        self,
        env,
        agent: BaseAgent,
        masking_mode="phase",
        batch_size=32,
        train_interval=10,
        target_update_interval=500,
        buffer_capacity=None,
        seed=None,
    ):
        if masking_mode not in ("none", "phase", "full"):
            raise ValueError(f"Unknown masking mode: {masking_mode}")

        if min(batch_size, train_interval, target_update_interval) <= 0:
            raise ValueError("Training parameters must be positive.")

        if env.max_steps is None:
            raise ValueError("Training requires an episode step limit.")

        self.env = env
        self.agent = agent

        self.masking_mode = masking_mode
        self.batch_size = batch_size
        self.train_interval = train_interval
        self.target_update_interval = target_update_interval

        self.is_learning_agent = isinstance(agent, ValueBasedAgent)

        self.buffer = (
            ReplayBuffer(capacity=buffer_capacity, seed=seed)
            if self.is_learning_agent
            else None
        )

        self.episodes_completed = 0
        self.total_steps = 0
        self.total_updates = 0

    def run_episode(self, seed=None):
        observation, _ = self.env.reset(seed=seed)

        total_rewards = {letter: 0.0 for letter in self.env.PLAYER_LETTERS}

        losses = []
        episode_step = 0
        start_time = time.perf_counter()

        terminated = False
        truncated = False

        while not (terminated or truncated):
            acting_player = self.env.players[self.env.current_player_index].letter

            action_mask = get_mask(self.env, self.masking_mode)

            action = self.agent.select_action(observation, action_mask)

            next_observation, rewards, terminated, truncated, info = self.env.step(
                action
            )

            for letter, reward in rewards.items():
                total_rewards[letter] += reward

            if self.is_learning_agent:
                self.buffer.add(
                    observation,
                    action,
                    rewards[acting_player],
                    next_observation,
                    terminated,
                    truncated,
                    get_mask(self.env, self.masking_mode),
                )

                if (
                    len(self.buffer) > self.batch_size
                    and episode_step % self.train_interval == 0
                ):
                    batch = self.buffer.sample(self.batch_size)

                    loss = self.agent.learn(batch)

                    losses.append(loss)
                    self.total_updates += 1

            observation = next_observation
            episode_step += 1
            self.total_steps += 1

        return {
            "steps": episode_step,
            "rewards": total_rewards,
            "winner": self.env.winner,
            "terminated": terminated,
            "truncated": truncated,
            "total_actions": self.env.total_actions,
            "illegal_actions": self.env.illegal_actions,
            "player_illegal_actions": self.env.player_illegal_actions.copy(),
            "phase_illegal_actions": self.env.phase_illegal_actions.copy(),
            "eliminated_players": self.env.eliminated_players,
            "mean_loss": float(np.mean(losses)) if losses else None,
            "learning_updates": len(losses),
            "duration": time.perf_counter() - start_time,
            "epsilon": self.agent.epsilon if self.is_learning_agent else None,
        }

    def train(self, num_episodes, seed=None, log_interval=100):
        if num_episodes <= 0 or log_interval <= 0:
            raise ValueError("num_episodes and log_interval must be positive integers.")

        results = []

        for _ in range(num_episodes):
            episode_index = self.episodes_completed

            episode_seed = seed + episode_index if seed is not None else None

            result = self.run_episode(seed=episode_seed)

            result["episode_index"] = episode_index + 1
            results.append(result)

            if self.is_learning_agent:
                self.agent.decay_epsilon()

                if episode_index % self.target_update_interval == 0:
                    self.agent.update_target_model()

            self.episodes_completed += 1

            if self.episodes_completed % log_interval == 0:
                self._print_progress(result)

        return results


    def _print_progress(self, result):
        total_reward = sum(result["rewards"].values())

        illegal_rate = result["illegal_actions"] / max(result["total_actions"], 1)


        message = (
            f"Episode: {result['episode']} | "
            f"Steps: {result['steps']} | "
            f"Reward: {total_reward:.2f} | "
            f"Illegal: {illegal_rate:.2%} | "
            f"Winner: {result['winner']}"
        )

        if result["epsilon"] is not None:
            message += f" | Epsilon: {result['epsilon']:.4f}"

        if result["mean_loss"] is not None:
            message += f" | Loss: {result['mean_loss']:.4f}"

        print(message)