import time

from agents.base_agent import BaseAgent
from training.trainer import get_mask


class Evaluator:
    def __init__(
        self, env, agents: dict[str, BaseAgent], masking_modes=None, explore=False
    ):
        self.env = env
        self.agents = agents

        if set(agents) != set(env.PLAYER_LETTERS):
            raise ValueError("Agents must match environment player letters.")

        if env.max_steps is None:
            raise ValueError("Evaluation requires an episode step limit.")

        if masking_modes is None:
            masking_modes = {letter: "phase" for letter in agents}

        if set(masking_modes) != set(agents):
            raise ValueError("Every player requires a masking mode.")

        for mode in masking_modes.values():
            if mode not in ("none", "phase", "full"):
                raise ValueError(f"Invalid masking mode: {mode}")

        self.masking_modes = masking_modes
        self.explore = explore

    def run_episode(self, seed=None):
        observation, _ = self.env.reset(seed=seed)

        total_rewards = {letter: 0.0 for letter in self.agents}
        player_actions = {letter: 0.0 for letter in self.agents}

        steps = 0
        terminated = False
        truncated = False

        previous_illegal_action = None
        repeated_illegal_actions = 0
        current_illegal_streak = 0
        max_illegal_streak = 0

        start_time = time.perf_counter()

        while not (terminated or truncated):
            acting_player = self.env.players[self.env.current_player_index].letter
            agent = self.agents[acting_player]

            action_mask = get_mask(self.env, self.masking_modes[acting_player])

            action = agent.act(observation, action_mask, explore=self.explore)

            observation, rewards, terminated, truncated, info = self.env.step(action)

            if not info["is_legal"]:
                action_key = (acting_player, action)

                if action_key == previous_illegal_action:
                    repeated_illegal_actions += 1

                previous_illegal_action = action_key

                current_illegal_streak += 1

                max_illegal_streak = max(max_illegal_streak, current_illegal_streak)
            else:
                previous_illegal_action = None
                current_illegal_streak = 0

            for letter, reward in rewards.items():
                total_rewards[letter] += reward

            player_actions[acting_player] += 1
            steps += 1

        return {
            "steps": steps,
            "rewards": total_rewards,
            "winner": self.env.winner,
            "terminated": terminated,
            "truncated": truncated,
            "total_actions": self.env.total_actions,
            "illegal_actions": self.env.illegal_actions,
            "repeated_illegal_actions": repeated_illegal_actions,
            "max_illegal_streak": max_illegal_streak,
            "player_actions": player_actions,
            "player_illegal_actions": (self.env.player_illegal_actions.copy()),
            "phase_illegal_actions": (self.env.phase_illegal_actions.copy()),
            "duration": time.perf_counter() - start_time,
            "agents": {letter: agent.name for letter, agent in self.agents.items()},
            "masking_modes": self.masking_modes.copy()
        }

    def evaluate(self, num_episodes: int, seed=None, log_interval=100):
        if num_episodes <= 0 or log_interval <= 0:
            raise ValueError("Invalid evaluation configuration.")

        results = []
        for episode in range(num_episodes):
            episode_seed = seed + episode if seed is not None else None

            result = self.run_episode(seed=episode_seed)

            result["episode"] = episode + 1
            result["seed"] = episode_seed

            results.append(result)

            if (episode + 1) % log_interval == 0:
                print(f"Evaluation: " f"{episode + 1}/{num_episodes}")

        return results
