import numpy as np
import tensorflow as tf

from environment.so_long_sucker_env import SoLongSuckerEnv
from agents.dqn_agent import DQNAgent
from training.trainer import Trainer


def main():
    tf.keras.utils.set_random_seed(42)

    env = SoLongSuckerEnv(max_steps=200, expanded_observation=False)
    agent = DQNAgent(
        name="DQN",
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        seed=42
    )

    trainer = Trainer(
        env=env,
        agent=agent,
        masking_mode="phase",
        batch_size=32,
        train_interval=10,
        target_update_interval=500,
        seed=42
    )

    results = trainer.train(num_episodes=1000, seed=42, log_interval=100)

    agent.save("models/dqn.weights.h5")

    print("\nTraining Summary")
    print("-" * 40)

    print("Episodes:", len(results))
    print("Total steps:", trainer.total_steps)
    print("Learning updates:", trainer.total_updates)
    print("Replay buffer size:", len(trainer.buffer))
    print("Final epsilon:", agent.epsilon)

    print("Average episode length:", np.mean([r["steps"] for r in results]))

    print("Completed games:", sum(r["terminated"] for r in results))

    print("Truncated games:", sum(r["truncated"] for r in results))

    print("Illegal action rate:", sum(r["illegal_actions"] for r in results) / sum(r["total_actions"] for r in results))
    env.close()


if __name__ == "__main__":
    main()