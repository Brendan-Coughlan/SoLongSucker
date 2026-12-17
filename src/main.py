from environment.so_long_sucker_env import SoLongSuckerEnv
from agents.random_agent import RandomAgent


def main():
    env = SoLongSuckerEnv(max_steps=200, expanded_observation=True)
    observation, info = env.reset()

    agents = {
        letter: RandomAgent(name=f"Random_{letter}", state_size=env.observation_space.shape[0], action_size=env.action_space.n, seed=42 + i)
        for i, letter in enumerate(env.PLAYER_LETTERS)
    }

    total_rewards = {letter: 0 for letter in env.PLAYER_LETTERS}

    while True:
        player = env.players[env.current_player_index]
        agent = agents[player.letter]

        action = agent.act(observation, action_mask=env.get_action_mask())

        observation, reward, terminated, truncated, info = env.step(action)

        for letter, reward in reward.items():
            total_rewards[letter] += reward

        if terminated or truncated:
            break

    print("Winner:", env.winner)
    print("Steps:", env.elapsed_steps)
    print("Rewards:", total_rewards)
    print("Illegal actions:", env.illegal_actions)

    env.close()


if __name__ == "__main__":
    main()