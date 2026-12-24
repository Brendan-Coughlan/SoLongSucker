import numpy as np


def compute_game_metrics(results):
    if not results:
        raise ValueError("No results to compute metrics from.")

    num_episodes = len(results)

    total_actions = sum(r["total_actions"] for r in results)
    illegal_actions = sum(r["illegal_actions"] for r in results)
    completed_games = sum(r["terminated"] for r in results)
    truncated_games = sum(r["truncated"] for r in results)
    total_rewards = [sum(r["rewards"].values()) for r in results]

    return {
        "episodes": num_episodes,
        "completed_games": completed_games,
        "truncated_games": truncated_games,
        "completion_rate": (completed_games / num_episodes),
        "truncation_rate": (truncated_games / num_episodes),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "mean_reward": float(np.mean(total_rewards)),
        "std_reward": float(np.std(total_rewards)),
        "total_actions": total_actions,
        "illegal_actions": illegal_actions,
        "illegal_action_rate": (illegal_actions / max(total_actions, 1)),
        "mean_duration": float(np.mean([r["duration"] for r in results])),
    }


def compute_player_metrics(results):
    if not results:
        raise ValueError("No results to compute player metrics from.")

    players = results[0]["rewards"].keys()
    num_episodes = len(results)

    metrics = {}

    for player in players:
        wins = sum(r["winner"] == player for r in results)
        rewards = [r["rewards"][player] for r in results]
        actions = sum(r["player_actions"][player] for r in results)
        illegal_actions = sum(r["player_illegal_actions"][player] for r in results)

        metrics[player] = {
            "wins": wins,
            "win_rate": wins / num_episodes,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "total_actions": actions,
            "illegal_actions": illegal_actions,
            "illegal_action_rate": (illegal_actions / max(actions, 1)),
            "reward_per_action": (sum(rewards) / max(actions, 1)),
        }

    return metrics


def compute_phase_metrics(results):
    if not results:
        raise ValueError("No results to compute phase metrics from.")

    phase_counts = {}

    for result in results:
        for phase, count in result["phase_illegal_actions"].items():
            phase_counts[phase] = phase_counts.get(phase, 0) + count

    return phase_counts


def compute_focal_metrics(results):
    if not results:
        raise ValueError("No results to compute focal metrics from.")

    wins = 0
    rewards = []
    actions = 0
    illegal_actions = 0

    for result in results:
        player = result["focal_player"]
        wins += int(result["winner"] == player)
        rewards.append(result["rewards"][player])
        actions += result["player_actions"][player]
        illegal_actions += result["player_illegal_actions"][player]

    return {
        "games": len(results),
        "wins": wins,
        "win_rate": wins / len(results),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "total_actions": actions,
        "illegal_actions": illegal_actions,
        "illegal_action_rate": (illegal_actions / max(actions, 1)),
    }
