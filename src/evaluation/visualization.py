import numpy as np
import matplotlib.pyplot as plt


def moving_average(values, window=100):
    values = np.asanyarray(values, dtype=float)

    if window <= 0:
        raise ValueError("Window size must be positive")

    if len(values) < window:
        return np.array([])

    weights = np.ones(window) / window

    return np.convolve(values, weights, mode="valid")


def extract_metrics(results, metric):
    if metric == "reward":
        return np.array([sum(r["rewards"].values()) for r in results])

    if metric == "illegal_action_rate":
        return np.array([r["illegal_actions"] / max(r["total_actions"], 1) for r in results])

    if metric == "loss":
        return np.array([r["mean_loss"] if r["mean_loss"] is not None else np.nan for r in results])

    return np.array([r[metric] for r in results], dtype=float)


def plot_training_curve(results, metric="reward", window=100, title=None, save_path=None, show=True):
    values = extract_metrics(results, metric)
    episodes = np.arange(1, len(values) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(episodes, values, alpha=0.25, label="Raw")

    smoothed_values = moving_average(values, window)

    if len(smoothed_values) > 0:
        ax.plot(episodes[window - 1:], smoothed_values, label=f"{window}-episode average")

    ax.set_xlabel("Episode")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or "Training Performance")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)


def plot_comparison(experiments, metric="reward", window=100, save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(10, 5))

    for label, trials in experiments.items():
        values = np.stack([extract_metrics(trial, metric) for trial in trials])

        if window > 1:
            values = np.stack([moving_average(trial, window) for trial in values])

        if values.shape[1] == 0:
            raise ValueError("Smoothing window exceeds trial length.")

        mean_values = np.mean(values, axis=0)
        std_values = np.std(values, axis=0)

        episodes = np.arange(window, window+ len(mean_values))

        line, = ax.plot(episodes, mean_values, label=label)
        ax.fill_between(episodes, mean_values - std_values, mean_values + std_values, color=line.get_color(), alpha=0.15)

    ax.set_xlabel("Episode")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title("Algorithm Comparison")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()

    plt.close(fig)