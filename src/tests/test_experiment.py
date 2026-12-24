import pytest

from experiments.config import ExperimentConfig
from experiments.experiment import Experiment
from experiments.storage import save_json, load_json


def test_invalid_config():
    with pytest.raises(ValueError):
        ExperimentConfig(num_trials=0)

    with pytest.raises(ValueError):
        ExperimentConfig(masking_mode="invalid")


def test_json_storage(tmp_path):
    path = tmp_path / "test.json"

    data = {"agent": "DQN", "rewards": [1.0, 2.0, 3.0]}

    save_json(data, path)

    assert path.exists()
    assert load_json(path) == data


def test_experiment(tmp_path):
    config = ExperimentConfig(
        name="test",
        agent_type="Random",
        masking_mode="full",
        num_trials=2,
        num_episodes=3,
        evaluation_episodes=2,
        max_steps=20,
    )

    experiment = Experiment(config, output_dir=tmp_path)

    summary = experiment.run()

    assert summary["num_trials"] == 2

    assert 0 <= summary["mean_win_rate"] <= 1

    experiment_dir = tmp_path / "test"

    assert (experiment_dir / "config.json").exists()
    assert (experiment_dir / "summary.json").exists()

    for i in range(1, 3):
        trial_dir = experiment_dir / f"trial_{i:03d}"

        assert (trial_dir / "training.json").exists()
        assert (trial_dir / "evaluation.json").exists()
        assert (trial_dir / "metrics.json").exists()

        evaluation = load_json(trial_dir / "evaluation.json")

        assert len(evaluation) == 8
