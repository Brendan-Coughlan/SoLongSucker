from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "baseline"
    agent_type: str = "DQN"
    masking_mode: str = "phase"
    expanded_observation: bool = False
    num_trials: int = 1
    num_episodes: int = 1000
    evaluation_episodes: int = 100
    max_steps: int = 200
    batch_size: int = 32
    train_interval: int = 10
    target_update_interval: int = 500
    buffer_capacity: int | None = None
    base_seed: int = 41
    log_interval: int = 100
    agent_kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.agent_type not in ("Random", "DQN", "DDQN", "DuelingDQN"):
            raise ValueError(f"Invalid agent_type: {self.agent_type}")

        if self.masking_mode not in ("none", "phase", "full"):
            raise ValueError(f"Invalid masking_mode: {self.masking_mode}")

        positive_fields = (
            self.num_trials,
            self.num_episodes,
            self.evaluation_episodes,
            self.max_steps,
            self.batch_size,
            self.train_interval,
            self.target_update_interval,
            self.log_interval
        )

        if any(value <= 0 for value in positive_fields):
            raise ValueError("All positive fields must be greater than 0")

        if self.buffer_capacity is not None and self.buffer_capacity <= self.batch_size:
            raise ValueError("Buffer capacity must exceed batch size.")

        