from abc import abstractmethod
from pathlib import Path

import numpy as np
import tensorflow as tf

from .base_agent import BaseAgent
from training.replay_buffer import ReplayBatch


class ValueBasedAgent(BaseAgent):
    def __init__(
            self, 
            name,
            state_size,
            action_size,
            learning_rate=0.001,
            gamma=0.95,
            epsilon=0.5,
            epsilon_min=0.01,
            epsilon_decay=0.995,
            seed=None
    ):
        super().__init__(name, state_size, action_size)

        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        self.model = self._build_model()
        self.target_model = self._build_model()

        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)

        self.update_target_model()
        self.target_model.trainable = False


    def _build_model(self):
        return tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(self.action_size, activation="linear")
        ])


    def act(self, observation, action_mask=None, explore=True):
        if action_mask is None:
            action_mask = np.ones(self.action_size, dtype=bool)

        action_mask = np.asarray(action_mask, dtype=bool)

        if action_mask.shape != (self.action_size,):
            raise ValueError("Invalid action mask shape.")

        valid_action = np.flatnonzero(action_mask)

        if len(valid_action) == 0:
            raise ValueError("No valid actions available.")

        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_action))

        observation = np.asarray(observation, dtype=np.float32)

        if observation.shape != (self.state_size,):
            raise ValueError("Invalid observation shape.")

        state = observation.reshape(1, self.state_size)

        q_values = self.model(state, training=False).numpy()[0]
        masked_q_values = np.where(action_mask, q_values, -np.inf)

        return int(np.argmax(masked_q_values))


    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())


    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save_weights(path)


    def load(self, path):
        self.model.load_weights(str(path))
        self.update_target_model()


    @abstractmethod
    def learn(self, batch: ReplayBatch) -> float:
        """Perform one learning update using replay batch"""
        pass