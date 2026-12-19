import tensorflow as tf

from .dqn_agent import DQNAgent


class DuelingAggregation(tf.keras.layers.Layer):
    def call(self, inputs):
        value, advantage = inputs

        mean_advantage = tf.reduce_mean(advantage, axis=1, keepdims=True)

        return value + advantage - mean_advantage


class DuelingDQNAgent(DQNAgent):
    def __init__(self, name, state_size, action_size, **kwargs):
        kwargs.setdefault("gamma", 0.99)
        kwargs.setdefault("epsilon", 0.5)
        kwargs.setdefault("epsilon_min", 0.1)
        kwargs.setdefault("epsilon_decay", 0.995)
        kwargs.setdefault("learning_rate", 0.00025)

        super().__init__(name, state_size, action_size, **kwargs)


    def _build_model(self):
        inputs = tf.keras.layers.Input(shape=(self.state_size,))

        shared = tf.keras.layers.Dense(64, activation="relu")(inputs)
        shared = tf.keras.layers.Dense(64, activation="relu")(shared)

        value = tf.keras.layers.Dense(32, activation="relu")(shared)
        value = tf.keras.layers.Dense(1)(value)

        advantage = tf.keras.layers.Dense(32, activation="relu")(shared)
        advantage = tf.keras.layers.Dense(self.action_size)(advantage)

        outputs = DuelingAggregation()([value, advantage])

        return tf.keras.Model(inputs=inputs, outputs=outputs)