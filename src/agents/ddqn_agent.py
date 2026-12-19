import tensorflow as tf

from .dqn_agent import DQNAgent


class DDQNAgent(DQNAgent):
    def __init__(self, name, state_size, action_size, **kwargs):
        kwargs.setdefault("gamma", 0.99)
        kwargs.setdefault("epsilon", 0.5)
        kwargs.setdefault("epsilon_min", 0.05)
        kwargs.setdefault("epsilon_decay", 0.99)
        kwargs.setdefault("learning_rate", 0.0005)

        super().__init__(name, state_size, action_size, **kwargs)


    def _next_q_values(self, next_states, next_action_masks):
        online_next_q = self.model(next_states, training=False)
        masked_online_q = tf.where(next_action_masks, online_next_q, tf.constant(-float("inf"), dtype=tf.float32))

        next_actions = tf.argmax(masked_online_q, axis=1, output_type=tf.int32)

        target_next_q = self.target_model(next_states, training=False)

        return tf.gather(target_next_q, next_actions, axis=1, batch_dims=1)