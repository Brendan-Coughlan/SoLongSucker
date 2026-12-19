import tensorflow as tf

from .value_based_agent import ValueBasedAgent
from training.replay_buffer import ReplayBatch


class DQNAgent(ValueBasedAgent):
    def _next_q_values(self, next_states, next_action_masks):
        next_q = self.target_model(next_states, training=False)

        masked_next_q = tf.where(next_action_masks, next_q, tf.constant(-float("inf"), dtype=tf.float32))

        return tf.reduce_max(masked_next_q, axis=1)


    def learn(self, batch: ReplayBatch) -> float:
        states = tf.convert_to_tensor(batch.states, dtype=tf.float32)
        actions = tf.convert_to_tensor(batch.actions, dtype=tf.int32)
        rewards = tf.convert_to_tensor(batch.rewards, dtype=tf.float32)
        next_states = tf.convert_to_tensor(batch.next_states, dtype=tf.float32)
        terminateds = tf.convert_to_tensor(batch.terminateds, dtype=tf.bool)
        next_action_masks = tf.convert_to_tensor(batch.next_action_masks, dtype=tf.bool)

        tf.debugging.assert_equal(tf.reduce_all(terminateds | tf.reduce_any(next_action_masks, axis=1)), True, message="Nonterminal transition has no available actions.")

        next_q = self._next_q_values(next_states, next_action_masks)

        next_q = tf.where(terminateds, tf.zeros_like(next_q), next_q)

        targets = tf.stop_gradient(rewards + self.gamma * next_q)

        with tf.GradientTape() as tape:
            current_q = self.model(states, training=True)
            selected_q = tf.gather(current_q, actions, axis=1, batch_dims=1)
            loss = tf.reduce_mean(tf.square(targets - selected_q)) / self.action_size

        gradients = tape.gradient(loss, self.model.trainable_variables)

        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

        return float(loss.numpy())

