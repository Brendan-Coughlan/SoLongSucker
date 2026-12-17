import numpy as np
import pytest

from src.environment.so_long_sucker_env import SoLongSuckerEnv, GameState, Player

def test_reset():
    env = SoLongSuckerEnv()
    observation, info = env.reset()

    assert len(env.players) == 4
    assert len(env.piles) == 6

    assert env.current_state == GameState.CHOOSE_PILE
    assert env.elapsed_steps == 0
    assert not env.done
    assert not env.truncated

    assert all(player.count_total_chips() == 5 for player in env.players)

    assert env.observation_space.contains(observation)


@pytest.mark.parametrize("expanded, expected_size", [(False, 509), (True, 527)])
def test_observation_size(expanded, expected_size):
    env = SoLongSuckerEnv(expanded_observation=expanded)
    observation, info = env.reset()

    assert observation.shape == (expected_size,)
    assert env.observation_space.contains(observation)


def test_illegal_action():
    env = SoLongSuckerEnv()
    env.reset(seed=42)

    player = env._current_player()
    initial_chips = player.chips.copy()

    # Selecting a chip during CHOOSE_PILE is illegal.
    action = env.NUM_PILES

    _, rewards, terminated, truncated, info = env.step(action)

    assert not info["is_legal"]
    assert rewards[player.letter] == -5.0

    assert env.illegal_actions == 1
    assert env.elapsed_steps == 1

    assert player.chips == initial_chips
    assert env._current_player() == player
    assert env.current_state == GameState.CHOOSE_PILE

    assert all(len(pile) == 0 for pile in env.piles)

    assert not terminated
    assert not truncated


def test_initial_action_masks():
    env = SoLongSuckerEnv()
    env.reset(seed=42)

    expected = [True] * 6 + [False] * 4

    np.testing.assert_array_equal(
        env.get_phase_mask(),
        expected
    )

    np.testing.assert_array_equal(
        env.get_action_mask(),
        expected
    )


def test_truncation():
    env = SoLongSuckerEnv(max_steps=1)
    env.reset(seed=42)

    action = 0

    _, _, terminated, truncated, _ = env.step(action)

    assert not terminated
    assert truncated
    assert env.elapsed_steps == 1
    assert env.winner is None


def test_capture_turn_history():
    env = SoLongSuckerEnv()
    env.reset(seed=42)

    player_a = env.players[0]
    player_b = env.players[1]

    env.current_player_index = 0
    env.turn_history = [player_a]

    # Transfer two B chips out of B's inventory.
    player_b.chips["B"] -= 2

    player_a.chips["B"] += 1
    env.piles[0] = ["B"]

    env.last_played_pile = 0
    env.current_state = GameState.CHOOSE_CHIP

    # A plays a B chip, causing B to capture the pile.
    action = env.NUM_PILES + 1

    env.step(action)

    assert env.current_state == GameState.ELIMINATE_CHIP
    assert env._current_player() == player_b
    assert env.turn_history[-1] == player_b


@pytest.mark.parametrize("seed", range(20))
def test_chip_conservation(seed):
    env = SoLongSuckerEnv(max_steps=500)
    env.reset(seed=seed)

    rng = np.random.default_rng(seed)

    while True:
        valid_actions = np.flatnonzero(
            env.get_action_mask()
        )

        assert len(valid_actions) > 0

        action = int(rng.choice(valid_actions))

        observation, _, terminated, truncated, info = (
            env.step(action)
        )

        assert info["is_legal"]
        assert env.observation_space.contains(observation)

        for owner in env.players:
            letter = owner.letter

            inventory_chips = sum(
                player.chips[letter]
                for player in env.players
            )

            pile_chips = sum(
                pile.count(letter)
                for pile in env.piles
            )

            assert (
                inventory_chips
                + pile_chips
                + owner.dead_chips
                == env.MAX_CHIPS
            )

        if terminated:
            assert env.winner is not None
            assert env._count_active_players() == 1

        if terminated or truncated:
            break