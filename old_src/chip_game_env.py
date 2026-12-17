# Filename: chip_game_env.py
# Author: Brendan Coughlan
# Created/Last Modified: 2026-11-17
# Description: Implementation of the So Long Sucker chip game environment using Gymnasium, including game state management, player actions, and reward calculation.

import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np
import random
from enum import Enum, auto
from typing import Any, Optional

class GameState(Enum):
    CHOOSE_PILE = auto()
    CHOOSE_CHIP = auto()
    CHOOSE_NEXT_PLAYER = auto()
    ELIMINATE_CHIP = auto()

class Player:
    def __init__(self, letter: str, max_chips: int, player_letters: list[str]):
        self.letter = letter
        # Give the player their starting chips and none belonging to other players.
        self.chips = {l: max_chips if l == letter else 0 for l in player_letters}
        self.dead_chips = 0
        self.eliminated = False
        self.reward = 0.0
    # Check whether the player has chips belonging to only one player.

    def has_only_one_chip_type(self):
        return sum(1 for count in self.chips.values() if count > 0) == 1
    # Return the letter of the player's only remaining chip type.

    def get_only_chip_type(self):
        return next(letter for letter, count in self.chips.items() if count > 0)

    def count_total_chips(self):
        return sum(self.chips.values())

class ChipGameEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # Constants
        self.NUM_PLAYERS = 4
        self.PLAYER_LETTERS = ["A", "B", "C", "D"]
        self.MAX_CHIPS = 5
        self.NUM_PILES = 6
        # Gym variables
        self.done = False
        # Actions represent either selecting one of six piles or one of four players.
        self.action_space = spaces.Discrete(self.NUM_PILES + self.NUM_PLAYERS)
        MAX_PILE_SIZE = self.NUM_PLAYERS * self.MAX_CHIPS
        # Combine all game information into one fixed-length observation.
        TOTAL_OBSERVATION_SIZE = (
            self.NUM_PILES * self.NUM_PLAYERS * MAX_PILE_SIZE  # Board state
            + self.NUM_PLAYERS * self.NUM_PLAYERS  # Player chips
            + self.NUM_PLAYERS  # Dead chips
            + self.NUM_PLAYERS  # Current player
            + len(GameState)  # Game state
            + 1  # Steps
            )
        self.observation_space = spaces.Box(
            low=0,
            high=np.iinfo(np.int32).max,
            shape=(TOTAL_OBSERVATION_SIZE,),
            dtype=np.int32
            )

    def reset(self, seed = None, options = None):
        super().reset(seed=seed)
        # Restore all players and game variables to their starting state.
        self.players = [self._create_player(letter) for letter in self.PLAYER_LETTERS]
        self.current_player_index = int(
            self.np_random.integers(0, self.NUM_PLAYERS)
        )
        self.piles = [[] for _ in range(self.NUM_PILES)]
        self.state = GameState.CHOOSE_PILE
        self.last_played_pile = None
        self.turn_history = [self._current_player()]
        self.eligible_next_players = []
        self.done = False
        self.steps_num = 0

        # Episode metrics
        self.total_actions = 0
        self.illegal_actions = 0

        self.player_illegal_actions = {
            letter: 0 for letter in self.PLAYER_LETTERS
        }

        self.phase_illegal_actions = {
            state.name: 0 for state in GameState
        }

        self.winner = None
        self.eliminated_players = 0

        observation = self._get_obs()
        return observation, None
    
    # Scale positive rewards based on how many steps have elapsed.
    @staticmethod
    def reward_fn(reward: float, chips: int, steps: int) -> float:
        beta = 50
        alpha = 15 / (chips * beta)
        return min(reward, reward / (alpha * steps))

    def step(self, action: int):
        winner = None

        # Track rewards produced by this action for each player.
        step_rewards = {player.letter: 0.0 for player in self.players}
        if self.done:
            observation = self._get_obs()
            return observation, step_rewards, self.done, False, {}

        acting_player = self._current_player()
        action_phase = self.state.name

        action_mask = self.get_action_mask()

        is_legal_action = action_mask[action] if 0 <= action < len(action_mask) else False

        self.total_actions += 1

        if not is_legal_action:
            self.illegal_actions += 1
            self.player_illegal_actions[acting_player.letter] += 1
            self.phase_illegal_actions[action_phase] += 1

        self.steps_num += 1
        
        # Choose Pile
        if self.state == GameState.CHOOSE_PILE:
            if 0 <= action < self.NUM_PILES:
                self.last_played_pile = action
                if self._current_player().has_only_one_chip_type():
                    if self._play_chip(self.last_played_pile, self._current_player().get_only_chip_type(),):
                        reward = self.reward_fn(5.0, self.MAX_CHIPS, self.steps_num)
                        acting_player.reward += reward
                        step_rewards[acting_player.letter] += reward
                    else:
                        acting_player.reward -= 5.0
                        step_rewards[acting_player.letter] -= 5.0
                else:
                    self.state = GameState.CHOOSE_CHIP
            else:
                acting_player.reward -= 5.0
                step_rewards[acting_player.letter] -= 5.0
        # Choose Chip
        elif self.state == GameState.CHOOSE_CHIP:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                chip_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]
                if self._play_chip(self.last_played_pile, chip_letter):
                    reward = self.reward_fn(5.0, self.MAX_CHIPS, self.steps_num)
                    acting_player.reward += reward
                    step_rewards[acting_player.letter] += reward
                else:
                    acting_player.reward -= 5.0
                    step_rewards[acting_player.letter] -= 5.0
            else:
                acting_player.reward -= 5.0
                step_rewards[acting_player.letter] -= 5.0
        # Choose Next Player
        elif self.state == GameState.CHOOSE_NEXT_PLAYER:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                next_player_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]
                if self._choose_next_player(next_player_letter):
                    reward = self.reward_fn(5.0, self.MAX_CHIPS, self.steps_num)
                    acting_player.reward += reward
                    step_rewards[acting_player.letter] += reward
                    self.state = GameState.CHOOSE_PILE
                else:
                    acting_player.reward -= 5.0
                    step_rewards[acting_player.letter] -= 5.0
            else:
                acting_player.reward -= 5.0
                step_rewards[acting_player.letter] -= 5.0
        # Eliminate Chip
        elif self.state == GameState.ELIMINATE_CHIP:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                chip_to_eliminate = self.PLAYER_LETTERS[action - self.NUM_PILES]
                if self._eliminate_chip(chip_to_eliminate):
                    reward = self.reward_fn(5.0, self.MAX_CHIPS, self.steps_num)
                    acting_player.reward += reward
                    step_rewards[acting_player.letter] += reward
                    self.state = GameState.CHOOSE_PILE
                else:
                    acting_player.reward -= 5.0
                    step_rewards[acting_player.letter] -= 5.0
            else:
                acting_player.reward -= 5.0
                step_rewards[acting_player.letter] -= 5.0
        else:
            acting_player.reward -= 5.0
            step_rewards[acting_player.letter] -= 5.0


       # Return each player's accumulated reward and reset it for the next step.
        for player in self.players:
            step_rewards[player.letter] = player.reward
            player.reward = 0.0
        # Check game-over condition
        if self.is_game_over():
            self.done = True
            winner = next((player for player in self.players if not player.eliminated), None,)
            # The last non-eliminated player receives the winning reward.
            if winner:
                self.winner = winner.letter
                winner.reward += 15.0
                step_rewards[winner.letter] += 15.0


        self.eliminated_players = sum(
            player.eliminated for player in self.players
        )

        # Return additional information for metric tracking.
        info = {
            "acting_player": acting_player.letter,
            "action": int(action) if isinstance(action, (int, np.integer)) else action,
            "action_phase": action_phase,
            "is_legal": is_legal_action,
            "illegal_actions": self.illegal_actions,
            "winner": self.winner
        }

        observation = self._get_obs()

        return observation, step_rewards, self.done, False, info

    def _get_obs(self):
        max_pile_size = self.NUM_PLAYERS * self.MAX_CHIPS
        total_observation_size = (
            self.NUM_PILES * self.NUM_PLAYERS * max_pile_size  # Board state
            + self.NUM_PLAYERS * self.NUM_PLAYERS  # Player chips
            + self.NUM_PLAYERS  # Dead chips
            + self.NUM_PLAYERS  # Current player
            + len(GameState)  # Game state
            + 1  # Steps
)
        # Encode the complete game state into the numeric array used by Gym.
        observation = np.zeros(total_observation_size, dtype=np.int32,)
        # Board state
        for i, pile in enumerate(self.piles):
            for j, chip in enumerate(pile):
                if j < max_pile_size:
                    observation[
                        i * self.NUM_PLAYERS * max_pile_size
                        + self.PLAYER_LETTERS.index(chip) * max_pile_size
                        + j
                        ] = 1
        # Player chips
        offset = self.NUM_PILES * self.NUM_PLAYERS * max_pile_size
        for i, player in enumerate(self.players):
            for j, letter in enumerate(self.PLAYER_LETTERS):
                observation[offset + i * self.NUM_PLAYERS + j] = player.chips[letter]
        # Dead chips
        offset += self.NUM_PLAYERS * self.NUM_PLAYERS
        for i, player in enumerate(self.players):
            observation[offset + i] = player.dead_chips
        # Current player
        offset += self.NUM_PLAYERS
        observation[offset + self.current_player_index] = 1
        # Game state
        offset += self.NUM_PLAYERS
        state_index = list(GameState).index(self.state)
        observation[offset + state_index] = 1
        # Number of steps
        offset += len(GameState)
        observation[offset] = self.steps_num
        return observation

    def get_action_mask(self):
        """Return a binary mask of valid actions for the current game state."""
        mask = np.zeros(self.action_space.n, dtype=np.int32)

        if self.done:
            return mask

        if self.state == GameState.CHOOSE_PILE:
            # Any of the six piles can be selected.
            if self._current_player().count_total_chips() > 0:
                mask[:self.NUM_PILES] = 1
        elif self.state == GameState.CHOOSE_CHIP:
            # Only chip colors owned by the current player can be played.
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if self._current_player().chips[letter] > 0:
                    mask[self.NUM_PILES + i] = 1
        elif self.state == GameState.CHOOSE_NEXT_PLAYER:
            # Only eligible players can be selected.
            for player in self.eligible_next_players:
                mask[self.NUM_PILES + self.PLAYER_LETTERS.index(player.letter)] = 1
        elif self.state == GameState.ELIMINATE_CHIP:
            # Only chip colors present in the captured pile can be eliminated.
            captured_pile = self.piles[self.last_played_pile]
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if letter in captured_pile:
                    mask[self.NUM_PILES + i] = 1

        return mask

    def _create_player(self, letter: str):
        return Player(letter, self.MAX_CHIPS, self.PLAYER_LETTERS,)

    def _current_player(self):
        return self.players[self.current_player_index]

    def _play_chip(self, pile: int, chip_letter: str):
        # Only play the chip if the pile is valid and the player owns that chip.
        if 0 <= pile < self.NUM_PILES and self._current_player().chips[chip_letter] > 0:
            self.piles[pile].append(chip_letter)
            self._current_player().chips[chip_letter] -= 1
            self.last_played_pile = pile
            # Two matching chips on top of a pile trigger a capture.
            if self._check_capture(pile):
                benefitting_player = next(
                    (player for player in self.players if player.letter == chip_letter),
                    None,
                    )
                # Give control of the capture to the player represented by the matching chip.
                if benefitting_player is not None and not benefitting_player.eliminated:
                    self.current_player_index = self.players.index(benefitting_player)
                    self.state = GameState.ELIMINATE_CHIP
                # If that player is eliminated, move the pile's chips to the dead zone.
                else:
                    for chip in self.piles[self.last_played_pile]:
                        player = next((player for player in self.players if player.letter == chip), None,)
                        if player is not None:
                            player.dead_chips += 1
                    self.piles[self.last_played_pile] = []
                    if self._current_player().count_total_chips() == 0:
                        self._check_player_elimination()
                    self.state = GameState.CHOOSE_PILE
            else:
                self._determine_next_players()
            return True
        return False

    def _check_capture(self, pile: int):
        played_pile = self.piles[pile]
        # A pile is captured when its two most recent chips match.
        return len(played_pile) > 1 and played_pile[-1] == played_pile[-2]

    def _determine_next_players(self):
        played_pile = self.piles[self.last_played_pile]
        active_players = [p for p in self.players if not p.eliminated]
        active_player_letters = [p.letter for p in active_players]
        # Find active players whose chip colors currently appear in the pile.
        colors_in_pile = [
            color
            for color in set(played_pile)
            if not next(
                player.eliminated for player in self.players if player.letter == color
)
]
        # If every active color appears, choose whoever appeared least recently.
        if sorted(colors_in_pile) == sorted(active_player_letters):
            last_appearances = {
                color: len(played_pile) - 1 - played_pile[::-1].index(color)
                for color in colors_in_pile
}
            next_player_letter = min(last_appearances, key=last_appearances.get,)
            self._set_next_player(next(p for p in active_players if p.letter == next_player_letter))
            self.state = GameState.CHOOSE_PILE
        else:
            # Players whose colors are absent from the pile are eligible to play next.
            self.eligible_next_players = [p for p in active_players if p.letter not in colors_in_pile]
            if len(self.eligible_next_players) == 1:
                self._set_next_player(self.eligible_next_players[0])
                self.state = GameState.CHOOSE_PILE
            else:
                # Multiple eligible players require an explicit next-player choice.
                self.state = GameState.CHOOSE_NEXT_PLAYER

    def _choose_next_player(self, letter: str):
        # Accept the choice only if that player is currently eligible.
        if any(p.letter == letter for p in self.eligible_next_players):
            self._set_next_player(next(p for p in self.players if p.letter == letter))
            return True
        return False

    def _set_next_player(self, player: Player):
        self.current_player_index = self.players.index(player)
        # Preserve turn order so play can return to an earlier player after elimination.
        self.turn_history.append(player)
        self._check_player_elimination()

    def _check_player_elimination(self):
        # Eliminate chipless players until an active player with chips is reached.
        while (sum(self._current_player().chips.values()) == 0 and not self._current_player().eliminated):
            if self._count_active_players() <= 1:
                self.done = True
                return True

            eliminated_player = self._current_player()
            eliminated_player.eliminated = True

            self.turn_history = [player for player in self.turn_history if player != eliminated_player]

            if self.turn_history:
                self.current_player_index = self.players.index(self.turn_history[-1])
            else:
                active_players = [i for i, player in enumerate(self.players) if not player.eliminated]

                if not active_players:
                    self.done = True
                    return True
                
                self.current_player_index = active_players[0]

        return False

    def _eliminate_chip(self, chip_letter: str):
        captured_pile = self.piles[self.last_played_pile]
        # Only a chip actually present in the captured pile can be eliminated.
        if chip_letter in captured_pile:
            player = next((p for p in self.players if p.letter == chip_letter), None,)
            # Record the selected chip as permanently removed from its owner.
            player.dead_chips += 1
            # Transfer the captured pile into the capturing player's hand.
            for chip in captured_pile:
                self._current_player().chips[chip] += 1
            # Remove the selected chip instead of keeping it after the capture.
            self._current_player().chips[chip_letter] -= 1
            # Clear the captured pile and begin the next turn.
            self.piles[self.last_played_pile] = []
            self.state = GameState.CHOOSE_PILE
            return True
        # The chip being eliminated is not in the pile
        return False

    def _count_active_players(self):
        return sum(1 for player in self.players if not player.eliminated)

    def is_game_over(self):
        return self._count_active_players() <= 1

    def render(self):
        pass

    def close(self):
        pygame.quit()