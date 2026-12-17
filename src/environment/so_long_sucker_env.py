import gymnasium as gym
from enum import Enum
import numpy as np


class GameState(Enum):
    CHOOSE_PILE = 0
    CHOOSE_CHIP = 1
    CHOOSE_NEXT_PLAYER = 2
    ELIMINATE_CHIP = 3


class Player:
    def __init__(self, letter, max_chips, player_letters):
        self.letter = letter
        self.chips = {l: max_chips if l == letter else 0 for l in player_letters}
        self.reward = 0
        self.dead_chips = 0
        self.eliminated = False


    def has_only_one_chip_type(self):
        return sum(1 for count in self.chips.values() if count > 0) == 1


    def get_only_chip_type(self):
        return next(letter for letter, count in self.chips.items() if count > 0)


    def count_total_chips(self):
        return sum(self.chips.values())


class SoLongSuckerEnv(gym.Env):
    """
    Turn-based multi-agent reinforcement learning environment
    for the simplified So Long Sucker game.

    The environment manages four players, their chip inventories,
    shared piles, turn assignments, captures, and eliminations.

    Only one player selects an action at each environment step.

    Observation Space:
        A fixed-length NumPy array representing the shared
        game state.

    Action Space:
        Discrete actions representing pile selection,
        chip selection, next-player selection, or chip
        elimination, depending on the current game phase.

    Rewards:
        A dictionary mapping each player's identifier to
        their reward for the current transition.

    Termination:
        Occurs when only one player remains in the game.

    Truncation:
        Occurs when the configured maximum number of
        environment steps has been reached.

    Note:
        This environment uses a custom multi-agent reward
        interface rather than Gymnasium's standard scalar
        reward interface.
    """

    
    def __init__(self, max_steps=None, expanded_observation=False):
        super().__init__()

        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.max_steps = max_steps
        self.done = False
        self.truncated = False

        self.PLAYER_LETTERS = ["A", "B", "C", "D"]
        self.NUM_PLAYERS = 4
        self.MAX_CHIPS = 5
        self.NUM_PILES = 6

        self.action_space = gym.spaces.Discrete(self.NUM_PLAYERS + self.NUM_PILES)

        self.expanded_observation = expanded_observation
        self.max_pile_size = self.MAX_CHIPS * self.NUM_PLAYERS

        self.observation_size = (
            self.NUM_PILES * self.NUM_PLAYERS * self.max_pile_size
            + self.NUM_PLAYERS * self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + len(GameState)
            + 1
        )

        if self.expanded_observation:
            self.observation_size += (
                self.NUM_PILES
                + self.NUM_PLAYERS * 3
            )

        self.observation_space = gym.spaces.Box(
            low=0,
            high=np.iinfo(np.int32).max,
            shape=(self.observation_size,),
            dtype=np.int32
        )


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.players = [Player(letter, self.MAX_CHIPS, self.PLAYER_LETTERS) for letter in self.PLAYER_LETTERS]
        self.current_player_index = int(self.np_random.integers(0, self.NUM_PLAYERS))    
        self.piles = [[] for _ in range(self.NUM_PILES)]
        self.current_state = GameState.CHOOSE_PILE
        self.last_played_pile = None
        self.turn_history = [self._current_player()]
        self.eligible_next_players = []
        self.done = False
        self.truncated = False
        self.elapsed_steps = 0

        self.total_actions = 0
        self.illegal_actions = 0
        self.player_illegal_actions = {letter: 0 for letter in self.PLAYER_LETTERS}
        self.phase_illegal_actions = {state.name: 0 for state in GameState}
        self.winner = None
        self.eliminated_players = 0

        observation = self._get_obs()
        info = self._get_info()

        return observation, info


    def step(self, action):
        step_rewards = {player.letter: 0.0 for player in self.players}

        if self.done or self.truncated:
            return self._get_obs(), step_rewards, self.done, self.truncated, self._get_info()

        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise TypeError("Action must be an integer.")

        action = int(action)

        acting_player = self._current_player()
        acting_phase = self.current_state.name
        
        action_mask = self.get_action_mask()        
        is_legal_action = 0 <= action < self.action_space.n and bool(action_mask[action])

        self.total_actions += 1
        self.elapsed_steps += 1

        if not is_legal_action:
            self.illegal_actions += 1
            self.player_illegal_actions[acting_player.letter] += 1
            self.phase_illegal_actions[acting_phase] += 1

            step_rewards[acting_player.letter] -= 5.0
        else:
            reward = self._execute_action(action)
            step_rewards[acting_player.letter] += reward

        if self._is_game_over():
            self.done = True

            winner = next((player for player in self.players if not player.eliminated), None)
            if winner is not None:
                self.winner = winner.letter
                step_rewards[winner.letter] += 15.0

        self.truncated = not self.done and self.max_steps is not None and self.elapsed_steps >= self.max_steps
        
        self.eliminated_players = sum(player.eliminated for player in self.players)

        info = self._get_info()
        info.update({
            "acting_player": acting_player.letter,
            "acting_phase": acting_phase,
            "action": action,
            "is_legal": is_legal_action,
            "terminated": self.done,
            "truncated": self.truncated
        })

        return self._get_obs(), step_rewards, self.done, self.truncated, info


    def _execute_action(self, action):
        reward = self.scale_reward_by_steps(5.0, self.MAX_CHIPS, self.elapsed_steps)

        if self.current_state == GameState.CHOOSE_PILE:
            self.last_played_pile = action

            player = self._current_player()

            if player.has_only_one_chip_type():
                success = self._play_chip(self.last_played_pile, player.get_only_chip_type())
            else:
                self.current_state = GameState.CHOOSE_CHIP
                return 0.0
        elif self.current_state == GameState.CHOOSE_CHIP:
            chip_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]
            success = self._play_chip(self.last_played_pile, chip_letter)
        elif self.current_state == GameState.CHOOSE_NEXT_PLAYER:
            next_player_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]
            success = self._choose_next_player(next_player_letter)
            if success:
                self.current_state = GameState.CHOOSE_PILE
        elif self.current_state == GameState.ELIMINATE_CHIP:
            chip_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]
            success = self._eliminate_chip(chip_letter)
        else:
            raise ValueError(f"The game state {self.current_state} is not valid.")

        if not success:
            raise RuntimeError("An action marked as legal failed during execution.")

        return reward

    def get_phase_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)

        if self.done:
            return mask

        if self.current_state == GameState.CHOOSE_PILE:
            mask[:self.NUM_PILES] = True
        else:
            mask[self.NUM_PILES:] = True

        return mask
        
    
    def get_action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)

        if self.done:
            return mask

        if self.current_state == GameState.CHOOSE_PILE:
            if self._current_player().count_total_chips() > 0:
                mask[:self.NUM_PILES] = True
        elif self.current_state == GameState.CHOOSE_CHIP:
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if self._current_player().chips[letter] > 0:
                    mask[self.NUM_PILES + i] = True
        elif self.current_state == GameState.CHOOSE_NEXT_PLAYER:
            for player in self.eligible_next_players:
                mask[self.NUM_PILES + self.PLAYER_LETTERS.index(player.letter)] = True
        elif self.current_state == GameState.ELIMINATE_CHIP:
            captured_pile = self.piles[self.last_played_pile]
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if letter in captured_pile:
                    mask[self.NUM_PILES + i] = True
        else:
            raise ValueError(f"The game state {self.current_state} is not valid.")

        return mask


    @staticmethod
    def scale_reward_by_steps(reward, chip_count, elapsed_steps):
        beta = 50
        alpha = 15 / (chip_count * beta)
        return min(reward, reward / (alpha * elapsed_steps))


    def _get_info(self):
        return {
            "current_player": self._current_player().letter,
            "current_phase": self.current_state.name,
            "action_mask": self.get_action_mask(),
            "phase_mask": self.get_phase_mask(),
            "elapsed_steps": self.elapsed_steps,
            "total_actions": self.total_actions,
            "illegal_actions": self.illegal_actions,
            "eliminated_players": self.eliminated_players,
            "winner": self.winner
        }


    def _get_obs(self):
        observation = np.zeros(self.observation_size, dtype=np.int32)

        offset = 0

        for i, pile in enumerate(self.piles):
            for j, chip in enumerate(pile):
                chip_index = self.PLAYER_LETTERS.index(chip)

                index = (
                    i * self.NUM_PLAYERS * self.max_pile_size
                    + chip_index * self.max_pile_size
                    + j
                )

                observation[index] = 1

        offset = self.NUM_PILES * self.NUM_PLAYERS * self.max_pile_size

        for i, player in enumerate(self.players):
            for j, letter in enumerate(self.PLAYER_LETTERS):
                observation[offset + i * self.NUM_PLAYERS + j] = player.chips[letter]

        offset += self.NUM_PLAYERS * self.NUM_PLAYERS

        for i, player in enumerate(self.players):
            observation[offset + i] = player.dead_chips

        offset += self.NUM_PLAYERS

        observation[offset + self.current_player_index] = 1

        offset += self.NUM_PLAYERS

        observation[offset + self.current_state.value] = 1

        offset += len(GameState)

        observation[offset] = self.elapsed_steps

        offset += 1

        if self.expanded_observation:
            self._encode_additional_features(observation, offset)

        return observation

    def _encode_additional_features(self, observation, offset):
        if self.last_played_pile is not None:
            observation[offset + self.last_played_pile] = 1

        offset += self.NUM_PILES

        for i, player in enumerate(self.players):
            observation[offset + i] = int(player.eliminated)

        offset += self.NUM_PLAYERS

        if self.current_state == GameState.CHOOSE_NEXT_PLAYER:
            for player in self.eligible_next_players:
                index = self.PLAYER_LETTERS.index(player.letter)
                observation[offset + index] = 1

        offset += self.NUM_PLAYERS

        seen = set()
        rank = 1

        for player in reversed(self.turn_history):
            if player.eliminated and player.letter in seen:
                continue

            index = self.PLAYER_LETTERS.index(player.letter)

            observation[offset + index] = rank
            seen.add(player.letter)
            rank += 1

    def _current_player(self):
        return self.players[self.current_player_index]


    def _get_player_by_letter(self, letter):
        return next((player for player in self.players if player.letter == letter), None)


    def _check_capture(self, pile):
        played_pile = self.piles[pile]
        return len(played_pile) > 1 and played_pile[-1] == played_pile[-2]


    def _handle_player_elimination(self):
        while(sum(self._current_player().chips.values()) == 0 and not self._current_player().eliminated):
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

                self.current_player_index = int(self.np_random.choice(active_players))

        return False


    def _set_next_player(self, player):
        self.current_player_index = self.players.index(player)
        self.turn_history.append(player)
        self._handle_player_elimination()


    def _choose_next_player(self, letter):
        if any(p.letter == letter for p in self.eligible_next_players):
            self._set_next_player(next(p for p in self.players if p.letter == letter))
            return True
        return False


    def _determine_next_players(self):
        played_pile = self.piles[self.last_played_pile]
        active_players = [p for p in self.players if not p.eliminated]
        active_player_letters = [p.letter for p in active_players]

        letters_in_pile = [l for l in set(played_pile) if not next(player.eliminated for player in self.players if player.letter == l)]

        if sorted(letters_in_pile) == sorted(active_player_letters):
            last_appearances = {l: len(played_pile) - 1 - played_pile[::-1].index(l) for l in letters_in_pile}
            next_player_letter = min(last_appearances, key=last_appearances.get)
            self._set_next_player(next(p for p in active_players if p.letter == next_player_letter))
            self.current_state = GameState.CHOOSE_PILE
        else:
            self.eligible_next_players = [p for p in active_players if p.letter not in letters_in_pile]
            if len(self.eligible_next_players) == 1:
                self._set_next_player(self.eligible_next_players[0])
                self.current_state = GameState.CHOOSE_PILE
            else:
                self.current_state = GameState.CHOOSE_NEXT_PLAYER


    def _play_chip(self, pile, chip_letter):
        if 0 <= pile < self.NUM_PILES and self._current_player().chips[chip_letter] > 0:
            self.piles[pile].append(chip_letter)
            self._current_player().chips[chip_letter] -= 1
            self.last_played_pile = pile

            if self._check_capture(pile):
                benefitting_player = self._get_player_by_letter(chip_letter)

                if benefitting_player is not None and not benefitting_player.eliminated:
                    self.current_player_index = self.players.index(benefitting_player)
                    self.turn_history.append(benefitting_player)
                    self.current_state = GameState.ELIMINATE_CHIP
                else:
                    for chip in self.piles[self.last_played_pile]:
                        player = self._get_player_by_letter(chip)
                        if player is not None:
                            player.dead_chips += 1

                    self.piles[self.last_played_pile] = []
                    if self._current_player().count_total_chips() == 0:
                        self._handle_player_elimination()
                    
                    self.current_state = GameState.CHOOSE_PILE
            else:
                self._determine_next_players()
            
            return True
        return False


    def _eliminate_chip(self, chip_letter):
        captured_pile = self.piles[self.last_played_pile]

        if chip_letter in captured_pile:
            player = self._get_player_by_letter(chip_letter)
            player.dead_chips += 1

            for chip in captured_pile:
                self._current_player().chips[chip] += 1
            self._current_player().chips[chip_letter] -= 1

            self.piles[self.last_played_pile] = []
            self.current_state = GameState.CHOOSE_PILE

            return True
        return False


    def _count_active_players(self):
        return sum(1 for player in self.players if not player.eliminated)


    def _is_game_over(self):
        return self._count_active_players() <= 1