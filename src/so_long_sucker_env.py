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
    def __init__(self):
        super().__init__()

        self.PLAYER_LETTERS = ["A", "B", "C", "D"]
        self.NUM_PLAYERS = 4
        self.MAX_CHIPS = 5
        self.NUM_PILES = 6

        self.done = False

        self.action_space = gym.spaces.Discrete(self.NUM_PLAYERS + self.NUM_PILES)

        MAX_PILE_SIZE = self.MAX_CHIPS * self.NUM_PLAYERS
        OBSERVATION_SPACE = (
            self.NUM_PILES * self.NUM_PLAYERS * MAX_PILE_SIZE
            + self.NUM_PLAYERS * self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + len(GameState)
            + 1
        )

        self.observation_space = gym.spaces.Box(low=0, high=np.iinfo(np.int32).max, shape=(OBSERVATION_SPACE,), dtype=np.int32)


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
        if self.done:
            observation = self._get_obs()
            info = self._get_info()
            return observation, 0, self.done, False, info

        acting_player = self._current_player()
        acting_phase = self.current_state.name
        action_mask = self.get_action_mask()
        is_legal_action = action_mask[action] if 0 <= action < len(action_mask) else False

        step_rewards = {player.letter: 0.0 for player in self.players}
        self.total_actions += 1
        if not is_legal_action:
            self.illegal_actions += 1
            self.player_illegal_actions[acting_player.letter] += 1
            self.phase_illegal_actions[acting_phase] += 1

        self.elapsed_steps += 1

        if self.current_state == GameState.CHOOSE_PILE:
            if 0 <= action < self.NUM_PILES:
                self.last_played_pile = action

                if self._current_player().has_only_one_chip_type():
                    if self._play_chip(self.last_played_pile, self._current_player().get_only_chip_type()):
                        reward = self.scale_reward_by_steps(5.0, self.MAX_CHIPS, self.elapsed_steps)
                        acting_player.reward += reward
                    else:
                        acting_player.reward -= 5.0
                else:
                    self.current_state = GameState.CHOOSE_CHIP
            else:
                acting_player.reward -= 5.0
        elif self.current_state == GameState.CHOOSE_CHIP:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                chip_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]

                if self._play_chip(self.last_played_pile, chip_letter):
                    reward = self.scale_reward_by_steps(5.0, self.MAX_CHIPS, self.elapsed_steps)
                    acting_player.reward += reward
                else:
                    acting_player.reward -= 5.0
            else:
                acting_player.reward -= 5.0
        elif self.current_state == GameState.CHOOSE_NEXT_PLAYER:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                next_player_letter = self.PLAYER_LETTERS[action - self.NUM_PILES]

                if self._choose_next_player(next_player_letter):
                    reward = self.scale_reward_by_steps(5.0, self.MAX_CHIPS, self.elapsed_steps)
                    acting_player.reward += reward
                    self.current_state = GameState.CHOOSE_PILE
                else:
                    acting_player.reward -= 5.0
            else:
                acting_player.reward -= 5.0
        elif self.current_state == GameState.ELIMINATE_CHIP:
            if self.NUM_PILES <= action < self.NUM_PILES + self.NUM_PLAYERS:
                chip_to_eliminate = self.PLAYER_LETTERS[action - self.NUM_PILES]

                if self._eliminate_chip(chip_to_eliminate):
                    reward = self.scale_reward_by_steps(5.0, self.MAX_CHIPS, self.elapsed_steps)
                    acting_player.reward += reward
                    self.current_state = GameState.CHOOSE_PILE
                else:
                    acting_player.reward -= 5.0
            else:
                acting_player.reward -= 5.0
        else:
            raise ValueError(f"The game state {self.current_state} is not valid.")

        for player in self.players:
            step_rewards[player.letter] = player.reward
            player.reward = 0.0

        if self._is_game_over():
            self.done = True
            winner = next(player for player in self.players if not player.eliminated)

            if winner:
                self.winner = winner
                step_rewards[winner.letter] += 15.0

        self.eliminated_players = sum(player.eliminated for player in self.players)

        info = {
            "acting_player": acting_player.letter,
            "action": int(action) if isinstance(action, (int, np.integer)) else action,
            "is_legal": is_legal_action,
            "illegal_actions": self.illegal_actions,
            "winner": self.winner
        }

        observation = self._get_obs()

        return observation, step_rewards, self.done, False, info


    def get_action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=np.int32)

        if self.done:
            return mask

        if self.current_state == GameState.CHOOSE_PILE:
            if self._current_player().count_total_chips() > 0:
                mask[:self.NUM_PILES] = 1
        elif self.current_state == GameState.CHOOSE_CHIP:
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if self._current_player().chips[letter] > 0:
                    mask[self.NUM_PILES + i] = 1
        elif self.current_state == GameState.CHOOSE_NEXT_PLAYER:
            for player in self.eligible_next_players:
                mask[self.NUM_PILES + self.PLAYER_LETTERS.index(player.letter)] = 1
        elif self.current_state == GameState.ELIMINATE_CHIP:
            captured_pile = self.piles[self.last_played_pile]
            for i, letter in enumerate(self.PLAYER_LETTERS):
                if letter in captured_pile:
                    mask[self.NUM_PILES + i] = 1
        else:
            raise ValueError(f"The game state {self.current_state} is not valid.")

        return mask


    @staticmethod
    def scale_reward_by_steps(reward, chip_count, elapsed_steps):
        beta = 50
        alpha = 15 / (chip_count * beta)
        return min(reward, reward / (alpha * elapsed_steps))


    def _get_info(self):
        return {}


    def _get_obs(self):
        max_pile_size = self.NUM_PLAYERS * self.MAX_CHIPS
        observation_size = (
            self.NUM_PILES * self.NUM_PLAYERS * max_pile_size
            + self.NUM_PLAYERS * self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + self.NUM_PLAYERS
            + len(GameState)
            + 1
        )

        observation = np.zeros(observation_size, dtype=np.int32)

        for i, pile in enumerate(self.piles):
            for j, chip in enumerate(pile):
                if j < max_pile_size:
                    observation[i * self.NUM_PLAYERS * max_pile_size + self.PLAYER_LETTERS.index(chip) * max_pile_size + j] = 1

        offset = self.NUM_PILES * self.NUM_PLAYERS * max_pile_size
        for i, player in enumerate(self.players):
            for j, letter in enumerate(self.PLAYER_LETTERS):
                observation[offset + i * self.NUM_PLAYERS + j] = player.chips[letter]

        offset += self.NUM_PLAYERS * self.NUM_PLAYERS
        for i, player in enumerate(self.players):
            observation[offset + i] = player.dead_chips

        offset += self.NUM_PLAYERS
        observation[offset + self.current_player_index] = 1

        offset += self.NUM_PLAYERS
        state_index = list(GameState).index(self.current_state)
        observation[offset + state_index] = 1

        offset += len(GameState)
        observation[offset] = self.elapsed_steps

        return observation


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

                self.current_player_index = active_players[0]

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