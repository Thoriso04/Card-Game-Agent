import numpy as np
from itertools import product
import random

# Constants
SUITS = ['hearts', 'diamonds', 'clubs', 'spades']
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
POWER_CARDS = {'2', '7', '8', 'J', 'Q', 'K', 'A', 'Joker'}

# Reward values
REWARD_WIN = 10
REWARD_LOSE = -10
REWARD_PLAY_CARD = 1
REWARD_POWER_FORCE = 2
REWARD_BLOCK_ACE = 1
REWARD_DRAW = -1
REWARD_PENALTY = -2
REWARD_ILLEGAL = -10


class Card:
    """Represents a single playing card."""
    def __init__(self, rank, suit=None):
        self.rank = rank
        self.suit = suit  # None for Jokers

    def __repr__(self):
        return f"{self.rank}{'_' + self.suit if self.suit else ''}"

    def __eq__(self, other):
        return self.rank == other.rank and self.suit == other.suit


def build_deck():
    """Build and shuffle a standard 52-card deck plus 2 Jokers."""
    deck = [Card(r, s) for r, s in product(RANKS, SUITS)]
    deck += [Card('Joker'), Card('Joker')]
    random.shuffle(deck)
    return deck


def is_power_card(card):
    """Return True if the card is a power card."""
    return card.rank in POWER_CARDS


def can_play(card, top_card, requested_suit=None):
    """
    Determine if a card is a legal play given the top of the discard pile.
    Handles requested suit from an 8 card.
    """
    # Joker is always playable
    if card.rank == 'Joker':
        return True
    # Ace can always block — treated as always playable
    if card.rank == 'A':
        return True
    # If a suit was requested via an 8, must match that suit
    if requested_suit:
        return card.suit == requested_suit or card.rank == top_card.rank
    # Match by rank
    if card.rank == top_card.rank:
        return True
    # Match by suit (Joker on discard has no suit)
    if card.suit and top_card.suit:
        return card.suit == top_card.suit
    return False


class CardGameEnv:
    """
    Card game environment for 2+ players.
    Implements all game rules including power cards, stacking, and penalties.
    """

    def __init__(self, num_players=2):
        self.num_players = num_players
        self.hands = []
        self.draw_pile = []
        self.discard_pile = []
        self.current_player = 0
        self.direction = 1  # 1 = clockwise, -1 = anticlockwise
        self.draw_stack = 0  # pending cards to draw (from 2s / Jokers)
        self.requested_suit = None
        self.done = False
        self.winner = None

    def reset(self):
        """Reset the game and return the initial state for player 0."""
        deck = build_deck()
        self.hands = [deck[i * 8:(i + 1) * 8] for i in range(self.num_players)]
        remaining = deck[self.num_players * 8:]

        # Ensure starting discard card is not a power card
        self.discard_pile = [remaining.pop(0)]
        while is_power_card(self.discard_pile[-1]):
            remaining.append(self.discard_pile.pop())
            random.shuffle(remaining)
            self.discard_pile.append(remaining.pop(0))

        self.draw_pile = remaining
        self.current_player = random.randint(0, self.num_players - 1)
        self.direction = 1
        self.draw_stack = 0
        self.requested_suit = None
        self.done = False
        self.winner = None
        return self._get_state(0)

    def _get_state(self, player_idx):
        """
        Encode the game state from the perspective of a given player.
        Returns a flat float32 numpy array.
        """
        hand_enc = self._encode_cards(self.hands[player_idx])
        top_enc = self._encode_cards([self.discard_pile[-1]])

        suit_enc = np.zeros(4)
        if self.requested_suit:
            suit_enc[SUITS.index(self.requested_suit)] = 1.0

        opp_sizes = []
        for i in range(self.num_players):
            if i != player_idx:
                opp_sizes.append(len(self.hands[i]) / 54.0)

        state = np.concatenate([
            hand_enc,                                    # 54 dims
            top_enc,                                     # 54 dims
            suit_enc,                                    # 4 dims
            [self.draw_stack / 8.0],                     # 1 dim
            [1.0 if self.direction == 1 else 0.0],       # 1 dim
            opp_sizes,                                   # num_players-1 dims
            [len(self.draw_pile) / 54.0]                 # 1 dim
        ])
        return state.astype(np.float32)

    def _encode_cards(self, cards):
        """One-hot encode a list of cards into a 54-dimensional vector."""
        vec = np.zeros(54)
        joker_slots = [52, 53]
        joker_used = 0
        for card in cards:
            if card.rank == 'Joker':
                if joker_used < 2:
                    vec[joker_slots[joker_used]] = 1
                    joker_used += 1
            else:
                r_idx = RANKS.index(card.rank)
                s_idx = SUITS.index(card.suit)
                vec[r_idx * 4 + s_idx] = 1
        return vec

    def get_legal_actions(self, player_idx):
        """
        Return a list of legal action indices for the given player.
        Actions 0-53: play the card at that index in hand (if legal).
        Action 54: draw a card.
        Special: if draw_stack > 0, player must draw unless they can stack.
        """
        hand = self.hands[player_idx]
        top = self.discard_pile[-1]
        legal = []
        one_card_left = len(hand) == 1

        if self.draw_stack > 0:
            # Can only play a 2 or Joker to stack — otherwise must draw
            for i, card in enumerate(hand):
                if card.rank in ('2', 'Joker'):
                    # Cannot end on a power card
                    if one_card_left and is_power_card(card):
                        continue
                    legal.append(i)
            if not legal:
                legal.append(54)  # forced to draw the stack
        else:
            for i, card in enumerate(hand):
                if can_play(card, top, self.requested_suit):
                    # Cannot end on a power card
                    if one_card_left and is_power_card(card):
                        continue
                    legal.append(i)
            if not legal:
                legal.append(54)  # draw a card

        return legal

    def _next_player(self, skip=False):
        """Advance to the next player, optionally skipping one."""
        steps = 2 if skip else 1
        self.current_player = (
            self.current_player + self.direction * steps
        ) % self.num_players

    def _draw_cards(self, player_idx, n):
        """Draw n cards for a player, reshuffling discard if needed."""
        for _ in range(n):
            if not self.draw_pile:
                # Reshuffle discard pile (keep top card)
                top = self.discard_pile.pop()
                self.draw_pile = self.discard_pile[:]
                random.shuffle(self.draw_pile)
                self.discard_pile = [top]
            if self.draw_pile:
                self.hands[player_idx].append(self.draw_pile.pop())

    def step(self, action):
        """
        Apply an action for the current player.
        Returns: (next_state, reward, done, info)
        action: int — card index in hand (0-53) or 54 (draw)
        """
        player = self.current_player
        reward = 0
        info = {'winner': None, 'action_type': ''}

        if self.done:
            return self._get_state(0), 0, True, info

        # --- Action: Draw a card ---
        if action == 54:
            if self.draw_stack > 0:
                self._draw_cards(player, self.draw_stack)
                reward += REWARD_DRAW * self.draw_stack
                self.draw_stack = 0
            else:
                self._draw_cards(player, 1)
                reward += REWARD_DRAW
            self.requested_suit = None
            info['action_type'] = 'draw'
            self._next_player()

        # --- Action: Play a card ---
        else:
            hand = self.hands[player]
            if action >= len(hand):
                # Illegal action index
                reward += REWARD_ILLEGAL
                self._next_player()
                return self._get_state(0), reward, self.done, info

            card = hand[action]
            top = self.discard_pile[-1]

            # Verify legality
            if not can_play(card, top, self.requested_suit):
                reward += REWARD_ILLEGAL
                self._draw_cards(player, 2)
                self._next_player()
                return self._get_state(0), reward, self.done, info

            # Remove card from hand and place on discard
            hand.pop(action)
            self.discard_pile.append(card)
            self.requested_suit = None
            reward += REWARD_PLAY_CARD
            info['action_type'] = 'play'

            # --- Power card effects ---
            if card.rank == '2':
                self.draw_stack += 2
                reward += REWARD_POWER_FORCE
                self._next_player()

            elif card.rank == 'Joker':
                self.draw_stack += 8
                reward += REWARD_POWER_FORCE
                self._next_player()

            elif card.rank == '7':
                self._next_player(skip=True)

            elif card.rank == 'J':
                self.direction *= -1
                self._next_player()

            elif card.rank == '8':
                # Agent requests the suit it holds the most of
                suit_counts = {s: 0 for s in SUITS}
                for c in hand:
                    if c.suit:
                        suit_counts[c.suit] += 1
                self.requested_suit = max(suit_counts, key=suit_counts.get)
                self._next_player()

            elif card.rank == 'A':
                # Block incoming draw stack
                if self.draw_stack > 0:
                    self.draw_stack = 0
                    reward += REWARD_BLOCK_ACE
                self._next_player()

            else:
                self._next_player()

            # --- Check win condition ---
            if len(hand) == 0:
                self.done = True
                self.winner = player
                reward += REWARD_WIN
                info['winner'] = player

        # --- Opponent loses if they run out of cards (shouldn't happen but guard) ---
        for i, h in enumerate(self.hands):
            if i != player and len(h) == 0:
                self.done = True
                self.winner = i
                if i != 0:
                    reward += REWARD_LOSE
                info['winner'] = i

        next_state = self._get_state(0)
        return next_state, reward, self.done, info