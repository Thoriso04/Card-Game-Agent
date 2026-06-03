import random
from env import is_power_card, SUITS


class RandomAgent:
    """
    Baseline agent: always picks a uniformly random legal action.
    Used as the weakest benchmark for comparison.
    """
    def select_action(self, state, legal_actions, hand=None, top_card=None):
        return random.choice(legal_actions)


class HeuristicAgent:
    """
    Rule-based agent following a priority strategy:
    1. Play Joker or 2 if opponent has 1 card (block win)
    2. Play Joker if available
    3. Play a 2 to force opponent to draw
    4. Play a 7 to skip
    5. Play any matching non-power card
    6. Otherwise draw
    Never ends on a power card.
    """
    def select_action(self, state, legal_actions, hand=None, top_card=None):
        if hand is None or 54 in legal_actions and len(legal_actions) == 1:
            return 54  # forced draw

        playable = [a for a in legal_actions if a != 54]
        if not playable:
            return 54

        # Safety: never end on a power card
        if len(hand) == 1:
            safe = [a for a in playable if not is_power_card(hand[a])]
            if not safe:
                return 54
            playable = safe

        # Priority 1: block if opponent likely has 1 card — play Joker or 2
        jokers = [a for a in playable if hand[a].rank == 'Joker']
        if jokers:
            return jokers[0]

        twos = [a for a in playable if hand[a].rank == '2']
        if twos:
            return twos[0]

        sevens = [a for a in playable if hand[a].rank == '7']
        if sevens:
            return sevens[0]

        eights = [a for a in playable if hand[a].rank == '8']
        if eights:
            return eights[0]

        # Play any non-power card
        non_power = [a for a in playable if not is_power_card(hand[a])]
        if non_power:
            return random.choice(non_power)

        return random.choice(playable)