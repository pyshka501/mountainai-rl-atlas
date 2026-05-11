"""Blackjack (21) environment for tabular RL.

State space: (player_sum, dealer_card, usable_ace)
  - player_sum : 4–21   → 18 values
  - dealer_card: 1–10   → 10 values  (Ace = 1, face cards = 10)
  - usable_ace : False/True → 2 values
  Total: 18 × 10 × 2 = 360 states

Actions: 0 = stick, 1 = hit

Rewards: win +1, draw 0, loss −1.
Episodes are short (average ~2–5 steps) which makes Monte Carlo ideal.

Compatible with: SARSA, Q-Learning, Monte Carlo, DQN.
NOT compatible with: Value Iteration, Policy Iteration, TD(0)
  (stochastic transitions — model_step raises NotImplementedError).
"""
from __future__ import annotations

import random


class BlackjackEnv:
    """Blackjack (Sutton & Barto, Example 5.1) with tabular state encoding."""

    env_type = "blackjack"
    name = "Blackjack"

    _N_PLAYER = 18   # player sums 4–21
    _N_DEALER = 10   # dealer showing 1–10
    _N_ACE = 2       # usable ace False/True

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)
        self._player_hand: list[int] = []
        self._dealer_hand: list[int] = []
        self._current_state = 0
        self._current_trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return self._N_PLAYER * self._N_DEALER * self._N_ACE

    @property
    def action_count(self) -> int:
        return 2  # 0 = stick, 1 = hit

    # ── Card helpers ─────────────────────────────────────────────────────────

    def _draw_card(self) -> int:
        """Draw a random card value (Ace=1, face cards=10)."""
        return min(self._rng.randint(1, 13), 10)

    @staticmethod
    def _hand_value(hand: list[int]) -> tuple[int, bool]:
        """Return (total, usable_ace) for a hand."""
        total = sum(hand)
        has_ace = 1 in hand
        if has_ace and total + 10 <= 21:
            return total + 10, True
        return total, False

    # ── State encoding ───────────────────────────────────────────────────────

    def _encode(self, player_sum: int, dealer_card: int, usable_ace: bool) -> int:
        ps = max(0, min(self._N_PLAYER - 1, player_sum - 4))
        dc = max(0, min(self._N_DEALER - 1, dealer_card - 1))
        ua = int(usable_ace)
        return ps * self._N_DEALER * self._N_ACE + dc * self._N_ACE + ua

    def _decode(self, state: int) -> tuple[int, int, bool]:
        ua = state % self._N_ACE
        dc = (state // self._N_ACE) % self._N_DEALER
        ps = state // (self._N_DEALER * self._N_ACE)
        return ps + 4, dc + 1, bool(ua)

    # ── Gym-style interface ──────────────────────────────────────────────────

    def reset(self) -> int:
        self._player_hand = [self._draw_card(), self._draw_card()]
        self._dealer_hand = [self._draw_card()]

        player_sum, usable_ace = self._hand_value(self._player_hand)
        player_sum = max(4, min(21, player_sum))
        dealer_card = self._dealer_hand[0]

        state = self._encode(player_sum, dealer_card, usable_ace)
        self._current_state = state
        self._current_trajectory = [state]
        self._visit_counts[state] += 1
        return state

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        player_sum, usable_ace = self._hand_value(self._player_hand)
        dealer_card = self._dealer_hand[0]

        if action == 1:  # Hit
            self._player_hand.append(self._draw_card())
            new_sum, new_ace = self._hand_value(self._player_hand)

            if new_sum > 21:  # Bust
                terminated = True
                reward = -1.0
                new_sum = max(4, min(21, new_sum))
            else:
                terminated = False
                reward = 0.0

            state = self._encode(new_sum, dealer_card, new_ace)

        else:  # Stick — dealer plays
            dealer_hand = list(self._dealer_hand)
            while True:
                ds, _ = self._hand_value(dealer_hand)
                if ds >= 17:
                    break
                dealer_hand.append(self._draw_card())

            dealer_final, _ = self._hand_value(dealer_hand)

            if dealer_final > 21 or player_sum > dealer_final:
                reward = 1.0
            elif player_sum == dealer_final:
                reward = 0.0
            else:
                reward = -1.0

            terminated = True
            state = self._current_state

        self._current_state = state
        self._current_trajectory.append(state)
        self._visit_counts[state] += 1
        return state, reward, terminated, False, {}

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        raise NotImplementedError(
            "Blackjack is stochastic — model-based methods are not supported. "
            "Use SARSA, Q-Learning, Monte Carlo, or DQN."
        )

    def is_terminal(self, state: int) -> bool:
        """Termination is action-driven (stick always terminates)."""
        return False

    # ── Visualization support ─────────────────────────────────────────────────

    def _state_info_table(self) -> list[dict]:
        """All 360 states with decoded labels for strategy-table rendering."""
        return [
            {
                "state": s,
                "player_sum": ps,
                "dealer_card": dc,
                "usable_ace": ua,
            }
            for s in range(self.state_count)
            for ps, dc, ua in [self._decode(s)]
        ]

    def render_state(self) -> dict:
        player_sum, usable_ace = (
            self._hand_value(self._player_hand) if self._player_hand else (0, False)
        )
        return {
            "env_type": "blackjack",
            "player_hand": list(self._player_hand),
            "dealer_card": self._dealer_hand[0] if self._dealer_hand else 0,
            "player_sum": player_sum,
            "usable_ace": usable_ace,
            "state_info": self._state_info_table(),
            "state_count": self.state_count,
            "action_count": self.action_count,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
