"""Random Walk environment (Sutton & Barto, Example 6.2 / Книга, раздел 6.1.6).

Five non-terminal states A, B, C, D, E arranged linearly, plus two terminals
L (left of A) and R (right of E). The agent's policy is fixed: at every step
it moves left or right with probability 0.5 — there is nothing to choose. The
*only* non-zero reward is +1 for transitioning to R; every other transition
yields 0. With γ = 1, the true state-values are

    V(A) = 1/6,  V(B) = 2/6,  V(C) = 3/6,  V(D) = 4/6,  V(E) = 5/6,

i.e. the probability of eventually reaching R from each state. The example is
the textbook setting for comparing TD(0) against Monte-Carlo prediction.

State encoding: 0 = L (terminal), 1 = A, 2 = B, 3 = C, 4 = D, 5 = E,
                 6 = R (terminal). 7 states total.

Two actions are provided (0 = left, 1 = right). Actions are not part of the
classical example but are exposed here so that control algorithms (SARSA,
Q-Learning, …) can run on the same environment.
"""
from __future__ import annotations

import random


class RandomWalkEnv:
    """Linear 5-state Markov chain. True V learnable by TD(0) or MC."""

    env_type = "tabular"  # 1D tabular, rendered as a row
    name = "RandomWalk"

    N_STATES = 7  # L, A, B, C, D, E, R
    START_STATE = 3  # C
    LEFT_TERMINAL = 0
    RIGHT_TERMINAL = 6

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)
        self._state = self.START_STATE
        self._current_trajectory: list[int] = []
        self._visit_counts = [0] * self.N_STATES

    @property
    def state_count(self) -> int:
        return self.N_STATES

    @property
    def action_count(self) -> int:
        return 2  # 0 = left, 1 = right

    def reset(self) -> int:
        self._state = self.START_STATE
        self._current_trajectory = [self._state]
        self._visit_counts[self._state] += 1
        return self._state

    def is_terminal(self, state: int) -> bool:
        return state == self.LEFT_TERMINAL or state == self.RIGHT_TERMINAL

    def _deterministic_next(self, state: int, action: int) -> int:
        if action == 0:
            return max(self.LEFT_TERMINAL, state - 1)
        return min(self.RIGHT_TERMINAL, state + 1)

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        next_state = self._deterministic_next(state, action)
        reward = 1.0 if next_state == self.RIGHT_TERMINAL else 0.0
        terminated = self.is_terminal(next_state)
        return next_state, reward, terminated

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        # Classical example uses a random walk policy regardless of the chosen
        # action, but to keep the interface compatible with control algorithms
        # we honor `action` deterministically.
        next_state, reward, terminated = self.model_step(self._state, action)
        self._state = next_state
        self._current_trajectory.append(self._state)
        self._visit_counts[self._state] += 1
        return self._state, reward, terminated, False, {}

    # ── Visualization helpers ─────────────────────────────────────────────────

    def true_values(self) -> list[float]:
        """Analytical V*(s) = s/6 for s ∈ {0,…,6}."""
        return [s / 6.0 for s in range(self.N_STATES)]

    def render_state(self) -> dict:
        return {
            "env_type": "random-walk",
            "state": self._state,
            "n_states": self.N_STATES,
            "labels": ["L", "A", "B", "C", "D", "E", "R"],
            "start_state": self.START_STATE,
            "terminals": [self.LEFT_TERMINAL, self.RIGHT_TERMINAL],
            "true_values": self.true_values(),
            "state_count": self.state_count,
            "action_count": self.action_count,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
