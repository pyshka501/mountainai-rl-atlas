"""Jack's Car Rental environment (Sutton & Barto, Example 4.2 / Книга, раздел 4.8).

Jack manages two car-rental locations A and B. Each location has up to ``MAX_CARS`` cars.
At the end of each day, Jack may move up to ``MAX_MOVE`` cars overnight between locations
(positive action = A→B). The next day, customers request rentals and return cars according
to independent Poisson processes:

    Location A:  rentals ~ Poisson(3),  returns ~ Poisson(3)
    Location B:  rentals ~ Poisson(4),  returns ~ Poisson(2)

Each rented car earns $10. Each car moved overnight costs $2.

State:    (n_A, n_B) ∈ {0,…,20}²        → 441 tabular states
Action:   a ∈ {-5,…,5}                  → 11 actions  (positive = A→B)

Reward / transition model.  ``step`` samples from the Poisson processes for live
simulation. ``model_step`` returns the deterministic *expected* transition
(rentals/returns replaced by their Poisson means) so that the classical
Value-Iteration / Policy-Iteration adapters keep working: this is the
"deterministic approximation" formulation common in introductory DP exercises.

Compatible with: every adapter (VI, PI, TD(0), SARSA, Q-Learning, MC, DQN).
"""
from __future__ import annotations

import math
import random


class JacksCarRentalEnv:
    """Jack's Car Rental — canonical Policy-Iteration example."""

    env_type = "car-rental"
    name = "JacksCarRental"

    MAX_CARS = 20
    MAX_MOVE = 5
    RENT_REWARD = 10.0
    MOVE_COST = 2.0

    LAMBDA_RENT_A = 3.0
    LAMBDA_RETURN_A = 3.0
    LAMBDA_RENT_B = 4.0
    LAMBDA_RETURN_B = 2.0

    EPISODE_LEN = 100  # days per episode for sampled rollouts

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)
        self._n_a = self.MAX_CARS // 2
        self._n_b = self.MAX_CARS // 2
        self._day = 0
        self._current_trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return (self.MAX_CARS + 1) ** 2

    @property
    def action_count(self) -> int:
        return 2 * self.MAX_MOVE + 1  # -5,…,+5

    # ── State encoding ────────────────────────────────────────────────────────

    def _encode(self, n_a: int, n_b: int) -> int:
        n_a = max(0, min(self.MAX_CARS, n_a))
        n_b = max(0, min(self.MAX_CARS, n_b))
        return n_a * (self.MAX_CARS + 1) + n_b

    def _decode(self, state: int) -> tuple[int, int]:
        n_a = state // (self.MAX_CARS + 1)
        n_b = state % (self.MAX_CARS + 1)
        return n_a, n_b

    def _action_to_shift(self, action: int) -> int:
        return action - self.MAX_MOVE  # 0..10 → -5..+5

    # ── Sampled step (full stochastic Poisson dynamics) ───────────────────────

    def reset(self) -> int:
        self._n_a = self.MAX_CARS // 2
        self._n_b = self.MAX_CARS // 2
        self._day = 0
        state = self._encode(self._n_a, self._n_b)
        self._current_trajectory = [state]
        self._visit_counts[state] += 1
        return state

    def _poisson(self, lam: float) -> int:
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= self._rng.random()
            if p <= L:
                return k - 1

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        shift = self._action_to_shift(action)

        # Overnight movement (clamped to inventory)
        moved = max(-self._n_b, min(self._n_a, shift))
        self._n_a -= moved
        self._n_b += moved
        move_cost = self.MOVE_COST * abs(moved)

        # Day's rentals (limited by inventory)
        req_a = self._poisson(self.LAMBDA_RENT_A)
        req_b = self._poisson(self.LAMBDA_RENT_B)
        rented_a = min(self._n_a, req_a)
        rented_b = min(self._n_b, req_b)
        self._n_a -= rented_a
        self._n_b -= rented_b
        rent_reward = self.RENT_REWARD * (rented_a + rented_b)

        # End-of-day returns
        ret_a = self._poisson(self.LAMBDA_RETURN_A)
        ret_b = self._poisson(self.LAMBDA_RETURN_B)
        self._n_a = min(self.MAX_CARS, self._n_a + ret_a)
        self._n_b = min(self.MAX_CARS, self._n_b + ret_b)

        reward = rent_reward - move_cost
        self._day += 1
        terminated = self._day >= self.EPISODE_LEN

        state = self._encode(self._n_a, self._n_b)
        self._current_trajectory.append(state)
        self._visit_counts[state] += 1
        return state, reward, terminated, False, {
            "rented_a": rented_a,
            "rented_b": rented_b,
            "moved": moved,
            "day": self._day,
        }

    # ── Deterministic model step (Poisson means) ──────────────────────────────

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        """Approximate transition using Poisson means.

        Rentals/returns are replaced by their expectations, giving a deterministic
        next state. Sufficient for didactic VI/PI demonstrations on the 441-state
        MDP.
        """
        n_a, n_b = self._decode(state)
        shift = self._action_to_shift(action)
        moved = max(-n_b, min(n_a, shift))
        n_a -= moved
        n_b += moved
        move_cost = self.MOVE_COST * abs(moved)

        rented_a = min(n_a, self.LAMBDA_RENT_A)
        rented_b = min(n_b, self.LAMBDA_RENT_B)
        n_a -= rented_a
        n_b -= rented_b
        rent_reward = self.RENT_REWARD * (rented_a + rented_b)

        n_a = min(self.MAX_CARS, n_a + self.LAMBDA_RETURN_A)
        n_b = min(self.MAX_CARS, n_b + self.LAMBDA_RETURN_B)

        # Round to integers for tabular encoding
        next_state = self._encode(int(round(n_a)), int(round(n_b)))
        reward = rent_reward - move_cost
        return next_state, reward, False  # Non-episodic for VI/PI

    def is_terminal(self, state: int) -> bool:
        return False

    # ── Visualization ─────────────────────────────────────────────────────────

    def render_state(self) -> dict:
        return {
            "env_type": "car-rental",
            "n_a": self._n_a,
            "n_b": self._n_b,
            "day": self._day,
            "max_cars": self.MAX_CARS,
            "max_move": self.MAX_MOVE,
            "state": self._encode(self._n_a, self._n_b),
            "state_count": self.state_count,
            "action_count": self.action_count,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
