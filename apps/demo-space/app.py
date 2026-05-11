from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field

import numpy as np
import gradio as gr


# ── Grid Environment ──────────────────────────────────────────────────────────


@dataclass
class GridSpec:
    width: int
    height: int
    start_state: int
    goal_states: set[int]
    hole_states: set[int] = field(default_factory=set)
    cliff_states: set[int] = field(default_factory=set)
    wall_states: set[int] = field(default_factory=set)
    step_reward: float = -1.0
    goal_reward: float = 10.0
    hole_reward: float = 0.0
    cliff_reward: float = -100.0
    reset_on_cliff: bool = False


class TabularGridEnv:
    def __init__(self, spec: GridSpec):
        self.spec = spec
        self._agent_state = spec.start_state
        self._trajectory: list[int] = []

    @property
    def state_count(self) -> int:
        return self.spec.width * self.spec.height

    @property
    def action_count(self) -> int:
        return 4

    def reset(self) -> int:
        self._agent_state = self.spec.start_state
        self._trajectory = [self._agent_state]
        return self._agent_state

    def _move(self, state: int, action: int) -> int:
        row, col = divmod(state, self.spec.width)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(self.spec.width - 1, col + 1)
        elif action == 2:
            row = min(self.spec.height - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        next_state = row * self.spec.width + col
        if next_state in self.spec.wall_states:
            return state
        return next_state

    def is_terminal(self, state: int) -> bool:
        return state in self.spec.goal_states or state in self.spec.hole_states

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        next_state = self._move(state, action)
        if next_state in self.spec.goal_states:
            return next_state, self.spec.goal_reward, True
        if next_state in self.spec.hole_states:
            return next_state, self.spec.hole_reward, True
        if next_state in self.spec.cliff_states:
            return next_state, self.spec.cliff_reward, False
        return next_state, self.spec.step_reward, False

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated = self.model_step(self._agent_state, action)
        if next_state in self.spec.cliff_states and self.spec.reset_on_cliff and not terminated:
            self._agent_state = self.spec.start_state
        else:
            self._agent_state = next_state
        self._trajectory.append(self._agent_state)
        return self._agent_state, reward, terminated, False, {}

    def snapshot(self) -> dict:
        return {
            "width": self.spec.width,
            "height": self.spec.height,
            "start_state": self.spec.start_state,
            "goal_states": sorted(self.spec.goal_states),
            "hole_states": sorted(self.spec.hole_states),
            "cliff_states": sorted(self.spec.cliff_states),
            "wall_states": sorted(self.spec.wall_states),
            "trajectory": list(self._trajectory),
        }


class WindyGridEnv(TabularGridEnv):
    """Windy gridworld — wind pushes agent upward by column amount."""

    _WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]

    def _move(self, state: int, action: int) -> int:
        w, h = self.spec.width, self.spec.height
        row, col = divmod(state, w)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(w - 1, col + 1)
        elif action == 2:
            row = min(h - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        row = max(0, row - self._WIND[col])
        return row * w + col


# ── CartPole environment ───────────────────────────────────────────────────────


class CartPoleTabularEnv:
    """Discretized CartPole: continuous physics → 162 tabular states (3×3×6×3)."""

    env_type = "cartpole"
    _GRAVITY = 9.8
    _MASS_CART = 1.0
    _MASS_POLE = 0.1
    _TOTAL_MASS = 1.1
    _POLE_HALF_LEN = 0.5
    _POLE_MASS_LEN = 0.05
    _FORCE_MAG = 10.0
    _TAU = 0.02
    _X_THRESHOLD = 2.4
    _THETA_THRESHOLD = 0.2095
    _POS_BOUNDS = [-0.8, 0.8]
    _VEL_BOUNDS = [-0.5, 0.5]
    _ANG_BOUNDS = [-0.105, -0.042, 0.0, 0.042, 0.105]
    _ANGVEL_BOUNDS = [-0.75, 0.75]
    _N_POS, _N_VEL, _N_ANG, _N_ANGVEL = 3, 3, 6, 3

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._x = self._x_dot = self._theta = self._theta_dot = 0.0
        self._step_count = 0
        self._trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return self._N_POS * self._N_VEL * self._N_ANG * self._N_ANGVEL

    @property
    def action_count(self) -> int:
        return 2

    @staticmethod
    def _digi(val: float, bounds: list[float]) -> int:
        for i, b in enumerate(bounds):
            if val < b:
                return i
        return len(bounds)

    def _encode(self, x: float, xd: float, th: float, thd: float) -> int:
        pb = self._digi(x, self._POS_BOUNDS)
        vb = self._digi(xd, self._VEL_BOUNDS)
        ab = self._digi(th, self._ANG_BOUNDS)
        avb = self._digi(thd, self._ANGVEL_BOUNDS)
        return pb * self._N_VEL * self._N_ANG * self._N_ANGVEL + vb * self._N_ANG * self._N_ANGVEL + ab * self._N_ANGVEL + avb

    def reset(self) -> int:
        self._x = self.rng.uniform(-0.05, 0.05)
        self._x_dot = self.rng.uniform(-0.05, 0.05)
        self._theta = self.rng.uniform(-0.05, 0.05)
        self._theta_dot = self.rng.uniform(-0.05, 0.05)
        self._step_count = 0
        s = self._encode(self._x, self._x_dot, self._theta, self._theta_dot)
        self._trajectory = [s]
        self._visit_counts[s] += 1
        return s

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        force = self._FORCE_MAG if action == 1 else -self._FORCE_MAG
        ct, st = math.cos(self._theta), math.sin(self._theta)
        temp = (force + self._POLE_MASS_LEN * self._theta_dot ** 2 * st) / self._TOTAL_MASS
        th_acc = (self._GRAVITY * st - ct * temp) / (
            self._POLE_HALF_LEN * (4.0 / 3.0 - self._MASS_POLE * ct ** 2 / self._TOTAL_MASS))
        x_acc = temp - self._POLE_MASS_LEN * th_acc * ct / self._TOTAL_MASS
        self._x += self._TAU * self._x_dot
        self._x_dot += self._TAU * x_acc
        self._theta += self._TAU * self._theta_dot
        self._theta_dot += self._TAU * th_acc
        self._step_count += 1
        term = abs(self._x) > self._X_THRESHOLD or abs(self._theta) > self._THETA_THRESHOLD
        reward = 0.0 if term else 1.0
        s = self._encode(self._x, self._x_dot, self._theta, self._theta_dot)
        self._trajectory.append(s)
        self._visit_counts[s] += 1
        return s, reward, term, False, {}

    def is_terminal(self, state: int) -> bool:
        return False

    def snapshot(self) -> dict:
        return {
            "env_type": "cartpole",
            "cart_position": round(self._x, 4),
            "cart_velocity": round(self._x_dot, 4),
            "pole_angle": round(self._theta, 4),
            "pole_angular_velocity": round(self._theta_dot, 4),
            "x_threshold": self._X_THRESHOLD,
            "theta_threshold": self._THETA_THRESHOLD,
            "state_count": self.state_count,
            "action_count": self.action_count,
            "visit_counts": list(self._visit_counts),
            "trajectory": list(self._trajectory),
        }


# ── Blackjack environment ──────────────────────────────────────────────────────


class BlackjackEnv:
    """Sutton & Barto Blackjack (Example 5.1) — 360 tabular states."""

    env_type = "blackjack"
    _N_PLAYER, _N_DEALER, _N_ACE = 18, 10, 2

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._player_hand: list[int] = []
        self._dealer_hand: list[int] = []
        self._current_state = 0
        self._trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return self._N_PLAYER * self._N_DEALER * self._N_ACE

    @property
    def action_count(self) -> int:
        return 2

    def _draw(self) -> int:
        return min(self.rng.randint(1, 13), 10)

    @staticmethod
    def _hand_val(hand: list[int]) -> tuple[int, bool]:
        t = sum(hand)
        ace = 1 in hand
        return (t + 10, True) if ace and t + 10 <= 21 else (t, False)

    def _encode(self, ps: int, dc: int, ua: bool) -> int:
        return (max(0, min(17, ps - 4)) * self._N_DEALER + max(0, min(9, dc - 1))) * self._N_ACE + int(ua)

    def _decode(self, s: int) -> tuple[int, int, bool]:
        ua = s % self._N_ACE
        dc = (s // self._N_ACE) % self._N_DEALER
        ps = s // (self._N_DEALER * self._N_ACE)
        return ps + 4, dc + 1, bool(ua)

    def reset(self) -> int:
        self._player_hand = [self._draw(), self._draw()]
        self._dealer_hand = [self._draw()]
        ps, ua = self._hand_val(self._player_hand)
        state = self._encode(max(4, min(21, ps)), self._dealer_hand[0], ua)
        self._current_state = state
        self._trajectory = [state]
        self._visit_counts[state] += 1
        return state

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        ps, _ua = self._hand_val(self._player_hand)
        dc = self._dealer_hand[0]
        if action == 1:  # Hit
            self._player_hand.append(self._draw())
            new_ps, new_ua = self._hand_val(self._player_hand)
            if new_ps > 21:
                state = self._encode(max(4, min(21, new_ps)), dc, new_ua)
                self._current_state = state
                self._trajectory.append(state)
                self._visit_counts[state] += 1
                return state, -1.0, True, False, {}
            state = self._encode(new_ps, dc, new_ua)
            self._current_state = state
            self._trajectory.append(state)
            self._visit_counts[state] += 1
            return state, 0.0, False, False, {}
        else:  # Stick
            dh = list(self._dealer_hand)
            while True:
                ds, _ = self._hand_val(dh)
                if ds >= 17:
                    break
                dh.append(self._draw())
            ds, _ = self._hand_val(dh)
            reward = 1.0 if (ds > 21 or ps > ds) else (0.0 if ps == ds else -1.0)
            state = self._current_state
            self._trajectory.append(state)
            self._visit_counts[state] += 1
            return state, reward, True, False, {}

    def is_terminal(self, state: int) -> bool:
        return False

    def _state_info(self) -> list[dict]:
        return [{"state": s, "player_sum": ps, "dealer_card": dc, "usable_ace": ua}
                for s in range(self.state_count)
                for ps, dc, ua in [self._decode(s)]]

    def snapshot(self) -> dict:
        ps, ua = self._hand_val(self._player_hand) if self._player_hand else (0, False)
        return {
            "env_type": "blackjack",
            "player_hand": list(self._player_hand),
            "dealer_card": self._dealer_hand[0] if self._dealer_hand else 0,
            "player_sum": ps,
            "usable_ace": ua,
            "state_info": self._state_info(),
            "state_count": self.state_count,
            "action_count": self.action_count,
            "visit_counts": list(self._visit_counts),
            "trajectory": list(self._trajectory),
        }


# ── Jack's Car Rental (Книга, раздел 4.8 / Sutton & Barto Example 4.2) ────────


class JacksCarRentalEnv:
    """Two-location car rental. 441 states × 11 actions. Canonical Policy-Iteration example."""

    env_type = "car-rental"
    MAX_CARS = 20
    MAX_MOVE = 5
    RENT_REWARD = 10.0
    MOVE_COST = 2.0
    LAMBDA_RENT_A = 3.0
    LAMBDA_RETURN_A = 3.0
    LAMBDA_RENT_B = 4.0
    LAMBDA_RETURN_B = 2.0
    EPISODE_LEN = 100

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._n_a = self.MAX_CARS // 2
        self._n_b = self.MAX_CARS // 2
        self._day = 0
        self._trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return (self.MAX_CARS + 1) ** 2

    @property
    def action_count(self) -> int:
        return 2 * self.MAX_MOVE + 1

    def _encode(self, n_a: int, n_b: int) -> int:
        n_a = max(0, min(self.MAX_CARS, n_a))
        n_b = max(0, min(self.MAX_CARS, n_b))
        return n_a * (self.MAX_CARS + 1) + n_b

    def _decode(self, s: int) -> tuple[int, int]:
        return s // (self.MAX_CARS + 1), s % (self.MAX_CARS + 1)

    def _shift(self, action: int) -> int:
        return action - self.MAX_MOVE

    def _poisson(self, lam: float) -> int:
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            k += 1
            p *= self.rng.random()
            if p <= L:
                return k - 1

    def reset(self) -> int:
        self._n_a = self.MAX_CARS // 2
        self._n_b = self.MAX_CARS // 2
        self._day = 0
        s = self._encode(self._n_a, self._n_b)
        self._trajectory = [s]
        self._visit_counts[s] += 1
        return s

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        shift = self._shift(action)
        moved = max(-self._n_b, min(self._n_a, shift))
        self._n_a -= moved
        self._n_b += moved
        cost = self.MOVE_COST * abs(moved)

        rented_a = min(self._n_a, self._poisson(self.LAMBDA_RENT_A))
        rented_b = min(self._n_b, self._poisson(self.LAMBDA_RENT_B))
        self._n_a -= rented_a
        self._n_b -= rented_b
        rev = self.RENT_REWARD * (rented_a + rented_b)

        self._n_a = min(self.MAX_CARS, self._n_a + self._poisson(self.LAMBDA_RETURN_A))
        self._n_b = min(self.MAX_CARS, self._n_b + self._poisson(self.LAMBDA_RETURN_B))

        self._day += 1
        term = self._day >= self.EPISODE_LEN
        s = self._encode(self._n_a, self._n_b)
        self._trajectory.append(s)
        self._visit_counts[s] += 1
        return s, rev - cost, term, False, {}

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        """Deterministic approximation using Poisson means — keeps VI/PI usable."""
        n_a, n_b = self._decode(state)
        shift = self._shift(action)
        moved = max(-n_b, min(n_a, shift))
        n_a -= moved
        n_b += moved
        cost = self.MOVE_COST * abs(moved)
        rented_a = min(n_a, self.LAMBDA_RENT_A)
        rented_b = min(n_b, self.LAMBDA_RENT_B)
        n_a -= rented_a
        n_b -= rented_b
        rev = self.RENT_REWARD * (rented_a + rented_b)
        n_a = min(self.MAX_CARS, n_a + self.LAMBDA_RETURN_A)
        n_b = min(self.MAX_CARS, n_b + self.LAMBDA_RETURN_B)
        return self._encode(int(round(n_a)), int(round(n_b))), rev - cost, False

    def is_terminal(self, state: int) -> bool:
        return False

    def snapshot(self) -> dict:
        return {
            "env_type": "car-rental",
            "n_a": self._n_a,
            "n_b": self._n_b,
            "day": self._day,
            "max_cars": self.MAX_CARS,
            "max_move": self.MAX_MOVE,
            "state_count": self.state_count,
            "action_count": self.action_count,
            "visit_counts": list(self._visit_counts),
            "trajectory": list(self._trajectory),
        }


# ── Random Walk (Книга, раздел 6.1.6 / Sutton & Barto Example 6.2) ────────────


class RandomWalkEnv:
    """5-state linear chain L–A–B–C–D–E–R. True V(s) = s/6. Classic TD vs MC example."""

    env_type = "random-walk"
    N_STATES = 7
    START_STATE = 3
    LEFT_TERMINAL = 0
    RIGHT_TERMINAL = 6
    LABELS = ["L", "A", "B", "C", "D", "E", "R"]

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._state = self.START_STATE
        self._trajectory: list[int] = []
        self._visit_counts = [0] * self.N_STATES

    @property
    def state_count(self) -> int:
        return self.N_STATES

    @property
    def action_count(self) -> int:
        return 2

    def reset(self) -> int:
        self._state = self.START_STATE
        self._trajectory = [self._state]
        self._visit_counts[self._state] += 1
        return self._state

    def is_terminal(self, state: int) -> bool:
        return state in (self.LEFT_TERMINAL, self.RIGHT_TERMINAL)

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        nxt = max(0, state - 1) if action == 0 else min(self.N_STATES - 1, state + 1)
        reward = 1.0 if nxt == self.RIGHT_TERMINAL else 0.0
        return nxt, reward, self.is_terminal(nxt)

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        nxt, r, term = self.model_step(self._state, action)
        self._state = nxt
        self._trajectory.append(self._state)
        self._visit_counts[self._state] += 1
        return self._state, r, term, False, {}

    def true_values(self) -> list[float]:
        return [s / 6.0 for s in range(self.N_STATES)]

    def snapshot(self) -> dict:
        return {
            "env_type": "random-walk",
            "state": self._state,
            "n_states": self.N_STATES,
            "labels": list(self.LABELS),
            "start_state": self.START_STATE,
            "terminals": [self.LEFT_TERMINAL, self.RIGHT_TERMINAL],
            "true_values": self.true_values(),
            "state_count": self.state_count,
            "action_count": self.action_count,
            "visit_counts": list(self._visit_counts),
            "trajectory": list(self._trajectory),
        }


# ── Student MDP (Книга, раздел 3.9) ───────────────────────────────────────────


class StudentMDPEnv:
    """4-state graph MDP (Classes, Pub, Studying, Sleep). V*(Classes)=7 at γ=0.9."""

    env_type = "student-mdp"
    CLASSES, PUB, STUDYING, SLEEP = 0, 1, 2, 3
    LABELS = ["Занятия", "Рутуб", "Учёба", "Сон"]

    _T = {
        0: [("посещать",   2, -2.0), ("отвлечься",  1, -1.0)],
        1: [("выйти",      0, -1.0), ("продолжить", 1, -1.0)],
        2: [("сдать",      3, +10.0), ("учиться ещё", 2, -2.0)],
        3: [("спать",      3,  0.0), ("спать",       3,  0.0)],
    }

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._state = self.CLASSES
        self._step_count = 0
        self._trajectory: list[int] = []
        self._visit_counts = [0] * 4

    @property
    def state_count(self) -> int:
        return 4

    @property
    def action_count(self) -> int:
        return 2

    def reset(self) -> int:
        self._state = self.CLASSES
        self._step_count = 0
        self._trajectory = [self._state]
        self._visit_counts[self._state] += 1
        return self._state

    def is_terminal(self, state: int) -> bool:
        return state == self.SLEEP

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        action = max(0, min(1, action))
        _, nxt, r = self._T[state][action]
        return nxt, r, self.is_terminal(nxt)

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        nxt, r, term = self.model_step(self._state, action)
        self._state = nxt
        self._step_count += 1
        self._trajectory.append(self._state)
        self._visit_counts[self._state] += 1
        return self._state, r, term, False, {}

    def edges(self) -> list[dict]:
        out = []
        for s, ts in self._T.items():
            if s == self.SLEEP:
                continue
            for ai, (lbl, nxt, r) in enumerate(ts):
                out.append({"from": s, "to": nxt, "action": ai, "label": lbl, "reward": r})
        return out

    def snapshot(self) -> dict:
        return {
            "env_type": "student-mdp",
            "state": self._state,
            "labels": list(self.LABELS),
            "edges": self.edges(),
            "terminal_states": [self.SLEEP],
            "state_count": self.state_count,
            "action_count": self.action_count,
            "visit_counts": list(self._visit_counts),
            "trajectory": list(self._trajectory),
        }


# ── Bandit environments and algorithms ────────────────────────────────────────


class StationaryBanditEnv:
    """k-armed stationary Gaussian bandit. True Q*(a) ~ N(0,1), rewards ~ N(Q*(a), 1)."""

    def __init__(self, k: int = 10, seed: int = 42):
        self.k = k
        self.np_rng = np.random.RandomState(seed)
        self.q_star: list[float] = list(self.np_rng.randn(k))
        self.optimal_action: int = int(np.argmax(self.q_star))

    def step(self, action: int) -> float:
        return float(self.np_rng.normal(self.q_star[action], 1.0))


class EpsGreedyBandit:
    """ε-greedy bandit with sample averaging."""

    def __init__(self, k: int, epsilon: float = 0.1, seed: int = 42):
        self.k = k
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q: list[float] = [0.0] * k
        self.n: list[int] = [0] * k

    def select_action(self) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.k)
        return argmax(self.q)

    def update(self, a: int, r: float) -> None:
        self.n[a] += 1
        self.q[a] += (r - self.q[a]) / self.n[a]

    @property
    def q_estimates(self) -> list[float]:
        return self.q


class UCBBandit:
    """UCB1 bandit: select action with highest upper confidence bound."""

    def __init__(self, k: int, c: float = 2.0, seed: int = 42):
        self.k = k
        self.c = c
        self.rng = random.Random(seed)
        self.q: list[float] = [0.0] * k
        self.n: list[int] = [0] * k
        self.t = 0

    def select_action(self) -> int:
        for a in range(self.k):
            if self.n[a] == 0:
                return a
        self.t += 1
        ucb = [self.q[a] + self.c * math.sqrt(math.log(self.t) / self.n[a]) for a in range(self.k)]
        return argmax(ucb)

    def update(self, a: int, r: float) -> None:
        self.n[a] += 1
        self.q[a] += (r - self.q[a]) / self.n[a]

    @property
    def q_estimates(self) -> list[float]:
        return self.q


class GradientBandit:
    """Gradient bandit algorithm with soft-max action preferences and reward baseline."""

    def __init__(self, k: int, alpha: float = 0.1, seed: int = 42):
        self.k = k
        self.alpha = alpha
        self.np_rng = np.random.RandomState(seed)
        self.h: list[float] = [0.0] * k
        self.baseline = 0.0
        self.t = 0

    def _softmax(self) -> list[float]:
        h = np.array(self.h)
        e = np.exp(h - np.max(h))
        return list(e / e.sum())

    def select_action(self) -> int:
        probs = self._softmax()
        return int(self.np_rng.choice(self.k, p=probs))

    def update(self, a: int, r: float) -> None:
        self.t += 1
        self.baseline += (r - self.baseline) / self.t
        probs = self._softmax()
        for i in range(self.k):
            if i == a:
                self.h[i] += self.alpha * (r - self.baseline) * (1 - probs[i])
            else:
                self.h[i] -= self.alpha * (r - self.baseline) * probs[i]

    @property
    def q_estimates(self) -> list[float]:
        return self._softmax()


class ThompsonSamplingBandit:
    """Beta-Bernoulli Thompson Sampling. Rewards binarised: r > 0 → success."""

    def __init__(self, k: int, seed: int = 42):
        self.k = k
        self.np_rng = np.random.RandomState(seed)
        self.alpha: list[float] = [1.0] * k
        self.beta_: list[float] = [1.0] * k

    def select_action(self) -> int:
        samples = [float(self.np_rng.beta(self.alpha[a], self.beta_[a])) for a in range(self.k)]
        return argmax(samples)

    def update(self, a: int, r: float) -> None:
        if r > 0:
            self.alpha[a] += 1.0
        else:
            self.beta_[a] += 1.0

    @property
    def q_estimates(self) -> list[float]:
        return [self.alpha[a] / (self.alpha[a] + self.beta_[a]) for a in range(self.k)]


# ── Environment factory ───────────────────────────────────────────────────────


def make_env(env_id: str):
    if env_id == "gridworld-v1":
        return TabularGridEnv(
            GridSpec(width=5, height=5, start_state=0, goal_states={24},
                     step_reward=-1.0, goal_reward=10.0)
        )
    if env_id == "cliffwalking-v1":
        w = 12
        return TabularGridEnv(
            GridSpec(width=w, height=4, start_state=3 * w,
                     goal_states={3 * w + 11},
                     cliff_states={3 * w + c for c in range(1, 11)},
                     step_reward=-1.0, goal_reward=0.0,
                     cliff_reward=-100.0, reset_on_cliff=True)
        )
    if env_id == "frozenlake-v1":
        w = 4
        return TabularGridEnv(
            GridSpec(width=w, height=4, start_state=0, goal_states={15},
                     hole_states={1 * w + 1, 1 * w + 3, 2 * w + 3, 3 * w + 0},
                     step_reward=0.0, goal_reward=1.0, hole_reward=0.0)
        )
    if env_id == "maze-v1":
        w = 8
        walls = {
            0 * w + 2,
            1 * w + 2, 1 * w + 4, 1 * w + 5,
            2 * w + 4,
            3 * w + 0, 3 * w + 1, 3 * w + 2, 3 * w + 4, 3 * w + 6, 3 * w + 7,
            4 * w + 7,
            5 * w + 2, 5 * w + 3, 5 * w + 5,
            6 * w + 2, 6 * w + 5,
        }
        return TabularGridEnv(
            GridSpec(width=w, height=8, start_state=0, goal_states={63},
                     wall_states=walls, step_reward=-1.0, goal_reward=20.0)
        )
    if env_id == "fourrooms-v1":
        w = 9
        walls: set[int] = set()
        for c in range(w):
            walls.add(0 * w + c)
            walls.add(8 * w + c)
        for r in range(1, 8):
            walls.add(r * w + 0)
            walls.add(r * w + 8)
        for r in range(1, 8):
            if r not in (2, 6):
                walls.add(r * w + 4)
        for c in range(1, 8):
            if c not in (2, 6):
                walls.add(4 * w + c)
        return TabularGridEnv(
            GridSpec(width=w, height=9, start_state=1 * w + 1,
                     goal_states={7 * w + 7}, wall_states=walls,
                     step_reward=-1.0, goal_reward=20.0)
        )
    if env_id == "windy-gridworld-v1":
        w = 10
        env = WindyGridEnv(
            GridSpec(width=w, height=7, start_state=3 * w,
                     goal_states={3 * w + 7},
                     step_reward=-1.0, goal_reward=0.0)
        )
        return env
    if env_id == "cartpole-v1":
        return CartPoleTabularEnv(seed=42)
    if env_id == "blackjack-v1":
        return BlackjackEnv(seed=42)
    if env_id == "car-rental-v1":
        return JacksCarRentalEnv(seed=42)
    if env_id == "random-walk-v1":
        return RandomWalkEnv(seed=42)
    if env_id == "student-mdp-v1":
        return StudentMDPEnv(seed=42)
    raise ValueError(f"Unknown environment: {env_id}")


# ── Helpers ───────────────────────────────────────────────────────────────────


def argmax(values: list[float]) -> int:
    best_i, best_v = 0, values[0]
    for idx, v in enumerate(values[1:], 1):
        if v > best_v:
            best_i, best_v = idx, v
    return best_i


def eps_greedy(values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(values))
    return argmax(values)


def to_arrows(policy: list[int]) -> list[str]:
    m = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    return [m.get(a, "·") for a in policy]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def value_color(value: float, vmin: float, vmax: float) -> str:
    """Diverging red-white-green scale anchored at zero."""
    if vmax <= vmin:
        return "rgb(245,245,245)"
    vrange = vmax - vmin
    zero_pos = clamp(-vmin / vrange, 0.0, 1.0)
    val_pos = clamp((value - vmin) / vrange, 0.0, 1.0)
    if val_pos <= zero_pos:
        t = (zero_pos - val_pos) / max(zero_pos, 1e-9)
        r = min(255, int(248 + t * 7))
        g = max(0, int(248 - t * 210))
        b = max(0, int(248 - t * 215))
    else:
        remaining = 1.0 - zero_pos
        t = (val_pos - zero_pos) / max(remaining, 1e-9)
        r = max(0, int(248 - t * 225))
        g = min(255, int(248 - t * 80))
        b = max(0, int(248 - t * 165))
    return f"rgb({r},{g},{b})"


def compute_optimal_path(policy: list[int], env_state: dict, max_len: int = 300) -> list[int]:
    width = env_state["width"]
    height = env_state["height"]
    start = env_state["start_state"]
    goals = set(env_state["goal_states"])
    holes = set(env_state["hole_states"])
    cliffs = set(env_state["cliff_states"])
    walls = set(env_state.get("wall_states", []))

    path = [start]
    state = start
    visited: set[int] = set()
    for _ in range(max_len):
        if state in goals or state in holes:
            break
        if state in visited:
            break
        visited.add(state)
        action = policy[state] if state < len(policy) else 0
        row, col = divmod(state, width)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(width - 1, col + 1)
        elif action == 2:
            row = min(height - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        next_state = row * width + col
        if next_state == state or next_state in walls:
            break
        if next_state in cliffs:
            path.append(next_state)
            break
        state = next_state
        path.append(state)
    return path


# ── Visualization ─────────────────────────────────────────────────────────────


def build_grid_html(env: dict, policy: list[int], values: list[float], title: str = "Policy / Value Heatmap") -> str:
    width = int(env["width"])
    goals = set(env["goal_states"])
    holes = set(env["hole_states"])
    cliffs = set(env["cliff_states"])
    walls = set(env.get("wall_states", []))
    start = int(env["start_state"])
    trajectory = env.get("trajectory", [])
    agent = trajectory[-1] if trajectory else start

    arrows = to_arrows(policy)
    non_wall_vals = [v for i, v in enumerate(values) if i not in walls]
    vmin = min(non_wall_vals) if non_wall_vals else 0.0
    vmax = max(non_wall_vals) if non_wall_vals else 0.0

    opt_path = compute_optimal_path(policy, env)
    opt_set = set(opt_path)
    opt_idx = {s: i for i, s in enumerate(opt_path)}
    reaches_goal = bool(opt_path) and opt_path[-1] in goals

    cells: list[str] = []
    for state in range(width * int(env["height"])):
        if state in walls:
            cell = (
                "<div style='border-radius:6px;min-height:52px;"
                "background:repeating-linear-gradient(45deg,#c8ccd2,#c8ccd2 3px,#dde1e7 3px,#dde1e7 8px);'>"
                "</div>"
            )
            cells.append(cell)
            continue

        value = values[state] if state < len(values) else 0.0
        arrow = arrows[state] if state < len(arrows) else "·"
        bg = value_color(value, vmin, vmax)

        if state == agent:
            badge, badge_col = "A", "#1a56d6"
        elif state in goals:
            badge, badge_col = "G", "#16a34a"
        elif state == start and state != agent:
            badge, badge_col = "S", "#7c3aed"
        elif state in holes:
            badge, badge_col = "H", "#dc2626"
        elif state in cliffs:
            badge, badge_col = "C", "#ea580c"
        else:
            badge, badge_col = "", "#555"

        path_mark = ""
        if state in opt_set:
            pidx = opt_idx[state]
            path_mark = (
                f"<span style='position:absolute;top:1px;right:2px;"
                f"font-size:8px;color:#2563eb;font-weight:700;'>{pidx}</span>"
            )
            border = "2px solid #2563eb"
        else:
            border = "1px solid #dde4ed"

        if state in goals:
            border = "2px solid #16a34a"
        elif state == start:
            border = "2px solid #7c3aed"

        cell = (
            f"<div style='position:relative;border:{border};border-radius:6px;"
            f"padding:4px 5px;background:{bg};min-height:52px;"
            f"display:flex;flex-direction:column;justify-content:space-between;'>"
            f"{path_mark}"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span style='font-size:8px;color:#aaa;'>s{state}</span>"
            f"<span style='font-size:20px;line-height:1;font-weight:bold;'>{arrow}</span>"
            f"</div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span style='font-size:10px;color:#555;'>{value:.2f}</span>"
            f"<b style='font-size:11px;color:{badge_col};'>{badge}</b>"
            f"</div>"
            f"</div>"
        )
        cells.append(cell)

    grid = "".join(cells)
    path_note = f"{len(opt_path)} steps {'✓' if reaches_goal else '(no goal)'}"
    legend = (
        "<div style='font-size:10px;color:#666;margin-bottom:5px;"
        "display:flex;gap:8px;flex-wrap:wrap;align-items:center;'>"
        "<span><b style='color:#1a56d6'>A</b>=Agent</span>"
        "<span><b style='color:#7c3aed'>S</b>=Start</span>"
        "<span><b style='color:#16a34a'>G</b>=Goal</span>"
        "<span><b style='color:#dc2626'>H</b>=Hole</span>"
        "<span><b style='color:#ea580c'>C</b>=Cliff</span>"
        f"<span style='border:2px solid #2563eb;padding:0 4px;border-radius:3px;'>"
        f"optimal path: {path_note}</span>"
        "</div>"
    )
    color_scale = (
        "<div style='font-size:10px;color:#666;margin-bottom:6px;"
        "display:flex;align-items:center;gap:4px;'>"
        "<span>Value:</span>"
        "<span style='padding:1px 7px;background:rgb(255,38,33);color:#fff;border-radius:3px;'>low</span>"
        "<span>→</span>"
        "<span style='padding:1px 7px;background:#f5f5f5;border:1px solid #ccc;border-radius:3px;'>0</span>"
        "<span>→</span>"
        "<span style='padding:1px 7px;background:rgb(23,168,83);color:#fff;border-radius:3px;'>high</span>"
        "</div>"
    )
    return (
        "<div>"
        f"<h3 style='margin:0 0 5px 0;font-size:14px;'>{title}</h3>"
        f"{legend}{color_scale}"
        f"<div style='display:grid;grid-template-columns:repeat({width},minmax(0,1fr));"
        f"gap:4px;max-width:{width * 100}px;'>{grid}</div>"
        "</div>"
    )


def sparkline(values: list[float], color: str, title: str, compare: list[float] | None = None, compare_color: str = "#7c3aed", compare_label: str = "") -> str:
    if not values:
        return (
            "<div style='padding:8px;border:1px solid #e3e8ee;border-radius:8px;'>"
            f"<b style='font-size:12px;'>{title}</b>"
            "<div style='font-size:11px;color:#999;margin-top:4px;'>No data yet.</div></div>"
        )
    W, H = 380.0, 100.0
    all_v = values + (compare or [])
    vmin, vmax = min(all_v), max(all_v)

    def yp(v: float) -> float:
        if vmax <= vmin:
            return H / 2
        return H - ((v - vmin) / (vmax - vmin)) * (H - 6) - 3

    def make_pts(vals: list[float]) -> str:
        step = W / max(1, len(vals) - 1)
        return " ".join(f"{i * step:.1f},{yp(v):.1f}" for i, v in enumerate(vals))

    pts1 = make_pts(values)
    grad_id = f"g{abs(hash(title)) % 9999}"
    svg = (
        f"<svg viewBox='0 0 {int(W)} {int(H)}' style='width:100%;height:80px;display:block;'>"
        f"<defs><linearGradient id='{grad_id}' x1='0' y1='0' x2='0' y2='1'>"
        f"<stop offset='0%' stop-color='{color}' stop-opacity='0.2'/>"
        f"<stop offset='100%' stop-color='{color}' stop-opacity='0.0'/></linearGradient></defs>"
        f"<polygon fill='url(#{grad_id})' points='0,{H} {pts1} {(len(values)-1)*W/max(1,len(values)-1):.1f},{H}'/>"
        f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{pts1}'/>"
    )
    if compare:
        pts2 = make_pts(compare)
        svg += f"<polyline fill='none' stroke='{compare_color}' stroke-width='2' stroke-dasharray='5,3' points='{pts2}'/>"
    svg += "</svg>"

    legend_html = ""
    if compare:
        legend_html = (
            f"<div style='font-size:10px;margin-bottom:3px;'>"
            f"<span style='color:{color};'>— primary</span>&nbsp;&nbsp;"
            f"<span style='color:{compare_color};'>-- {compare_label}</span></div>"
        )

    return (
        "<div style='padding:8px;border:1px solid #e3e8ee;border-radius:8px;'>"
        f"<b style='font-size:12px;'>{title}</b>"
        f"{legend_html}{svg}"
        f"<div style='font-size:10px;color:#888;'>min={vmin:.3f} · max={vmax:.3f} · last={values[-1]:.3f}</div>"
        "</div>"
    )


def build_curves_html(
    rewards: list[float], lengths: list[int],
    compare_rewards: list[float] | None = None,
    compare_lengths: list[int] | None = None,
    compare_label: str = "Compare",
) -> str:
    r_plot = sparkline(rewards, "#e05c3a", "Episode Reward",
                       compare_rewards, "#7c3aed", compare_label)
    l_plot = sparkline([float(v) for v in lengths], "#3f6fb5", "Episode Length",
                       [float(v) for v in compare_lengths] if compare_lengths else None,
                       "#059669", compare_label)
    return (
        "<div><h3 style='margin:0 0 6px 0;font-size:14px;'>Learning Curves</h3>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;'>"
        f"{r_plot}{l_plot}</div></div>"
    )


def build_trajectory_html(trajectory: list[int]) -> str:
    if not trajectory:
        return "<div style='font-size:11px;color:#999;'>No trajectory recorded.</div>"
    head = trajectory[:100]
    suffix = f" … (+{len(trajectory) - 100} more)" if len(trajectory) > 100 else ""
    path = " → ".join(str(v) for v in head) + suffix
    return (
        "<div><h3 style='margin:0 0 5px 0;font-size:14px;'>Last Episode Trajectory</h3>"
        f"<div style='font-size:10px;color:#888;margin-bottom:3px;'>steps={len(trajectory)}</div>"
        "<div style='font-size:11px;border:1px solid #e3e8ee;border-radius:7px;"
        f"padding:7px;max-height:80px;overflow:auto;'>{path}</div></div>"
    )


# ── CartPole visualization ────────────────────────────────────────────────────


def build_cartpole_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    x = env_state.get("cart_position", 0.0)
    theta = env_state.get("pole_angle", 0.0)
    x_thresh = env_state.get("x_threshold", 2.4)
    theta_thresh = env_state.get("theta_threshold", 0.2095)

    W, H = 420, 200
    ground_y = 160
    cart_w, cart_h = 60, 24
    pole_len = 90
    wheel_r = 8

    cart_x = W / 2 + (x / x_thresh) * (W / 2 - cart_w / 2 - 20)
    pole_top_x = cart_x + pole_len * math.sin(theta)
    pole_top_y = ground_y - cart_h - pole_len * math.cos(theta)

    pct = abs(theta) / theta_thresh
    pole_color = "#ef4444" if pct > 0.8 else ("#f97316" if pct > 0.5 else "#22c55e")
    theta_deg = math.degrees(theta)
    theta_thresh_deg = math.degrees(theta_thresh)

    t_mark1 = W / 2 - (W / 2 - cart_w / 2 - 20)
    t_mark2 = W / 2 + (W / 2 - cart_w / 2 - 20)

    svg = (
        f"<svg viewBox='0 0 {W} {H}' style='width:100%;max-height:200px;background:#f8fafc;"
        f"border:1px solid #e2e8f0;border-radius:8px;display:block;margin-bottom:8px;'>"
        f"<line x1='20' y1='{ground_y + cart_h // 2 + wheel_r}' x2='{W - 20}' y2='{ground_y + cart_h // 2 + wheel_r}' "
        f"stroke='#94a3b8' stroke-width='2'/>"
        f"<line x1='{t_mark1:.1f}' y1='{ground_y - 24}' x2='{t_mark1:.1f}' y2='{ground_y + cart_h // 2 + wheel_r + 4}' "
        f"stroke='#fca5a5' stroke-width='1.5' stroke-dasharray='4 3'/>"
        f"<line x1='{t_mark2:.1f}' y1='{ground_y - 24}' x2='{t_mark2:.1f}' y2='{ground_y + cart_h // 2 + wheel_r + 4}' "
        f"stroke='#fca5a5' stroke-width='1.5' stroke-dasharray='4 3'/>"
        f"<rect x='{cart_x - cart_w / 2:.1f}' y='{ground_y - cart_h}' width='{cart_w}' height='{cart_h}' "
        f"rx='5' fill='#3b82f6' opacity='0.85'/>"
        f"<circle cx='{cart_x - cart_w / 2 + wheel_r + 4:.1f}' cy='{ground_y + wheel_r - 4}' r='{wheel_r}' fill='#1e40af'/>"
        f"<circle cx='{cart_x + cart_w / 2 - wheel_r - 4:.1f}' cy='{ground_y + wheel_r - 4}' r='{wheel_r}' fill='#1e40af'/>"
        f"<line x1='{cart_x:.1f}' y1='{ground_y - cart_h}' x2='{pole_top_x:.1f}' y2='{pole_top_y:.1f}' "
        f"stroke='{pole_color}' stroke-width='6' stroke-linecap='round'/>"
        f"<circle cx='{pole_top_x:.1f}' cy='{pole_top_y:.1f}' r='5' fill='{pole_color}'/>"
        f"<text x='{cart_x + 10:.0f}' y='{ground_y - cart_h - 8}' font-size='10' fill='#475569'>"
        f"θ={theta_deg:.1f}° / ±{theta_thresh_deg:.0f}°</text>"
        f"</svg>"
    )

    # Stats row
    stats = (
        "<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:8px;'>"
    )
    for lbl, val in [
        ("Cart pos", f"{x:.3f}"),
        ("Cart vel", f"{env_state.get('cart_velocity', 0.0):.3f}"),
        ("Pole angle", f"{theta_deg:.2f}°"),
        ("Angular vel", f"{env_state.get('pole_angular_velocity', 0.0):.3f}"),
    ]:
        stats += (
            f"<div style='border:1px solid #e2e8f0;border-radius:7px;padding:5px 7px;text-align:center;background:#fff;'>"
            f"<div style='font-size:9px;color:#94a3b8;'>{lbl}</div>"
            f"<div style='font-size:12px;font-weight:600;color:#1e293b;'>{val}</div></div>"
        )
    stats += "</div>"

    heading = f"<h3 style='margin:0 0 6px;font-size:14px;'>{title or 'CartPole — Pole Balance'}</h3>"
    return f"<div style='padding:4px;'>{heading}{svg}{stats}</div>"


# ── Blackjack strategy visualization ─────────────────────────────────────────


def build_blackjack_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    state_info = env_state.get("state_info", [])
    if not state_info or not policy:
        return "<div style='padding:10px;color:#999;font-size:12px;'>No strategy data yet.</div>"

    max_abs_val = max((abs(values[s["state"]]) for s in state_info if s["state"] < len(values)), default=1.0) or 1.0

    def cell_color(val: float, action: int) -> str:
        intensity = min(1.0, abs(val) / max_abs_val)
        if action == 1:  # Hit — green
            g = int(150 + intensity * 80)
            return f"rgb(60,{g},80)"
        else:  # Stick — red
            r = int(160 + intensity * 80)
            return f"rgb({r},60,60)"

    def make_table(use_ace: bool, table_title: str) -> str:
        infos = [s for s in state_info if s["usable_ace"] == use_ace]
        lookup: dict[tuple[int, int], tuple[int, float]] = {}
        for info in infos:
            si = info["state"]
            if si < len(policy):
                lookup[(info["player_sum"], info["dealer_card"])] = (policy[si], values[si] if si < len(values) else 0.0)

        header = "<tr><th style='font-size:9px;color:#94a3b8;padding:1px 3px;'>P\\D</th>"
        for dc in range(1, 11):
            dc_lbl = "A" if dc == 1 else str(dc)
            header += f"<th style='font-size:9px;color:#94a3b8;width:22px;padding:1px;'>{dc_lbl}</th>"
        header += "</tr>"

        rows = ""
        for ps in range(21, 3, -1):
            row = f"<tr><td style='font-size:9px;font-weight:600;color:#475569;padding:1px 3px;text-align:right;'>{ps}</td>"
            for dc in range(1, 11):
                a, v = lookup.get((ps, dc), (0, 0.0))
                bg = cell_color(v, a)
                action_label = "H" if a == 1 else "S"
                row += (
                    f"<td title='{action_label} Q={v:.2f}' style='background:{bg};width:22px;height:18px;"
                    f"font-size:8px;color:#fff;text-align:center;font-weight:700;border-radius:2px;'>{action_label}</td>"
                )
            rows += row + "</tr>"

        return (
            f"<div style='margin-bottom:10px;'>"
            f"<div style='font-size:11px;font-weight:600;color:#334155;margin-bottom:4px;'>{table_title}</div>"
            f"<table style='border-collapse:separate;border-spacing:1px;'>{header}{rows}</table>"
            f"<div style='font-size:9px;color:#94a3b8;margin-top:3px;'>"
            f"<span style='background:rgb(60,200,80);color:#fff;padding:0 4px;border-radius:2px;'>H</span> Hit &nbsp;"
            f"<span style='background:rgb(210,60,60);color:#fff;padding:0 4px;border-radius:2px;'>S</span> Stick"
            f"</div></div>"
        )

    heading = f"<h3 style='margin:0 0 6px;font-size:14px;'>{title or 'Blackjack — Learned Strategy'}</h3>"
    desc = "<p style='font-size:11px;color:#64748b;margin:0 0 8px;'>Rows=player sum (4–21) · Columns=dealer showing (A–10)</p>"
    no_ace_tbl = make_table(False, "Without usable ace")
    ace_tbl = make_table(True, "With usable ace")
    tables = (
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;'>"
        f"{no_ace_tbl}{ace_tbl}</div>"
    )

    # Current hand info
    hand_html = ""
    if env_state.get("player_hand"):
        hand_html = (
            f"<div style='font-size:11px;color:#475569;margin-bottom:8px;"
            f"background:#f8fafc;border:1px solid #e2e8f0;border-radius:7px;padding:6px 9px;'>"
            f"Hand: {env_state['player_hand']} (sum {env_state.get('player_sum', '?')}"
            f"{'  usable ace' if env_state.get('usable_ace') else ''}) &nbsp;|&nbsp; "
            f"Dealer: {env_state.get('dealer_card', '?')}</div>"
        )

    return f"<div style='padding:4px;'>{heading}{desc}{hand_html}{tables}</div>"


# ── Jack's Car Rental visualization ──────────────────────────────────────────


def build_car_rental_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    """21×21 heatmap: x-axis = cars at A, y-axis = cars at B. Color = V(s), arrow = action."""
    max_cars = int(env_state.get("max_cars", 20))
    max_move = int(env_state.get("max_move", 5))
    side = max_cars + 1  # 21
    n_a, n_b = int(env_state.get("n_a", 0)), int(env_state.get("n_b", 0))
    day = int(env_state.get("day", 0))

    vmin = min(values) if values else 0.0
    vmax = max(values) if values else 0.0

    # Action symbols: -5…+5  (negative = move B→A, positive = move A→B)
    def action_label(a: int) -> str:
        shift = a - max_move
        if shift == 0:
            return "•"
        return f"{shift:+d}"

    # Build a compact HTML table grid. We orient with B (location 2) increasing
    # downward to mirror the textbook plot.
    rows: list[str] = []
    for b in range(max_cars, -1, -1):
        row_cells: list[str] = []
        # Y-axis label on the left
        row_cells.append(
            f"<td style='font-size:8px;color:#94a3b8;padding:0 4px;text-align:right;"
            f"font-family:monospace;'>{b}</td>"
        )
        for a in range(0, max_cars + 1):
            state = a * (max_cars + 1) + b
            v = values[state] if state < len(values) else 0.0
            pol = policy[state] if state < len(policy) else max_move
            bg = value_color(v, vmin, vmax)
            highlight = ""
            if a == n_a and b == n_b:
                highlight = "outline:2px solid #1e40af;outline-offset:-1px;"
            row_cells.append(
                f"<td title='A={a}, B={b} | V={v:.1f} | move={action_label(pol)}' "
                f"style='background:{bg};width:18px;height:18px;font-size:8px;"
                f"text-align:center;color:#1e293b;font-weight:600;{highlight}'>"
                f"{action_label(pol)}</td>"
            )
        rows.append("<tr>" + "".join(row_cells) + "</tr>")

    # X-axis labels at the bottom (cars at A: 0…20)
    bottom = "<tr><td></td>" + "".join(
        f"<td style='font-size:8px;color:#94a3b8;text-align:center;'>{a}</td>"
        for a in range(side)
    ) + "</tr>"

    table = (
        "<table style='border-collapse:collapse;border-spacing:0;font-family:sans-serif;'>"
        + "".join(rows) + bottom + "</table>"
    )

    default_title = "Jack" + chr(39) + "s Car Rental — Policy / Value"
    heading = f"<h3 style='margin:0 0 6px;font-size:14px;'>{title or default_title}</h3>"
    legend = (
        "<div style='font-size:11px;color:#64748b;margin-bottom:8px;'>"
        "Axes: X = cars at location A · Y = cars at location B. "
        "Cell label = net cars moved overnight (positive = A→B). "
        "Color = V(s)."
        "</div>"
    )
    info = (
        "<div style='display:flex;gap:8px;margin-bottom:8px;'>"
        "<span style='border:1px solid #e2e8f0;border-radius:6px;"
        "padding:3px 8px;background:#f8fafc;font-size:11px;'>"
        f"Day {day}/100</span>"
        "<span style='border:1px solid #1e40af;color:#1e40af;"
        "border-radius:6px;padding:3px 8px;background:#eff6ff;font-size:11px;'>"
        f"Current state: A={n_a}, B={n_b}</span>"
        "</div>"
    )
    return f"<div style='padding:4px;'>{heading}{legend}{info}{table}</div>"


# ── Random Walk visualization ────────────────────────────────────────────────


def build_random_walk_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    """1D row of 7 states with V(s) and true value comparison."""
    labels = env_state.get("labels", ["L", "A", "B", "C", "D", "E", "R"])
    terminals = set(env_state.get("terminals", [0, 6]))
    state = int(env_state.get("state", 3))
    true_v = env_state.get("true_values", [s / 6.0 for s in range(7)])

    cells: list[str] = []
    vmin = min(values) if values else 0.0
    vmax = max(values) if values else 1.0
    for s, lbl in enumerate(labels):
        v = values[s] if s < len(values) else 0.0
        tv = true_v[s] if s < len(true_v) else 0.0
        bg = value_color(v, vmin, vmax)
        if s in terminals:
            bg = "#f1f5f9"
        ring = "outline:3px solid #1e40af;outline-offset:-2px;" if s == state else ""
        cells.append(
            f"<div style='border:1px solid #cbd5e1;border-radius:50%;width:60px;height:60px;"
            f"display:flex;flex-direction:column;align-items:center;justify-content:center;"
            f"background:{bg};{ring}'>"
            f"<div style='font-size:13px;font-weight:700;color:#1e293b;'>{lbl}</div>"
            f"<div style='font-size:9px;color:#475569;'>V={v:.2f}</div>"
            f"<div style='font-size:8px;color:#94a3b8;'>V*={tv:.2f}</div>"
            f"</div>"
        )

    row = (
        "<div style='display:flex;gap:6px;align-items:center;justify-content:center;margin-bottom:10px;'>"
        + "<div style='font-size:14px;color:#475569;'>← reward 0 ←</div>"
        + "".join(c for c in cells)
        + "<div style='font-size:14px;color:#16a34a;'>→ +1 →</div>"
        + "</div>"
    )

    # MSE between learned and true values (non-terminal states only)
    non_term = [s for s in range(len(values)) if s not in terminals]
    if non_term and true_v:
        mse = sum((values[s] - true_v[s]) ** 2 for s in non_term) / len(non_term)
        rmse = mse ** 0.5
    else:
        rmse = 0.0

    heading = f"<h3 style='margin:0 0 6px;font-size:14px;'>{title or 'Random Walk — Value Prediction'}</h3>"
    desc = (
        "<div style='font-size:11px;color:#64748b;margin-bottom:8px;'>"
        "Five non-terminal states A–E and two terminals L (reward 0) and R (reward +1). "
        "True values V*(s) = s/6. Lower RMSE = better prediction."
        "</div>"
    )
    stats = (
        f"<div style='font-size:11px;color:#475569;margin-top:8px;'>"
        f"RMSE vs V*: <b style='color:#1e40af;'>{rmse:.4f}</b></div>"
    )
    return f"<div style='padding:4px;'>{heading}{desc}{row}{stats}</div>"


# ── Student MDP visualization ────────────────────────────────────────────────


def build_student_mdp_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    """SVG directed graph: 4 nodes + labelled edges."""
    labels = env_state.get("labels", ["Занятия", "Рутуб", "Учёба", "Сон"])
    edges = env_state.get("edges", [])
    state = int(env_state.get("state", 0))
    terminal_states = set(env_state.get("terminal_states", [3]))

    W, H = 500, 280
    # Fixed layout matching the textbook figure
    pos = {
        0: (250, 70),   # Classes (top center)
        1: (70, 200),   # Pub (bottom left)
        2: (430, 130),  # Studying (right)
        3: (430, 240),  # Sleep (bottom right)
    }
    r = 36

    # Pre-compute action labels chosen by current policy for each non-terminal state
    chosen_labels: dict[int, str] = {}
    for s in (0, 1, 2):
        a = policy[s] if s < len(policy) else 0
        a = max(0, min(1, a))
        for e in edges:
            if e["from"] == s and e["action"] == a:
                chosen_labels[s] = e["label"]
                break

    # Build SVG
    parts: list[str] = []
    parts.append(
        f"<svg viewBox='0 0 {W} {H}' style='width:100%;max-height:280px;background:#f8fafc;"
        f"border:1px solid #e2e8f0;border-radius:8px;display:block;'>"
    )
    parts.append(
        "<defs>"
        "<marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' "
        "markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
        "<path d='M 0 0 L 10 5 L 0 10 z' fill='#475569'/></marker>"
        "<marker id='arr-bold' viewBox='0 0 10 10' refX='9' refY='5' "
        "markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
        "<path d='M 0 0 L 10 5 L 0 10 z' fill='#1e40af'/></marker>"
        "</defs>"
    )

    # Edges
    for e in edges:
        f_x, f_y = pos[e["from"]]
        t_x, t_y = pos[e["to"]]
        chosen = chosen_labels.get(e["from"]) == e["label"]
        stroke = "#1e40af" if chosen else "#94a3b8"
        width = "2.5" if chosen else "1.4"
        marker = "url(#arr-bold)" if chosen else "url(#arr)"
        opacity = "1.0" if chosen else "0.7"
        if e["from"] == e["to"]:
            # Self-loop
            cx, cy = f_x, f_y - r - 16
            parts.append(
                f"<circle cx='{cx}' cy='{cy}' r='14' fill='none' "
                f"stroke='{stroke}' stroke-width='{width}' opacity='{opacity}' "
                f"marker-end='{marker}'/>"
            )
            parts.append(
                f"<text x='{cx}' y='{cy - 18}' text-anchor='middle' font-size='10' "
                f"fill='{stroke}'>{e['label']} (r={e['reward']:+g})</text>"
            )
        else:
            dx, dy = t_x - f_x, t_y - f_y
            d = math.hypot(dx, dy)
            ux, uy = dx / d, dy / d
            # Offset endpoints so arrows hit the circle boundary, not the centre
            sx, sy = f_x + ux * r, f_y + uy * r
            ex, ey = t_x - ux * r, t_y - uy * r
            # Mid-point used for label position (slight perpendicular offset)
            mx, my = (sx + ex) / 2, (sy + ey) / 2
            px, py = -uy * 12, ux * 12
            parts.append(
                f"<line x1='{sx:.1f}' y1='{sy:.1f}' x2='{ex:.1f}' y2='{ey:.1f}' "
                f"stroke='{stroke}' stroke-width='{width}' opacity='{opacity}' "
                f"marker-end='{marker}'/>"
            )
            parts.append(
                f"<text x='{mx + px:.1f}' y='{my + py:.1f}' text-anchor='middle' "
                f"font-size='10' fill='{stroke}'>{e['label']} (r={e['reward']:+g})</text>"
            )

    # Nodes
    vmin = min(values) if values else 0.0
    vmax = max(values) if values else 0.0
    for s, (cx, cy) in pos.items():
        v = values[s] if s < len(values) else 0.0
        fill = value_color(v, vmin, vmax)
        is_current = (s == state)
        stroke_color = "#1e40af" if is_current else "#475569"
        stroke_width = "3" if is_current else "2"
        ring = ""
        if s in terminal_states:
            ring = (
                f"<circle cx='{cx}' cy='{cy}' r='{r + 5}' fill='none' "
                f"stroke='#475569' stroke-width='1.5'/>"
            )
        parts.append(
            f"{ring}<circle cx='{cx}' cy='{cy}' r='{r}' fill='{fill}' "
            f"stroke='{stroke_color}' stroke-width='{stroke_width}'/>"
        )
        parts.append(
            f"<text x='{cx}' y='{cy - 5}' text-anchor='middle' "
            f"font-size='12' font-weight='700' fill='#1e293b'>{labels[s]}</text>"
        )
        parts.append(
            f"<text x='{cx}' y='{cy + 10}' text-anchor='middle' "
            f"font-size='10' fill='#475569'>V={v:.2f}</text>"
        )
    parts.append("</svg>")
    svg = "".join(parts)

    heading = f"<h3 style='margin:0 0 6px;font-size:14px;'>{title or 'Student MDP — Graph Policy'}</h3>"
    desc = (
        "<div style='font-size:11px;color:#64748b;margin-bottom:8px;'>"
        "Textbook Example 3.7. Bold blue edges indicate the chosen action. "
        "Optimal V*(Занятия) = 7.0 at γ = 0.9 (path: посещать → сдать)."
        "</div>"
    )
    return f"<div style='padding:4px;'>{heading}{desc}{svg}</div>"


# ── Environment visualization dispatcher ─────────────────────────────────────


def build_env_html(env_state: dict, policy: list[int], values: list[float], title: str = "") -> str:
    env_type = env_state.get("env_type", "grid")
    if env_type == "cartpole":
        return build_cartpole_html(env_state, policy, values, title)
    if env_type == "blackjack":
        return build_blackjack_html(env_state, policy, values, title)
    if env_type == "car-rental":
        return build_car_rental_html(env_state, policy, values, title)
    if env_type == "random-walk":
        return build_random_walk_html(env_state, policy, values, title)
    if env_type == "student-mdp":
        return build_student_mdp_html(env_state, policy, values, title)
    return build_grid_html(env_state, policy, values, title)


# ── Algorithm info ────────────────────────────────────────────────────────────

ALGO_INFO: dict[str, dict] = {
    "value-iteration-v1": {
        "formula": "V(s) ← max<sub>a</sub> [R(s,a) + γ · V(s')]",
        "pseudocode": (
            "Initialize V(s) = 0 for all s\n"
            "repeat:\n"
            "  for each s:\n"
            "    V(s) ← max_a [ R(s,a) + γ·V(s') ]\n"
            "until Δ < θ\n"
            "π(s) ← argmax_a [ R(s,a) + γ·V(s') ]"
        ),
        "character": (
            "Model-based DP. Guarantees optimal policy. Fast on small MDPs. "
            "Requires full transition model. Unaffected by episode length."
        ),
        "hyperparams": "γ (discount)",
    },
    "policy-iteration-v1": {
        "formula": "Eval: V<sup>π</sup>(s) = R(s,π(s)) + γ·V<sup>π</sup>(s')  |  Improve: π(s) ← argmax<sub>a</sub> Q(s,a)",
        "pseudocode": (
            "Initialize π(s) randomly\n"
            "repeat:\n"
            "  # Policy Evaluation\n"
            "  for each s: V(s) ← R(s,π(s)) + γ·V(s')\n"
            "  # Policy Improvement\n"
            "  for each s: π(s) ← argmax_a [R(s,a) + γ·V(s')]\n"
            "until π stable"
        ),
        "character": (
            "Model-based DP. Alternates evaluation and improvement. "
            "Fewer iterations than VI on smooth MDPs. Each step is costlier. Requires model."
        ),
        "hyperparams": "γ, eval_sweeps",
    },
    "td0-v1": {
        "formula": "V(S<sub>t</sub>) ← V(S<sub>t</sub>) + α[R<sub>t+1</sub> + γV(S<sub>t+1</sub>) − V(S<sub>t</sub>)]",
        "pseudocode": (
            "Initialize V(s) = 0\n"
            "for each episode:\n"
            "  S ← start\n"
            "  for each step:\n"
            "    A ← ε-greedy lookahead over V\n"
            "    S', R ← env.step(S, A)\n"
            "    V(S) += α[R + γV(S') − V(S)]\n"
            "    S ← S'"
        ),
        "character": (
            "Prediction algorithm (learns V(s), not Q). Policy extracted via model lookahead. "
            "Bootstraps one step: biased but low variance. No full episodes needed."
        ),
        "hyperparams": "α, γ, ε",
    },
    "sarsa-v1": {
        "formula": "Q(S,A) ← Q(S,A) + α[R + γQ(S',A') − Q(S,A)]  (A' ~ ε-greedy)",
        "pseudocode": (
            "Initialize Q(s,a) = 0\n"
            "for each episode:\n"
            "  S ← start; A ← ε-greedy(Q(S,·))\n"
            "  for each step:\n"
            "    S', R ← env.step(S, A)\n"
            "    A' ← ε-greedy(Q(S',·))\n"
            "    Q(S,A) += α[R + γQ(S',A') − Q(S,A)]\n"
            "    S, A ← S', A'"
        ),
        "character": (
            "On-policy TD control. Learns Q for the behavior policy (ε-greedy). "
            "Conservative near risky states — avoids cliff edge in CliffWalking. "
            "Converges to near-optimal under decreasing ε."
        ),
        "hyperparams": "α, γ, ε",
    },
    "q-learning-v1": {
        "formula": "Q(S,A) ← Q(S,A) + α[R + γ max<sub>a</sub> Q(S',a) − Q(S,A)]",
        "pseudocode": (
            "Initialize Q(s,a) = 0\n"
            "for each episode:\n"
            "  S ← start\n"
            "  for each step:\n"
            "    A ← ε-greedy(Q(S,·))\n"
            "    S', R ← env.step(S, A)\n"
            "    Q(S,A) += α[R + γ max_a Q(S',a) − Q(S,A)]\n"
            "    S ← S'"
        ),
        "character": (
            "Off-policy TD control. Bootstraps with greedy max — learns the optimal policy "
            "regardless of exploration. Takes riskier paths than SARSA. "
            "Compare with SARSA on CliffWalking to see the difference."
        ),
        "hyperparams": "α, γ, ε",
    },
    "monte-carlo-v1": {
        "formula": "G<sub>t</sub> = Σ γ<sup>k</sup>R<sub>t+k+1</sub>  |  Q(S<sub>t</sub>,A<sub>t</sub>) += (G<sub>t</sub> − Q) / N(S<sub>t</sub>,A<sub>t</sub>)",
        "pseudocode": (
            "Initialize Q(s,a) = 0, N(s,a) = 0\n"
            "for each episode:\n"
            "  Generate τ via ε-greedy policy\n"
            "  G ← 0\n"
            "  for (Sₜ,Aₜ,Rₜ) backward:\n"
            "    G ← Rₜ + γ·G\n"
            "    N(Sₜ,Aₜ) += 1\n"
            "    Q(Sₜ,Aₜ) += (G − Q(Sₜ,Aₜ)) / N(Sₜ,Aₜ)"
        ),
        "character": (
            "Every-visit MC control. Uses complete unbiased returns — zero bias but high variance. "
            "Updates only after full episodes. Slow on long-horizon tasks. "
            "Does not bootstrap from estimated values."
        ),
        "hyperparams": "γ, ε",
    },
    "dqn-v1": {
        "formula": "Q(S,A) ← Q(S,A) + α[R + γ max<sub>a</sub> Q<sub>target</sub>(S',a) − Q(S,A)]  |  θ<sup>−</sup> ← θ every C steps",
        "pseudocode": (
            "Initialize online net θ, target net θ⁻ = θ\n"
            "Initialize replay buffer D\n"
            "for each episode:\n"
            "  S ← start\n"
            "  for each step:\n"
            "    A ← ε-greedy(Q(S,·; θ))\n"
            "    S', R, done ← env.step(A)\n"
            "    D.push(S, A, R, S', done)\n"
            "    sample mini-batch from D\n"
            "    y = R + γ·max_a Q(S',a; θ⁻)  [if not done]\n"
            "    θ ← θ − α·∇(Q(S,A;θ) − y)²\n"
            "    every C steps: θ⁻ ← θ\n"
            "  ε ← max(ε_min, ε · decay)"
        ),
        "character": (
            "Deep Q-Network (DQN). Replaces the Q-table with a 2-layer MLP. "
            "Experience replay breaks correlations; target network stabilises training. "
            "Works on any tabular env via one-hot encoding — ideal for CartPole and Blackjack."
        ),
        "hyperparams": "lr, γ, ε, ε_decay, hidden_size, batch_size, target_update_freq",
    },
    "tdn-v1": {
        "formula": "G<sub>t:t+n</sub> = Σ<sub>k=1..n</sub> γ<sup>k-1</sup>R<sub>t+k</sub> + γ<sup>n</sup>Q(S<sub>t+n</sub>,A<sub>t+n</sub>)  |  Q(S,A) += α[G<sub>t:t+n</sub> − Q(S,A)]",
        "pseudocode": (
            "Initialize Q(s,a) = 0\n"
            "for each episode:\n"
            "  S,A ← start, ε-greedy(Q)\n"
            "  T ← ∞\n"
            "  for t = 0,1,2,...:\n"
            "    if t < T:\n"
            "      take A_t, observe R_{t+1}, S_{t+1}\n"
            "      if terminal: T ← t+1\n"
            "      else: A_{t+1} ← ε-greedy(Q(S_{t+1},·))\n"
            "    τ ← t − n + 1\n"
            "    if τ ≥ 0:\n"
            "      G ← Σ γ^(i-τ-1)R[i]  (i=τ+1 to min(τ+n,T))\n"
            "      if τ+n < T: G += γ^n Q(S[τ+n], A[τ+n])\n"
            "      Q(S[τ],A[τ]) += α(G − Q(S[τ],A[τ]))\n"
            "    if τ = T−1: break"
        ),
        "character": (
            "n-step Sarsa (on-policy). n=1 is identical to Sarsa. Large n approaches Monte Carlo. "
            "Interpolates bias–variance trade-off along n. "
            "n=3–8 often outperforms both extremes on medium-length tasks."
        ),
        "hyperparams": "α, γ, ε, n",
    },
}

# ── Compatibility notes (algo_id → env_id → note) ────────────────────────────

COMPAT_NOTES: dict[str, dict[str, dict]] = {
    "td0-v1": {
        "maze-v1": {"level": "info", "msg": "TD(0) propagates values one step at a time. Long maze paths require many episodes before goal reward reaches the start. Increase training steps."},
        "fourrooms-v1": {"level": "warning", "msg": "FourRooms has very long optimal paths. TD(0) value propagation is slow — policy quality will be poor with default step count."},
        "windy-gridworld-v1": {"level": "info", "msg": "Wind is part of the deterministic model. TD(0) lookahead accounts for wind correctly, but convergence may require more episodes."},
        "cartpole-v1": {"level": "error", "msg": "TD(0) uses model-based lookahead for action selection. CartPole has no analytical model — this run will fail."},
        "blackjack-v1": {"level": "error", "msg": "TD(0) needs model_step for greedy lookahead. Blackjack is stochastic — this run will fail."},
        "random-walk-v1": {"level": "ok", "msg": "The canonical TD(0) example from Sutton & Barto §6.1.6 — five states, true V(s) = s/6. Compare to Monte Carlo on the same env."},
        "student-mdp-v1": {"level": "ok", "msg": "Tiny graph MDP. TD(0) converges very fast — only 4 states. Optimal V*(Занятия) = 7."},
        "car-rental-v1": {"level": "info", "msg": "TD(0) on 441 states with stochastic returns. Slow per-step propagation; prefer Value Iteration for a quick sanity check."},
    },
    "monte-carlo-v1": {
        "maze-v1": {"level": "info", "msg": "Long episodes in the maze increase return variance. MC will learn, but slower than TD. Consider more training steps."},
        "fourrooms-v1": {"level": "warning", "msg": "Episodes in FourRooms can be extremely long. Very high variance — MC may not converge well. Consider TD or DP methods."},
        "windy-gridworld-v1": {"level": "info", "msg": "Wind increases episode length and MC return variance. More training steps recommended."},
        "cliffwalking-v1": {"level": "info", "msg": "Cliff resets create short truncated episodes. MC still works but cliff avoidance takes longer than with TD."},
        "cartpole-v1": {"level": "info", "msg": "Monte Carlo on CartPole works but converges slowly. More steps needed than TD methods."},
        "blackjack-v1": {"level": "ok", "msg": "Monte Carlo is the classic algorithm for Blackjack (Sutton & Barto, Chapter 5). Short episodes and clear returns make it ideal."},
        "random-walk-v1": {"level": "ok", "msg": "Classical MC vs TD(0) test bench. Compare convergence speed and variance with TD(0) on the same env."},
        "student-mdp-v1": {"level": "info", "msg": "Tiny graph MDP. MC works but TD/DP converge faster on this 4-state problem."},
        "car-rental-v1": {"level": "warning", "msg": "Long stochastic episodes (100 days) → high MC variance. Use DP for this canonical example, or many more training steps."},
    },
    "value-iteration-v1": {
        "windy-gridworld-v1": {"level": "ok", "msg": "VI uses model_step which includes wind. Finds the wind-optimal policy quickly and exactly."},
        "maze-v1": {"level": "ok", "msg": "VI handles maze walls correctly — sweep-based updates are unaffected by path length."},
        "fourrooms-v1": {"level": "ok", "msg": "VI is unaffected by episode length — model-based updates propagate values globally each sweep."},
        "cartpole-v1": {"level": "error", "msg": "Value Iteration requires a deterministic transition model. CartPole has no analytical model — this run will fail."},
        "blackjack-v1": {"level": "error", "msg": "Value Iteration requires a deterministic model. Blackjack has stochastic card draws — this run will fail."},
        "car-rental-v1": {"level": "ok", "msg": "Canonical Sutton & Barto Example 4.2 — uses Poisson means for the deterministic model. Converges to the textbook policy in ~10 sweeps."},
        "random-walk-v1": {"level": "info", "msg": "Trivial for VI — 5 non-terminal states converge in a couple of sweeps."},
        "student-mdp-v1": {"level": "ok", "msg": "Tiny 4-state graph MDP. VI converges in a handful of sweeps to V*(Занятия) = 7."},
    },
    "policy-iteration-v1": {
        "fourrooms-v1": {"level": "ok", "msg": "Policy Iteration is unaffected by episode length — evaluates policy analytically."},
        "cartpole-v1": {"level": "error", "msg": "Policy Iteration requires model_step. CartPole has no analytical model — this run will fail."},
        "blackjack-v1": {"level": "error", "msg": "Policy Iteration requires model_step. Blackjack is stochastic — this run will fail."},
        "car-rental-v1": {"level": "ok", "msg": "The original setting for Policy Iteration (Sutton & Barto §4.4). Reaches a near-optimal moving policy in 4–5 iterations."},
        "random-walk-v1": {"level": "info", "msg": "Five non-terminal states. PI is overkill here but works instantly."},
        "student-mdp-v1": {"level": "ok", "msg": "Four-state MDP — PI stabilises in 1–2 improvement steps."},
    },
    "sarsa-v1": {
        "cliffwalking-v1": {"level": "info", "msg": "SARSA learns a safer upper path, avoiding the cliff (on-policy, conservative). Compare with Q-Learning!"},
        "fourrooms-v1": {"level": "info", "msg": "On-policy exploration through narrow doorways takes time. More steps or slightly lower ε helps."},
        "cartpole-v1": {"level": "info", "msg": "SARSA works on discretized CartPole. Increase max_steps to 200+ for meaningful pole-balancing behaviour."},
        "blackjack-v1": {"level": "info", "msg": "SARSA learns a slightly conservative strategy in Blackjack. On-policy updates account for exploration."},
        "random-walk-v1": {"level": "info", "msg": "Random Walk has only one rewarding action — SARSA quickly learns 'go right' everywhere."},
        "student-mdp-v1": {"level": "ok", "msg": "Tiny 4-state graph. SARSA finds π* = посещать → сдать within a few episodes."},
        "car-rental-v1": {"level": "info", "msg": "Stochastic 441-state env. SARSA needs many episodes; DP methods are much faster here."},
    },
    "q-learning-v1": {
        "cliffwalking-v1": {"level": "info", "msg": "Q-Learning finds the optimal cliff-edge path (off-policy, bootstraps with max Q). Compare with SARSA!"},
        "blackjack-v1": {"level": "info", "msg": "Q-Learning works well for Blackjack. Converges to near-optimal strategy. Compare with Monte Carlo."},
        "cartpole-v1": {"level": "info", "msg": "Q-Learning on discretized CartPole converges faster than Monte Carlo. Increase max_steps to 200+."},
        "random-walk-v1": {"level": "info", "msg": "Trivial — Q-Learning finds the optimal 'always right' policy almost instantly."},
        "student-mdp-v1": {"level": "ok", "msg": "Tiny 4-state graph. Q-Learning converges in tens of episodes to V*(Занятия) = 7."},
        "car-rental-v1": {"level": "info", "msg": "Off-policy on stochastic 441-state env. Use DP for an exact reference and Q-Learning for sample-based comparison."},
    },
    "dqn-v1": {
        "cartpole-v1": {"level": "ok", "msg": "DQN is the recommended algorithm for CartPole. Watch epsilon decay — exploration starts at 1.0 and decays per episode."},
        "blackjack-v1": {"level": "ok", "msg": "DQN on Blackjack learns a near-optimal hit/stick strategy. Compare the strategy table with Monte Carlo."},
        "gridworld-v1": {"level": "info", "msg": "DQN on 25-state GridWorld uses one-hot encoding. Works correctly but no advantage over Q-Learning — great for understanding neural Q-functions."},
    },
    "tdn-v1": {
        "cliffwalking-v1": {"level": "info",    "msg": "n-step Sarsa on CliffWalking. Larger n may find safer paths. Start with n=3–10."},
        "maze-v1":         {"level": "info",    "msg": "Maze rewards are sparse. Larger n propagates the goal signal faster. Try n=8–20."},
        "fourrooms-v1":    {"level": "warning", "msg": "Very long episodes. High n greatly increases variance. Use n=3–5."},
        "cartpole-v1":     {"level": "info",    "msg": "n-step Sarsa works on discretized CartPole. n=3–8 often outperforms 1-step Sarsa."},
        "blackjack-v1":    {"level": "info",    "msg": "Short Blackjack episodes limit useful n. n>5 behaves similarly to Monte Carlo here."},
    },
}

COMPAT_COLORS = {
    "ok": ("background:#f0fdf4;border:1px solid #86efac;", "#166534"),
    "info": ("background:#eff6ff;border:1px solid #93c5fd;", "#1e40af"),
    "warning": ("background:#fffbeb;border:1px solid #fcd34d;", "#92400e"),
    "error": ("background:#fef2f2;border:1px solid #fca5a5;", "#991b1b"),
}
COMPAT_ICONS = {"ok": "✓", "info": "ℹ", "warning": "⚠", "error": "✕"}


def build_algo_info_html(algo_id: str, env_id: str) -> str:
    info = ALGO_INFO.get(algo_id)
    if not info:
        return ""

    compat = COMPAT_NOTES.get(algo_id, {}).get(env_id)
    compat_html = ""
    if compat:
        lvl = compat["level"]
        style, color = COMPAT_COLORS.get(lvl, COMPAT_COLORS["info"])
        icon = COMPAT_ICONS.get(lvl, "ℹ")
        compat_html = (
            f"<div style='{style}border-radius:8px;padding:8px 10px;margin-top:8px;"
            f"font-size:12px;color:{color};display:flex;gap:6px;'>"
            f"<b>{icon}</b><span>{compat['msg']}</span></div>"
        )

    formula_html = (
        "<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;"
        "padding:8px 10px;margin-bottom:8px;font-size:12px;'>"
        f"<b>Update rule:</b> <span style='font-family:monospace;'>{info['formula']}</span></div>"
    )
    char_html = (
        f"<p style='font-size:12px;color:#475569;margin:0 0 8px 0;'>{info['character']}</p>"
    )
    pseudo_html = (
        "<details style='margin-bottom:6px;'>"
        "<summary style='cursor:pointer;font-size:12px;font-weight:600;color:#334155;'>Pseudocode ▸</summary>"
        "<pre style='margin:6px 0 0 0;background:#0f172a;color:#86efac;border-radius:8px;"
        f"padding:10px;font-size:11px;overflow-x:auto;white-space:pre;'>{info['pseudocode']}</pre>"
        "</details>"
    )
    hyper_html = f"<p style='font-size:11px;color:#94a3b8;margin:0;'>Hyperparams: {info['hyperparams']}</p>"

    return (
        "<div style='border:1px solid #e2e8f0;border-radius:10px;padding:10px;background:#fafbfc;'>"
        f"{formula_html}{char_html}{pseudo_html}{hyper_html}"
        f"{compat_html}</div>"
    )


# ── Algorithms ────────────────────────────────────────────────────────────────


class BaseAlgo:
    def __init__(self, env: TabularGridEnv, seed: int):
        self.env = env
        self.gamma = 0.99
        self.alpha = 0.1
        self.epsilon = 0.1
        self.eval_sweeps = 8
        self.max_episode_steps = 150
        self.rng = random.Random(seed)
        self.state_count = env.state_count
        self.action_count = env.action_count
        # Grid envs expose walls via env.spec.wall_states; graph / 1-D envs don't.
        self._walls: set[int] = set(getattr(getattr(env, "spec", None), "wall_states", set()))

    def train_step(self) -> tuple[float, int]:
        raise NotImplementedError

    def policy(self) -> list[int]:
        raise NotImplementedError

    def values(self) -> list[float]:
        raise NotImplementedError

    def evaluate(self, episodes: int = 5) -> tuple[float, float]:
        pol = self.policy()
        total_rewards: list[float] = []
        for _ in range(episodes):
            s = self.env.reset()
            total = 0.0
            for _ in range(self.max_episode_steps):
                a = pol[s]
                ns, r, term, _, _ = self.env.step(a)
                total += r
                s = ns
                if term:
                    break
            total_rewards.append(total)
        return statistics.fmean(total_rewards), statistics.pstdev(total_rewards) if len(total_rewards) > 1 else 0.0


class ValueIterationAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count
        self.p = [0] * self.state_count

    def _q(self, s: int, a: int) -> float:
        ns, r, term = self.env.model_step(s, a)
        return r + (0.0 if term else self.gamma * self.v[ns])

    def train_step(self) -> tuple[float, int]:
        nv = self.v.copy()
        for s in range(self.state_count):
            if self.env.is_terminal(s) or s in self._walls:
                continue
            qs = [self._q(s, a) for a in range(self.action_count)]
            ba = argmax(qs)
            nv[s] = qs[ba]
            self.p[s] = ba
        self.v = nv
        mean_r, _ = self.evaluate(episodes=1)
        return mean_r, self.max_episode_steps

    def policy(self) -> list[int]:
        return self.p

    def values(self) -> list[float]:
        return self.v


class PolicyIterationAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count
        self.p = [self.rng.randrange(self.action_count) for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        for _ in range(self.eval_sweeps):
            for s in range(self.state_count):
                if self.env.is_terminal(s) or s in self._walls:
                    continue
                ns, r, term = self.env.model_step(s, self.p[s])
                self.v[s] = r + (0.0 if term else self.gamma * self.v[ns])
        for s in range(self.state_count):
            if self.env.is_terminal(s) or s in self._walls:
                continue
            qs = []
            for a in range(self.action_count):
                ns, r, term = self.env.model_step(s, a)
                qs.append(r + (0.0 if term else self.gamma * self.v[ns]))
            self.p[s] = argmax(qs)
        mean_r, _ = self.evaluate(episodes=1)
        return mean_r, self.max_episode_steps

    def policy(self) -> list[int]:
        return self.p

    def values(self) -> list[float]:
        return self.v


class TD0Algo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count

    def _action(self, s: int) -> int:
        estimates = []
        for a in range(self.action_count):
            ns, r, term = self.env.model_step(s, a)
            estimates.append(r + (0.0 if term else self.gamma * self.v[ns]))
        return eps_greedy(estimates, self.epsilon, self.rng)

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            a = self._action(s)
            ns, r, term, _, _ = self.env.step(a)
            td_target = r + (0.0 if term else self.gamma * self.v[ns])
            self.v[s] += self.alpha * (td_target - self.v[s])
            total += r
            length += 1
            s = ns
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        pol = []
        for s in range(self.state_count):
            qs = []
            for a in range(self.action_count):
                ns, r, term = self.env.model_step(s, a)
                qs.append(r + (0.0 if term else self.gamma * self.v[ns]))
            pol.append(argmax(qs))
        return pol

    def values(self) -> list[float]:
        return self.v


class SarsaAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        a = eps_greedy(self.q[s], self.epsilon, self.rng)
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            ns, r, term, _, _ = self.env.step(a)
            na = eps_greedy(self.q[ns], self.epsilon, self.rng)
            target = r + (0.0 if term else self.gamma * self.q[ns][na])
            self.q[s][a] += self.alpha * (target - self.q[s][a])
            total += r
            length += 1
            s, a = ns, na
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class QLearningAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            a = eps_greedy(self.q[s], self.epsilon, self.rng)
            ns, r, term, _, _ = self.env.step(a)
            target = r + (0.0 if term else self.gamma * max(self.q[ns]))
            self.q[s][a] += self.alpha * (target - self.q[s][a])
            total += r
            length += 1
            s = ns
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class MonteCarloAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]
        self._n = [[0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        episode: list[tuple[int, int, float]] = []
        for _ in range(self.max_episode_steps):
            a = eps_greedy(self.q[s], self.epsilon, self.rng)
            ns, r, term, _, _ = self.env.step(a)
            episode.append((s, a, r))
            s = ns
            if term:
                break
        G = 0.0
        for st, ac, rew in reversed(episode):
            G = rew + self.gamma * G
            self._n[st][ac] += 1
            self.q[st][ac] += (G - self.q[st][ac]) / self._n[st][ac]
        total = sum(r for _, _, r in episode)
        return total, len(episode)

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class TDNAlgo(BaseAlgo):
    """n-step Sarsa (on-policy TD control). n=1 → Sarsa, large n → Monte Carlo."""

    def __init__(self, env, seed: int):
        super().__init__(env, seed)
        self.n = 5
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []

        s = self.env.reset()
        a = eps_greedy(self.q[s], self.epsilon, self.rng)
        states.append(s)
        actions.append(a)

        T = float("inf")
        t = 0
        total = 0.0

        while True:
            if t < T:
                if t >= self.max_episode_steps:
                    T = t
                else:
                    ns, r, term, _, _ = self.env.step(actions[t])
                    rewards.append(r)
                    total += r
                    if term:
                        T = t + 1
                    else:
                        na = eps_greedy(self.q[ns], self.epsilon, self.rng)
                        states.append(ns)
                        actions.append(na)

            tau = t - self.n + 1
            if tau >= 0:
                end = int(min(tau + self.n, T))
                G = sum(
                    self.gamma ** (i - tau - 1) * rewards[i]
                    for i in range(tau + 1, end + 1)
                    if i - 1 < len(rewards)
                )
                if tau + self.n < T and tau + self.n < len(states):
                    sn = states[tau + self.n]
                    an = actions[tau + self.n]
                    G += self.gamma ** self.n * self.q[sn][an]
                if tau < len(states) and tau < len(actions):
                    st, at = states[tau], actions[tau]
                    self.q[st][at] += self.alpha * (G - self.q[st][at])

            t += 1
            if T != float("inf") and tau >= T - 1:
                break
            if t > self.max_episode_steps + self.n + 5:
                break

        return total, len(rewards)

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class DQNAlgo:
    """Deep Q-Network with 2-layer MLP, experience replay, and target network."""

    def __init__(self, env, seed: int):
        self.env = env
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.lr = 0.005
        self.hidden = 64
        self.batch_size = 32
        self.target_update_freq = 20
        self.max_episode_steps = 500
        self.state_count = env.state_count
        self.action_count = env.action_count
        self._rng_py = random.Random(seed)
        self._rng_np = np.random.RandomState(seed)
        # Network weights (He init)
        s1 = np.sqrt(2.0 / self.state_count)
        s2 = np.sqrt(2.0 / self.hidden)
        self._W1 = self._rng_np.randn(self.state_count, self.hidden) * s1
        self._b1 = np.zeros(self.hidden)
        self._W2 = self._rng_np.randn(self.hidden, self.hidden) * s2
        self._b2 = np.zeros(self.hidden)
        self._W3 = self._rng_np.randn(self.hidden, self.action_count) * s2
        self._b3 = np.zeros(self.action_count)
        # Target network (copy)
        self._tW1, self._tb1 = self._W1.copy(), self._b1.copy()
        self._tW2, self._tb2 = self._W2.copy(), self._b2.copy()
        self._tW3, self._tb3 = self._W3.copy(), self._b3.copy()
        # Replay buffer (circular lists)
        self._buf_cap = 2000
        self._buf: list[tuple] = []
        self._buf_pos = 0
        self._learn_steps = 0

    def _oh(self, s: int) -> np.ndarray:
        x = np.zeros(self.state_count, dtype=np.float32)
        x[s] = 1.0
        return x

    def _fwd(self, x: np.ndarray, target: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        W1, b1 = (self._tW1, self._tb1) if target else (self._W1, self._b1)
        W2, b2 = (self._tW2, self._tb2) if target else (self._W2, self._b2)
        W3, b3 = (self._tW3, self._tb3) if target else (self._W3, self._b3)
        z1 = x @ W1 + b1; a1 = np.maximum(0.0, z1)
        z2 = a1 @ W2 + b2; a2 = np.maximum(0.0, z2)
        return a1, a2, a2 @ W3 + b3

    def _push(self, s, a, r, ns, done):
        item = (s, a, r, ns, done)
        if len(self._buf) < self._buf_cap:
            self._buf.append(item)
        else:
            self._buf[self._buf_pos] = item
        self._buf_pos = (self._buf_pos + 1) % self._buf_cap

    def _learn(self) -> None:
        if len(self._buf) < self.batch_size:
            return
        idx = self._rng_np.choice(len(self._buf), self.batch_size, replace=False)
        batch = [self._buf[i] for i in idx]
        n = len(batch)
        dW3 = np.zeros_like(self._W3)
        db3 = np.zeros_like(self._b3)
        dW2 = np.zeros_like(self._W2)
        db2 = np.zeros_like(self._b2)
        dW1 = np.zeros_like(self._W1)
        db1 = np.zeros_like(self._b1)
        for s, a, r, ns, done in batch:
            x = self._oh(s); xn = self._oh(ns)
            a1, a2, q = self._fwd(x)
            _, _, qt = self._fwd(xn, target=True)
            target = r if done else r + self.gamma * float(np.max(qt))
            err = q[a] - target
            do = np.zeros(self.action_count); do[a] = err
            da2 = do @ self._W3.T; dz2 = da2 * (a2 @ self._W2 + self._b2 > 0)
            da1 = dz2 @ self._W2.T; dz1 = da1 * (x @ self._W1 + self._b1 > 0)
            dW3 += a2[:, None] * do[None, :]; db3 += do
            dW2 += a1[:, None] * dz2[None, :]; db2 += dz2
            dW1 += x[:, None] * dz1[None, :]; db1 += dz1
        self._W3 -= self.lr * dW3 / n; self._b3 -= self.lr * db3 / n
        self._W2 -= self.lr * dW2 / n; self._b2 -= self.lr * db2 / n
        self._W1 -= self.lr * dW1 / n; self._b1 -= self.lr * db1 / n
        self._learn_steps += 1
        if self._learn_steps % self.target_update_freq == 0:
            self._tW1, self._tb1 = self._W1.copy(), self._b1.copy()
            self._tW2, self._tb2 = self._W2.copy(), self._b2.copy()
            self._tW3, self._tb3 = self._W3.copy(), self._b3.copy()

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            if self._rng_py.random() < self.epsilon:
                a = self._rng_py.randrange(self.action_count)
            else:
                _, _, q = self._fwd(self._oh(s))
                a = int(np.argmax(q))
            ns, r, done, _, _ = self.env.step(a)
            self._push(s, a, r, ns, done)
            self._learn()
            total += r; length += 1; s = ns
            if done:
                break
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return total, length

    def policy(self) -> list[int]:
        pol = []
        for s in range(self.state_count):
            _, _, q = self._fwd(self._oh(s))
            pol.append(int(np.argmax(q)))
        return pol

    def values(self) -> list[float]:
        return [float(np.max(self._fwd(self._oh(s))[2])) for s in range(self.state_count)]

    def evaluate(self, episodes: int = 5) -> tuple[float, float]:
        pol = self.policy()
        rewards: list[float] = []
        for _ in range(episodes):
            s = self.env.reset()
            total = 0.0
            for _ in range(self.max_episode_steps):
                a = pol[s]
                ns, r, term, _, _ = self.env.step(a)
                total += r; s = ns
                if term:
                    break
            rewards.append(total)
        return statistics.fmean(rewards), statistics.pstdev(rewards) if len(rewards) > 1 else 0.0


def make_algo(algo_id: str, env, seed: int, **kwargs):
    mapping = {
        "value-iteration-v1": ValueIterationAlgo,
        "policy-iteration-v1": PolicyIterationAlgo,
        "td0-v1": TD0Algo,
        "sarsa-v1": SarsaAlgo,
        "q-learning-v1": QLearningAlgo,
        "monte-carlo-v1": MonteCarloAlgo,
        "tdn-v1": TDNAlgo,
        "dqn-v1": DQNAlgo,
    }
    if algo_id not in mapping:
        raise ValueError(f"Unknown algorithm: {algo_id}")
    algo = mapping[algo_id](env, seed)
    if "alpha" in kwargs:
        algo.alpha = float(kwargs["alpha"])
    if "gamma" in kwargs:
        algo.gamma = float(kwargs["gamma"])
    if "epsilon" in kwargs:
        algo.epsilon = float(kwargs["epsilon"])
    if "n" in kwargs and hasattr(algo, "n"):
        algo.n = max(1, int(kwargs["n"]))
    return algo


# ── Training logic ────────────────────────────────────────────────────────────

Snapshot = dict
SPEED_TO_INTERVAL = {"0.5x": 2.0, "1x": 1.0, "2x": 0.5, "4x": 0.25}

ENV_CHOICES = [
    "gridworld-v1", "cliffwalking-v1", "frozenlake-v1",
    "maze-v1", "fourrooms-v1", "windy-gridworld-v1",
    "cartpole-v1", "blackjack-v1",
    "car-rental-v1", "random-walk-v1", "student-mdp-v1",
]
ALGO_CHOICES = [
    "value-iteration-v1", "policy-iteration-v1",
    "td0-v1", "sarsa-v1", "q-learning-v1", "monte-carlo-v1",
    "tdn-v1",
    "dqn-v1",
]


def run_training(env_id: str, algo_id: str, seed: int, max_steps: int, hp_alpha: float = 0.1, hp_gamma: float = 0.99, hp_epsilon: float = 0.1, hp_n: int = 5):
    try:
        env = make_env(env_id)
        algo = make_algo(algo_id, env, int(seed), alpha=hp_alpha, gamma=hp_gamma, epsilon=hp_epsilon, n=hp_n)
        rewards: list[float] = []
        lengths: list[int] = []
        snapshots: list[Snapshot] = []

        for step_i in range(int(max_steps)):
            r, ll = algo.train_step()
            rewards.append(float(r))
            lengths.append(int(ll))
            snapshots.append({
                "step": step_i + 1,
                "policy": algo.policy(),
                "values": algo.values(),
                "env_state": env.snapshot(),
                "rewards": rewards.copy(),
                "lengths": lengths.copy(),
            })

        eval_mean, eval_std = algo.evaluate(episodes=5)
        last = snapshots[-1]
        grid_html = build_env_html(last["env_state"], last["policy"], last["values"])
        curves_html = build_curves_html(rewards, lengths)
        traj_html = build_trajectory_html(last["env_state"].get("trajectory", []))
        summary = {
            "status": "completed", "env_id": env_id, "algo_id": algo_id,
            "seed": int(seed), "steps": int(max_steps),
            "metrics": {
                "mean_episode_reward": round(statistics.fmean(rewards), 4) if rewards else 0.0,
                "last_reward": round(rewards[-1], 4) if rewards else 0.0,
                "eval_mean_reward": round(eval_mean, 4),
                "eval_std_reward": round(eval_std, 4),
            },
        }
        slider_upd = gr.update(minimum=0, maximum=len(snapshots) - 1, value=len(snapshots) - 1, step=1)
        return snapshots, grid_html, curves_html, traj_html, summary, json.dumps(summary, indent=2), slider_upd
    except Exception as exc:  # noqa: BLE001
        err = {"status": "error", "error": str(exc)}
        err_html = (
            f"<div style='padding:10px;border:1px solid #fca5a5;background:#fef2f2;"
            f"border-radius:8px;'><b>Error:</b> {exc}</div>"
        )
        return [], err_html, err_html, err_html, err, json.dumps(err, indent=2), gr.update(minimum=0, maximum=0, value=0)


def render_snapshot(step_idx: int, snapshots: list) -> tuple[str, str, str]:
    if not snapshots:
        return "", "", ""
    idx = max(0, min(int(step_idx), len(snapshots) - 1))
    snap = snapshots[idx]
    return (
        build_env_html(snap["env_state"], snap["policy"], snap["values"]),
        build_curves_html(snap["rewards"], snap["lengths"]),
        build_trajectory_html(snap["env_state"].get("trajectory", [])),
    )


def advance_step(current: int, snapshots: list) -> tuple[int, str, str, str]:
    if not snapshots:
        return 0, "", "", ""
    nxt = (int(current) + 1) % len(snapshots)
    g, c, t = render_snapshot(nxt, snapshots)
    return nxt, g, c, t


def reset_to_start(snapshots: list) -> tuple[int, int, str, str, str]:
    g, c, t = render_snapshot(0, snapshots)
    return 0, 0, g, c, t


def run_comparison(env_id: str, algo1_id: str, algo2_id: str, seed: int, max_steps: int, hp_alpha: float = 0.1, hp_gamma: float = 0.99, hp_epsilon: float = 0.1, hp_n: int = 5):
    """Run two algorithms on the same env/seed and return side-by-side results."""
    try:
        results = []
        for algo_id in (algo1_id, algo2_id):
            env = make_env(env_id)
            algo = make_algo(algo_id, env, int(seed), alpha=hp_alpha, gamma=hp_gamma, epsilon=hp_epsilon, n=hp_n)
            rewards: list[float] = []
            lengths: list[int] = []
            for _ in range(int(max_steps)):
                r, ll = algo.train_step()
                rewards.append(float(r))
                lengths.append(int(ll))
            pol = algo.policy()
            vals = algo.values()
            env_state = env.snapshot()
            results.append({"algo_id": algo_id, "policy": pol, "values": vals,
                            "env_state": env_state, "rewards": rewards, "lengths": lengths})

        r1, r2 = results[0], results[1]
        a1_name = algo1_id.replace("-v1", "").replace("-", " ").title()
        a2_name = algo2_id.replace("-v1", "").replace("-", " ").title()

        grid1 = build_env_html(r1["env_state"], r1["policy"], r1["values"], title=f"[{a1_name}]")
        grid2 = build_env_html(r2["env_state"], r2["policy"], r2["values"], title=f"[{a2_name}]")
        curves = build_curves_html(
            r1["rewards"], r1["lengths"],
            compare_rewards=r2["rewards"],
            compare_lengths=r2["lengths"],
            compare_label=a2_name,
        )
        summary = {
            "status": "completed",
            "env_id": env_id, "seed": int(seed), "steps": int(max_steps),
            algo1_id: {
                "mean_reward": round(statistics.fmean(r1["rewards"]), 4) if r1["rewards"] else 0.0,
                "last_reward": round(r1["rewards"][-1], 4) if r1["rewards"] else 0.0,
            },
            algo2_id: {
                "mean_reward": round(statistics.fmean(r2["rewards"]), 4) if r2["rewards"] else 0.0,
                "last_reward": round(r2["rewards"][-1], 4) if r2["rewards"] else 0.0,
            },
        }
        return grid1, grid2, curves, json.dumps(summary, indent=2)
    except Exception as exc:  # noqa: BLE001
        err_html = (
            f"<div style='padding:10px;border:1px solid #fca5a5;background:#fef2f2;"
            f"border-radius:8px;'><b>Error:</b> {exc}</div>"
        )
        return err_html, err_html, err_html, json.dumps({"status": "error", "error": str(exc)}, indent=2)


# ── CartPole Playground helpers ───────────────────────────────────────────────

_CP_ALGO_CHOICES = ["sarsa-v1", "q-learning-v1", "monte-carlo-v1", "dqn-v1"]


def _cartpole_run_episode(env, policy: list[int], theta_0: float, x_0: float = 0.0,
                          max_steps: int = 400) -> list[dict]:
    """Run a single greedy episode from the given initial conditions and collect frames."""
    env._x = x_0
    env._x_dot = 0.0
    env._theta = theta_0
    env._theta_dot = 0.0
    env._step_count = 0
    state = env._encode(env._x, env._x_dot, env._theta, env._theta_dot)
    frames = [{"step": 0, "cart_position": x_0, "cart_velocity": 0.0,
               "pole_angle": theta_0, "pole_angular_velocity": 0.0,
               "action": -1, "done": False}]
    for _ in range(max_steps):
        action = policy[state] if state < len(policy) else 0
        state, _r, done, _, _ = env.step(action)
        frames.append({
            "step": env._step_count,
            "cart_position": round(env._x, 4),
            "cart_velocity": round(env._x_dot, 4),
            "pole_angle": round(env._theta, 4),
            "pole_angular_velocity": round(env._theta_dot, 4),
            "action": action, "done": done,
        })
        if done:
            break
    return frames


def _cp_frame_to_html(frame: dict, total_frames: int) -> str:
    """Render one episode frame as an SVG via build_cartpole_html."""
    env_state = {
        "cart_position": frame.get("cart_position", 0.0),
        "cart_velocity": frame.get("cart_velocity", 0.0),
        "pole_angle": frame.get("pole_angle", 0.0),
        "pole_angular_velocity": frame.get("pole_angular_velocity", 0.0),
        "x_threshold": 2.4,
        "theta_threshold": 0.2095,
    }
    step = frame.get("step", 0)
    action = frame.get("action", -1)
    done = frame.get("done", False)
    action_str = {0: " &nbsp;·&nbsp; ← push left", 1: " &nbsp;·&nbsp; → push right"}.get(action, "")
    bg = "#fef2f2" if done else "#f0fdf4"
    border = "#fca5a5" if done else "#bbf7d0"
    label = "💥 Pole fell!" if done else f"Step {step} / {total_frames - 1}"
    status = (f"<div style='padding:5px 10px;background:{bg};border:1px solid {border};"
              f"border-radius:7px;font-size:13px;margin-bottom:6px;'>{label}{action_str}</div>")
    return status + build_cartpole_html(env_state, [], [])


def cp_preview_initial(theta_deg: float) -> str:
    theta = theta_deg * math.pi / 180.0
    return _cp_frame_to_html(
        {"step": 0, "cart_position": 0.0, "cart_velocity": 0.0,
         "pole_angle": theta, "pole_angular_velocity": 0.0, "action": -1, "done": False}, 1)


def cp_train_and_run(algo_id: str, steps: int, seed: int, theta_deg: float):
    """Train algo on CartPole, then immediately run a greedy episode from theta_deg."""
    try:
        env = make_env("cartpole-v1")
        algo = make_algo(algo_id, env, int(seed))
        for _ in range(int(steps)):
            algo.train_step()
        pol = algo.policy()
        ev_mean, ev_std = algo.evaluate(episodes=5)
        frames = _cartpole_run_episode(env, pol, theta_deg * math.pi / 180.0)
        status = (f"<div style='padding:6px 12px;background:#f0fdf4;border:1px solid #bbf7d0;"
                  f"border-radius:8px;font-size:13px;'>✓ Trained <b>{int(steps)}</b> steps — "
                  f"eval: <b>{ev_mean:.1f} ± {ev_std:.1f}</b> &nbsp;·&nbsp; "
                  f"episode: <b>{len(frames) - 1}</b> steps survived</div>")
        slider_upd = gr.update(minimum=0, maximum=len(frames) - 1, value=0, step=1)
        return frames, slider_upd, _cp_frame_to_html(frames[0], len(frames)), status
    except Exception as exc:  # noqa: BLE001
        err = (f"<div style='padding:8px;background:#fef2f2;border:1px solid #fca5a5;"
               f"border-radius:8px;'><b>Error:</b> {exc}</div>")
        return [], gr.update(minimum=0, maximum=0, value=0), "", err


def cp_render_frame(idx: int, frames: list) -> str:
    if not frames:
        return ""
    return _cp_frame_to_html(frames[max(0, min(int(idx), len(frames) - 1))], len(frames))


def cp_advance_step(current: int, frames: list):
    if not frames:
        return 0, ""
    nxt = current + 1 if current < len(frames) - 1 else current
    return nxt, _cp_frame_to_html(frames[nxt], len(frames))


def cp_reset_episode(frames: list):
    if not frames:
        return 0, 0, ""
    return 0, 0, _cp_frame_to_html(frames[0], len(frames))


# ── Hyperparameter theory ─────────────────────────────────────────────────────

_HP_THEORY = {
    "alpha": (
        "Each update moves α × (target − current) toward the target. "
        "<b>α→0</b>: extremely slow learning, very stable. "
        "<b>α→1</b>: overwrites entirely with each new observation (unstable). "
        "Typical: 0.01–0.3."
    ),
    "gamma": (
        "Discount on future rewards. Effective horizon ≈ 1/(1−γ) steps. "
        "<b>γ→0</b>: myopic — only values immediate reward. "
        "<b>γ→1</b>: far-sighted — long-term consequences matter equally. "
        "Use γ&lt;1 to guarantee convergence in continuing tasks."
    ),
    "epsilon": (
        "Fraction of steps taken randomly for exploration. "
        "<b>ε→0</b>: pure exploitation (risk: local optima). "
        "<b>ε→1</b>: pure random exploration (learns nothing from Q). "
        "Typical: 0.05–0.2. Decay ε over time for best results."
    ),
    "n": (
        "Number of look-ahead steps before bootstrapping. "
        "<b>n=1</b>: Sarsa/Q-learning — low variance, high bias, fast updates. "
        "<b>n→∞</b>: Monte Carlo — unbiased returns, high variance. "
        "<b>n=3–8</b>: best bias–variance trade-off for most MDPs. "
        "Only active for TD(N)."
    ),
}

_HP_USED: dict[str, set[str]] = {
    "value-iteration-v1":  {"gamma"},
    "policy-iteration-v1": {"gamma"},
    "td0-v1":              {"alpha", "gamma", "epsilon"},
    "sarsa-v1":            {"alpha", "gamma", "epsilon"},
    "q-learning-v1":       {"alpha", "gamma", "epsilon"},
    "monte-carlo-v1":      {"gamma", "epsilon"},
    "tdn-v1":              {"alpha", "gamma", "epsilon", "n"},
    "dqn-v1":              {"alpha", "gamma", "epsilon"},
}


def build_hp_html(algo_id: str, alpha: float, gamma: float, epsilon: float, n: int) -> str:
    used = _HP_USED.get(algo_id, set())
    rows = []
    sym = {"alpha": "α", "gamma": "γ", "epsilon": "ε", "n": "n"}
    for key, val in [("alpha", alpha), ("gamma", gamma), ("epsilon", epsilon), ("n", n)]:
        if key not in used:
            continue
        rows.append(
            f"<div style='margin-bottom:8px;padding:6px 8px;"
            f"background:#f8fafc;border-left:3px solid #3b82f6;border-radius:0 6px 6px 0;'>"
            f"<b style='font-size:12px;color:#1e40af;'>{sym[key]} = {val}</b>"
            f"<p style='font-size:11px;color:#475569;margin:3px 0 0 0;line-height:1.5;'>"
            f"{_HP_THEORY[key]}</p></div>"
        )
    if not rows:
        return "<div style='font-size:11px;color:#94a3b8;padding:4px;'>No tunable hyperparams for this algorithm.</div>"
    return (
        "<div style='border:1px solid #e2e8f0;border-radius:10px;padding:10px;background:#fafbfc;'>"
        "<b style='font-size:12px;color:#334155;'>Hyperparameter Theory</b>"
        "<div style='margin-top:8px;'>" + "".join(rows) + "</div></div>"
    )


# ── Bandit Lab ─────────────────────────────────────────────────────────────────


def _build_bandit_html(
    rewards_smooth: list[float],
    optimal_smooth: list[float],
    q_star: list[float],
    q_est: list[float],
    algo_label: str,
    k: int,
    steps: int,
) -> str:
    opt_pct = [v * 100.0 for v in optimal_smooth]
    sp_r = sparkline(rewards_smooth, "#e05c3a", f"Average Reward — {algo_label}")
    sp_o = sparkline(opt_pct, "#3f6fb5", "% Optimal Action Selected")

    # Bar chart: estimated Q vs true Q*
    all_vals = q_star + q_est
    vmin_b = min(all_vals) - 0.2
    vmax_b = max(all_vals) + 0.2
    span = max(vmax_b - vmin_b, 1e-6)

    BAR_W, ROW_H, LABEL_W = 340, 18, 30
    inner_w = BAR_W - LABEL_W - 8
    svg_h = k * ROW_H + 32
    zero_frac = (-vmin_b) / span
    zero_x = LABEL_W + 4 + int(zero_frac * inner_w)

    rows_svg = ""
    for i in range(k):
        y = 24 + i * ROW_H
        is_opt = (i == int(np.argmax(q_star)))
        outline = "stroke='#f59e0b' stroke-width='1.5'" if is_opt else ""

        # True Q* (light blue)
        q_px = int(((q_star[i] - vmin_b) / span) * inner_w)
        x_start = min(zero_x, LABEL_W + 4 + q_px)
        bar_w = abs(q_px - (zero_x - LABEL_W - 4))
        rows_svg += f"<rect x='{x_start}' y='{y}' width='{max(bar_w,1)}' height='{ROW_H-3}' fill='#93c5fd' rx='2' {outline}/>"

        # Estimated Q (dark overlay)
        e_px = int(((q_est[i] - vmin_b) / span) * inner_w)
        x_start_e = min(zero_x, LABEL_W + 4 + e_px)
        bar_w_e = abs(e_px - (zero_x - LABEL_W - 4))
        rows_svg += f"<rect x='{x_start_e}' y='{y}' width='{max(bar_w_e,1)}' height='{ROW_H-3}' fill='#1d4ed8' opacity='0.55' rx='2'/>"

        star = "★ " if is_opt else ""
        rows_svg += (
            f"<text x='{LABEL_W}' y='{y + ROW_H - 5}' font-size='9' fill='#475569' text-anchor='end'>"
            f"{star}A{i}</text>"
        )

    legend = (
        f"<text x='{LABEL_W + 4}' y='14' font-size='9' fill='#93c5fd' font-weight='600'>█ True Q*</text>"
        f"<text x='{LABEL_W + 60}' y='14' font-size='9' fill='#1d4ed8' font-weight='600'>█ Estimated Q</text>"
        f"<text x='{LABEL_W + 135}' y='14' font-size='9' fill='#f59e0b' font-weight='600'>★ Optimal arm</text>"
    )
    bar_svg = (
        f"<svg viewBox='0 0 {BAR_W} {svg_h}' style='width:100%;max-width:{BAR_W}px;height:{svg_h}px;display:block;'>"
        f"{legend}"
        f"<line x1='{zero_x}' y1='18' x2='{zero_x}' y2='{svg_h - 4}' stroke='#cbd5e1' stroke-width='1' stroke-dasharray='3 2'/>"
        f"{rows_svg}</svg>"
    )
    bar_html = (
        "<div style='padding:8px;border:1px solid #e3e8ee;border-radius:8px;margin-top:8px;'>"
        f"<b style='font-size:12px;'>Q Estimates after {steps} steps</b>"
        f"{bar_svg}</div>"
    )

    final_opt = optimal_smooth[-1] * 100 if optimal_smooth else 0.0
    final_r = rewards_smooth[-1] if rewards_smooth else 0.0
    opt_arm = int(np.argmax(q_star))
    summary = (
        f"<div style='font-size:11px;color:#64748b;padding:4px 0 8px 0;'>"
        f"k={k} arms · {steps} steps · optimal arm = A{opt_arm} (Q*={q_star[opt_arm]:.2f}) · "
        f"last avg reward = {final_r:.3f} · final % optimal = {final_opt:.1f}%</div>"
    )

    return (
        "<div>"
        f"<h3 style='margin:0 0 8px 0;font-size:14px;'>Bandit Lab — {algo_label}</h3>"
        f"{summary}"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;'>"
        f"{sp_r}{sp_o}</div>"
        f"{bar_html}</div>"
    )


_BANDIT_ALGO_LABELS = {
    "eps-greedy": "ε-Greedy",
    "ucb": "UCB1",
    "gradient": "Gradient Bandit",
    "thompson": "Thompson Sampling",
}


def run_bandit(algo_type: str, k: int, steps: int, seed: int,
               epsilon: float, c: float, alpha: float) -> str:
    try:
        k, steps, seed = int(k), int(steps), int(seed)
        env = StationaryBanditEnv(k=k, seed=seed)

        if algo_type == "eps-greedy":
            algo = EpsGreedyBandit(k=k, epsilon=epsilon, seed=seed)
        elif algo_type == "ucb":
            algo = UCBBandit(k=k, c=c, seed=seed)
        elif algo_type == "gradient":
            algo = GradientBandit(k=k, alpha=alpha, seed=seed)
        elif algo_type == "thompson":
            algo = ThompsonSamplingBandit(k=k, seed=seed)
        else:
            return f"<div style='color:red;'>Unknown algorithm: {algo_type}</div>"

        rewards_raw: list[float] = []
        optimal_raw: list[float] = []
        for _ in range(steps):
            a = algo.select_action()
            r = env.step(a)
            algo.update(a, r)
            rewards_raw.append(r)
            optimal_raw.append(1.0 if a == env.optimal_action else 0.0)

        def smooth(vals: list[float], target: int = 200) -> list[float]:
            n_vals = len(vals)
            if n_vals <= target:
                return vals
            bucket = n_vals // target
            return [statistics.fmean(vals[i * bucket:(i + 1) * bucket]) for i in range(target)]

        label = _BANDIT_ALGO_LABELS.get(algo_type, algo_type)
        return _build_bandit_html(
            smooth(rewards_raw), smooth(optimal_raw),
            env.q_star, algo.q_estimates,
            label, k, steps,
        )
    except Exception as exc:
        return (
            f"<div style='padding:10px;border:1px solid #fca5a5;background:#fef2f2;"
            f"border-radius:8px;'><b>Error:</b> {exc}</div>"
        )


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="RL Atlas — RL Playground", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# RL Atlas — Reinforcement Learning Playground\n"
        "Tabular RL + Deep RL (DQN) on grid environments, CartPole, and Blackjack. "
        "Train, replay step-by-step, inspect algorithm formulas, and compare algorithms side-by-side."
    )

    with gr.Tabs():

        # ── Tab 1: Single Run ─────────────────────────────────────────────────
        with gr.Tab("Single Run"):

            with gr.Row():
                with gr.Column(scale=1):
                    env_dd = gr.Dropdown(label="Environment", choices=ENV_CHOICES, value="gridworld-v1")
                    algo_dd = gr.Dropdown(label="Algorithm", choices=ALGO_CHOICES, value="q-learning-v1")
                    algo_info_html = gr.HTML(value=build_algo_info_html("q-learning-v1", "gridworld-v1"))
                with gr.Column(scale=1):
                    seed_num = gr.Number(label="Seed", value=42, precision=0)
                    max_steps_sl = gr.Slider(label="Training Steps", minimum=10, maximum=100000, value=200, step=10)
                    run_btn = gr.Button("Run Training", variant="primary")
                    with gr.Accordion("⚙ Hyperparameters", open=False):
                        hp_alpha_sl = gr.Slider(label="α (learning rate)", minimum=0.001, maximum=1.0, value=0.1, step=0.001)
                        hp_gamma_sl = gr.Slider(label="γ (discount)", minimum=0.0, maximum=1.0, value=0.99, step=0.01)
                        hp_eps_sl   = gr.Slider(label="ε (exploration)", minimum=0.0, maximum=1.0, value=0.1, step=0.01)
                        hp_n_sl     = gr.Slider(label="n  (TD steps, only TD(N))", minimum=1, maximum=100, value=5, step=1)
                        hp_info_html = gr.HTML(value=build_hp_html("q-learning-v1", 0.1, 0.99, 0.1, 5))

            # Replay controls
            with gr.Group():
                gr.Markdown("**Replay**")
                step_slider = gr.Slider(label="Step", minimum=0, maximum=59, value=59, step=1)
                with gr.Row():
                    play_btn = gr.Button("Play", scale=1)
                    pause_btn = gr.Button("Pause", scale=1)
                    reset_btn_single = gr.Button("Reset", scale=1)
                    speed_radio = gr.Radio(["0.5x", "1x", "2x", "4x"], value="1x", label="Speed", scale=3)

            # Outputs
            with gr.Row():
                with gr.Column(scale=3):
                    grid_out = gr.HTML()
                with gr.Column(scale=2):
                    curves_out = gr.HTML()
            traj_out = gr.HTML()

            with gr.Accordion("Summary JSON", open=False):
                summary_json_out = gr.JSON()
                summary_text_out = gr.Textbox(label="Raw JSON", lines=10)

            # State
            snapshots_state = gr.State([])
            current_step_state = gr.State(0)
            timer = gr.Timer(value=1.0, active=False)

            # Events: algo/env change → update info panel
            def on_algo_or_env_change(algo_id, env_id, alpha, gamma, epsilon, n):
                return build_algo_info_html(algo_id, env_id), build_hp_html(algo_id, alpha, gamma, epsilon, n)

            def on_hp_change(alpha, gamma, epsilon, n, algo_id, env_id):
                return build_hp_html(algo_id, alpha, gamma, epsilon, n)

            algo_dd.change(fn=on_algo_or_env_change, inputs=[algo_dd, env_dd, hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl], outputs=[algo_info_html, hp_info_html])
            env_dd.change(fn=on_algo_or_env_change, inputs=[algo_dd, env_dd, hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl], outputs=[algo_info_html, hp_info_html])
            hp_alpha_sl.change(fn=on_hp_change, inputs=[hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl, algo_dd, env_dd], outputs=[hp_info_html])
            hp_gamma_sl.change(fn=on_hp_change, inputs=[hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl, algo_dd, env_dd], outputs=[hp_info_html])
            hp_eps_sl.change(fn=on_hp_change, inputs=[hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl, algo_dd, env_dd], outputs=[hp_info_html])
            hp_n_sl.change(fn=on_hp_change, inputs=[hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl, algo_dd, env_dd], outputs=[hp_info_html])

            # Run
            run_btn.click(
                fn=run_training,
                inputs=[env_dd, algo_dd, seed_num, max_steps_sl, hp_alpha_sl, hp_gamma_sl, hp_eps_sl, hp_n_sl],
                outputs=[snapshots_state, grid_out, curves_out, traj_out,
                         summary_json_out, summary_text_out, step_slider],
            ).then(
                fn=lambda snaps: len(snaps) - 1 if snaps else 0,
                inputs=[snapshots_state], outputs=[current_step_state],
            )

            # Slider scrub
            step_slider.change(
                fn=render_snapshot,
                inputs=[step_slider, snapshots_state],
                outputs=[grid_out, curves_out, traj_out],
            ).then(fn=lambda s: int(s), inputs=[step_slider], outputs=[current_step_state])

            # Play / Pause / Reset
            play_btn.click(
                fn=lambda speed: gr.update(active=True, value=SPEED_TO_INTERVAL.get(speed, 1.0)),
                inputs=[speed_radio], outputs=[timer],
            )
            pause_btn.click(fn=lambda: gr.update(active=False), outputs=[timer])
            reset_btn_single.click(
                fn=reset_to_start, inputs=[snapshots_state],
                outputs=[current_step_state, step_slider, grid_out, curves_out, traj_out],
            )

            # Timer tick
            timer.tick(
                fn=advance_step,
                inputs=[current_step_state, snapshots_state],
                outputs=[current_step_state, grid_out, curves_out, traj_out],
            ).then(fn=lambda s: int(s), inputs=[current_step_state], outputs=[step_slider])

            speed_radio.change(
                fn=lambda speed: gr.update(value=SPEED_TO_INTERVAL.get(speed, 1.0)),
                inputs=[speed_radio], outputs=[timer],
            )

        # ── Tab 2: Compare Algorithms ─────────────────────────────────────────
        with gr.Tab("Compare Algorithms"):
            gr.Markdown(
                "Run two algorithms on the same environment and seed. "
                "Grids and learning curves are shown side-by-side / overlaid."
            )

            with gr.Row():
                cmp_env_dd = gr.Dropdown(label="Environment", choices=ENV_CHOICES, value="cliffwalking-v1")
                cmp_seed = gr.Number(label="Seed", value=42, precision=0)
                cmp_steps = gr.Slider(label="Training Steps", minimum=10, maximum=100000, value=200, step=10)

            with gr.Row():
                cmp_algo1 = gr.Dropdown(label="Algorithm A", choices=ALGO_CHOICES, value="sarsa-v1")
                cmp_algo2 = gr.Dropdown(label="Algorithm B", choices=ALGO_CHOICES, value="q-learning-v1")

            with gr.Row():
                cmp_algo1_info = gr.HTML(value=build_algo_info_html("sarsa-v1", "cliffwalking-v1"))
                cmp_algo2_info = gr.HTML(value=build_algo_info_html("q-learning-v1", "cliffwalking-v1"))

            with gr.Accordion("⚙ Hyperparameters (shared for both algorithms)", open=False):
                cmp_hp_alpha = gr.Slider(label="α (learning rate)", minimum=0.001, maximum=1.0, value=0.1, step=0.001)
                cmp_hp_gamma = gr.Slider(label="γ (discount)", minimum=0.0, maximum=1.0, value=0.99, step=0.01)
                cmp_hp_eps   = gr.Slider(label="ε (exploration)", minimum=0.0, maximum=1.0, value=0.1, step=0.01)
                cmp_hp_n     = gr.Slider(label="n  (TD steps, only TD(N))", minimum=1, maximum=100, value=5, step=1)
                cmp_hp_info  = gr.HTML(value=build_hp_html("sarsa-v1", 0.1, 0.99, 0.1, 5))

            cmp_run_btn = gr.Button("Run Comparison", variant="primary")

            with gr.Row():
                cmp_grid1 = gr.HTML()
                cmp_grid2 = gr.HTML()

            cmp_curves = gr.HTML()

            with gr.Accordion("Comparison Summary", open=False):
                cmp_summary = gr.Textbox(label="JSON", lines=14)

            # Info panels update on selection
            cmp_algo1.change(
                fn=lambda a, e: build_algo_info_html(a, e),
                inputs=[cmp_algo1, cmp_env_dd], outputs=[cmp_algo1_info],
            )
            cmp_algo2.change(
                fn=lambda a, e: build_algo_info_html(a, e),
                inputs=[cmp_algo2, cmp_env_dd], outputs=[cmp_algo2_info],
            )
            cmp_env_dd.change(
                fn=lambda e, a1, a2: (build_algo_info_html(a1, e), build_algo_info_html(a2, e)),
                inputs=[cmp_env_dd, cmp_algo1, cmp_algo2],
                outputs=[cmp_algo1_info, cmp_algo2_info],
            )
            def _cmp_hp_update(alpha, gamma, epsilon, n, a1, env):
                return build_hp_html(a1, alpha, gamma, epsilon, n)
            cmp_hp_alpha.change(fn=_cmp_hp_update, inputs=[cmp_hp_alpha, cmp_hp_gamma, cmp_hp_eps, cmp_hp_n, cmp_algo1, cmp_env_dd], outputs=[cmp_hp_info])
            cmp_hp_gamma.change(fn=_cmp_hp_update, inputs=[cmp_hp_alpha, cmp_hp_gamma, cmp_hp_eps, cmp_hp_n, cmp_algo1, cmp_env_dd], outputs=[cmp_hp_info])
            cmp_hp_eps.change(fn=_cmp_hp_update, inputs=[cmp_hp_alpha, cmp_hp_gamma, cmp_hp_eps, cmp_hp_n, cmp_algo1, cmp_env_dd], outputs=[cmp_hp_info])
            cmp_hp_n.change(fn=_cmp_hp_update, inputs=[cmp_hp_alpha, cmp_hp_gamma, cmp_hp_eps, cmp_hp_n, cmp_algo1, cmp_env_dd], outputs=[cmp_hp_info])

            cmp_run_btn.click(
                fn=run_comparison,
                inputs=[cmp_env_dd, cmp_algo1, cmp_algo2, cmp_seed, cmp_steps, cmp_hp_alpha, cmp_hp_gamma, cmp_hp_eps, cmp_hp_n],
                outputs=[cmp_grid1, cmp_grid2, cmp_curves, cmp_summary],
            )

        # ── Tab 3: CartPole Playground ─────────────────────────────────────────
        with gr.Tab("CartPole Playground"):
            gr.Markdown(
                "**Step 1 — Configure** algorithm and training steps. "
                "**Step 2 — Set initial angle** with the slider. "
                "**Step 3 — Click Train & Run Episode** to train and immediately replay the episode."
            )

            with gr.Row():
                with gr.Column(scale=1):
                    cp_algo_dd = gr.Dropdown(
                        label="Algorithm", choices=_CP_ALGO_CHOICES, value="q-learning-v1")
                    cp_seed = gr.Number(label="Seed", value=42, precision=0)
                    cp_train_steps = gr.Slider(
                        label="Training Steps", minimum=50, maximum=100000, value=500, step=50)
                    cp_train_status = gr.HTML()
                with gr.Column(scale=1):
                    cp_theta_sl = gr.Slider(
                        label="Initial pole angle (degrees)",
                        minimum=-10.0, maximum=10.0, value=5.0, step=0.5)
                    cp_setup_preview = gr.HTML(value=cp_preview_initial(5.0))
            cp_train_btn = gr.Button("Train & Run Episode", variant="primary")

            with gr.Group():
                gr.Markdown("**Episode Replay**")
                cp_step_slider = gr.Slider(label="Step", minimum=0, maximum=0, value=0, step=1)
                with gr.Row():
                    cp_play_btn = gr.Button("▶ Play", scale=1)
                    cp_pause_btn = gr.Button("⏸ Pause", scale=1)
                    cp_reset_ep_btn = gr.Button("↩ Reset", scale=1)
                    cp_speed_radio = gr.Radio(
                        ["0.5x", "1x", "2x", "4x"], value="2x", label="Speed", scale=3)
                cp_frame_html = gr.HTML()

            cp_frames_state = gr.State([])
            cp_step_state = gr.State(0)
            cp_ep_timer = gr.Timer(value=0.5, active=False)

            cp_theta_sl.change(fn=cp_preview_initial, inputs=[cp_theta_sl],
                               outputs=[cp_setup_preview])

            cp_train_btn.click(fn=cp_train_and_run,
                               inputs=[cp_algo_dd, cp_train_steps, cp_seed, cp_theta_sl],
                               outputs=[cp_frames_state, cp_step_slider, cp_frame_html, cp_train_status]
                               ).then(fn=lambda: 0, outputs=[cp_step_state])

            cp_step_slider.change(fn=cp_render_frame,
                                  inputs=[cp_step_slider, cp_frames_state],
                                  outputs=[cp_frame_html]
                                  ).then(fn=lambda s: int(s),
                                         inputs=[cp_step_slider], outputs=[cp_step_state])

            cp_play_btn.click(
                fn=lambda spd: gr.update(active=True, value=SPEED_TO_INTERVAL.get(spd, 0.5)),
                inputs=[cp_speed_radio], outputs=[cp_ep_timer])
            cp_pause_btn.click(fn=lambda: gr.update(active=False), outputs=[cp_ep_timer])
            cp_reset_ep_btn.click(fn=cp_reset_episode, inputs=[cp_frames_state],
                                  outputs=[cp_step_state, cp_step_slider, cp_frame_html])

            cp_ep_timer.tick(fn=cp_advance_step,
                             inputs=[cp_step_state, cp_frames_state],
                             outputs=[cp_step_state, cp_frame_html]
                             ).then(fn=lambda s: int(s),
                                    inputs=[cp_step_state], outputs=[cp_step_slider])

            cp_speed_radio.change(
                fn=lambda spd: gr.update(value=SPEED_TO_INTERVAL.get(spd, 0.5)),
                inputs=[cp_speed_radio], outputs=[cp_ep_timer])

        # ── Tab 4: Bandit Lab ─────────────────────────────────────────────────
        with gr.Tab("Bandit Lab"):
            gr.Markdown(
                "**k-armed bandit algorithms.** Explore exploration strategies on a stationary "
                "Gaussian k-armed bandit. True arm values Q*(a) ~ N(0,1). "
                "Rewards ~ N(Q*(a), 1). Tracks average reward and % optimal arm selected."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    bandit_algo_dd = gr.Dropdown(
                        label="Algorithm",
                        choices=["eps-greedy", "ucb", "gradient", "thompson"],
                        value="eps-greedy",
                    )
                    bandit_k = gr.Slider(label="Arms (k)", minimum=2, maximum=20, value=10, step=1)
                    bandit_steps = gr.Slider(label="Steps", minimum=100, maximum=10000, value=1000, step=100)
                    bandit_seed = gr.Number(label="Seed", value=42, precision=0)
                with gr.Column(scale=1):
                    bandit_epsilon = gr.Slider(label="ε  (ε-greedy exploration rate)", minimum=0.0, maximum=1.0, value=0.1, step=0.01)
                    bandit_c = gr.Slider(label="c  (UCB confidence level)", minimum=0.1, maximum=5.0, value=2.0, step=0.1)
                    bandit_alpha = gr.Slider(label="α  (gradient bandit step size)", minimum=0.01, maximum=1.0, value=0.1, step=0.01)
                    gr.Markdown(
                        "**Algorithm guide:**\n"
                        "- **ε-Greedy**: simple baseline, tunes via ε\n"
                        "- **UCB1**: optimism under uncertainty, tunes via c\n"
                        "- **Gradient**: soft-max preferences, tunes via α\n"
                        "- **Thompson**: Bayesian Beta-Bernoulli, no tuning needed"
                    )
            bandit_run_btn = gr.Button("Run Bandit Experiment", variant="primary")
            bandit_out = gr.HTML()

            bandit_run_btn.click(
                fn=run_bandit,
                inputs=[bandit_algo_dd, bandit_k, bandit_steps, bandit_seed,
                        bandit_epsilon, bandit_c, bandit_alpha],
                outputs=[bandit_out],
            )


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860)
