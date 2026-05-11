"""CartPole environment with discretized tabular state space.

Simulates the classic CartPole-v1 physics and discretizes the 4D continuous
state into 162 bins (3 × 3 × 6 × 3) for use with tabular RL algorithms.

Compatible with: SARSA, Q-Learning, Monte Carlo, DQN.
NOT compatible with: Value Iteration, Policy Iteration, TD(0)
  (no analytical model — model_step raises NotImplementedError).
"""
from __future__ import annotations

import math
import random


class CartPoleTabularEnv:
    """Discretized CartPole balancing task.

    Physical state: (cart_position, cart_velocity, pole_angle, pole_angular_velocity).
    Discretized state: encoded as flat integer from 3 × 3 × 6 × 3 bins.

    Actions: 0 = push left, 1 = push right.
    Reward: +1 per step while pole stays up; 0 on terminal step.
    Episode ends when |x| > 2.4 or |θ| > 12° (≈ 0.2095 rad).
    """

    env_type = "cartpole"
    name = "CartPole"

    # Physics constants (identical to OpenAI Gym CartPole-v1)
    _GRAVITY = 9.8
    _MASS_CART = 1.0
    _MASS_POLE = 0.1
    _TOTAL_MASS = 1.1
    _POLE_HALF_LEN = 0.5
    _POLE_MASS_LEN = 0.05   # mass_pole × half_length
    _FORCE_MAG = 10.0
    _TAU = 0.02             # seconds per step

    # Terminal thresholds
    _X_THRESHOLD = 2.4
    _THETA_THRESHOLD = 0.2095  # 12 degrees in radians

    # Discretization boundaries (each creates N+1 bins)
    _POS_BOUNDS = [-0.8, 0.8]            # 3 bins
    _VEL_BOUNDS = [-0.5, 0.5]            # 3 bins
    _ANG_BOUNDS = [-0.105, -0.042, 0.0, 0.042, 0.105]  # 6 bins
    _ANGVEL_BOUNDS = [-0.75, 0.75]       # 3 bins

    _N_POS = 3
    _N_VEL = 3
    _N_ANG = 6
    _N_ANGVEL = 3

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)
        # Continuous physics state
        self._x = 0.0
        self._x_dot = 0.0
        self._theta = 0.0
        self._theta_dot = 0.0
        self._step_count = 0
        self._current_trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return self._N_POS * self._N_VEL * self._N_ANG * self._N_ANGVEL

    @property
    def action_count(self) -> int:
        return 2

    @staticmethod
    def _digitize(val: float, bounds: list[float]) -> int:
        """Return 0-indexed bin index for val given bin boundary list."""
        for i, b in enumerate(bounds):
            if val < b:
                return i
        return len(bounds)

    def _encode_state(self, x: float, x_dot: float, theta: float, theta_dot: float) -> int:
        pb = self._digitize(x, self._POS_BOUNDS)
        vb = self._digitize(x_dot, self._VEL_BOUNDS)
        ab = self._digitize(theta, self._ANG_BOUNDS)
        avb = self._digitize(theta_dot, self._ANGVEL_BOUNDS)
        return (pb * self._N_VEL * self._N_ANG * self._N_ANGVEL
                + vb * self._N_ANG * self._N_ANGVEL
                + ab * self._N_ANGVEL
                + avb)

    def reset(self) -> int:
        """Reset to small random continuous state near origin."""
        self._x = self._rng.uniform(-0.05, 0.05)
        self._x_dot = self._rng.uniform(-0.05, 0.05)
        self._theta = self._rng.uniform(-0.05, 0.05)
        self._theta_dot = self._rng.uniform(-0.05, 0.05)
        self._step_count = 0
        state = self._encode_state(self._x, self._x_dot, self._theta, self._theta_dot)
        self._current_trajectory = [state]
        self._visit_counts[state] += 1
        return state

    def reset_to(self, x: float, x_dot: float = 0.0,
                 theta: float = 0.0, theta_dot: float = 0.0) -> int:
        """Reset to specific continuous state for episode replay."""
        self._x = x
        self._x_dot = x_dot
        self._theta = theta
        self._theta_dot = theta_dot
        self._step_count = 0
        state = self._encode_state(x, x_dot, theta, theta_dot)
        self._current_trajectory = [state]
        return state

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        force = self._FORCE_MAG if action == 1 else -self._FORCE_MAG

        cos_th = math.cos(self._theta)
        sin_th = math.sin(self._theta)

        temp = (force + self._POLE_MASS_LEN * self._theta_dot ** 2 * sin_th) / self._TOTAL_MASS
        theta_acc = (self._GRAVITY * sin_th - cos_th * temp) / (
            self._POLE_HALF_LEN * (4.0 / 3.0 - self._MASS_POLE * cos_th ** 2 / self._TOTAL_MASS)
        )
        x_acc = temp - self._POLE_MASS_LEN * theta_acc * cos_th / self._TOTAL_MASS

        self._x += self._TAU * self._x_dot
        self._x_dot += self._TAU * x_acc
        self._theta += self._TAU * self._theta_dot
        self._theta_dot += self._TAU * theta_acc
        self._step_count += 1

        terminated = (
            abs(self._x) > self._X_THRESHOLD
            or abs(self._theta) > self._THETA_THRESHOLD
        )
        reward = 0.0 if terminated else 1.0

        state = self._encode_state(self._x, self._x_dot, self._theta, self._theta_dot)
        self._current_trajectory.append(state)
        self._visit_counts[state] += 1

        return state, reward, terminated, False, {"step": self._step_count}

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        raise NotImplementedError(
            "CartPole has no analytical transition model. "
            "Use SARSA, Q-Learning, Monte Carlo, or DQN."
        )

    def is_terminal(self, state: int) -> bool:
        """No discrete terminal states — termination is physics-driven."""
        return False

    def render_state(self) -> dict:
        return {
            "env_type": "cartpole",
            "cart_position": round(self._x, 4),
            "cart_velocity": round(self._x_dot, 4),
            "pole_angle": round(self._theta, 4),
            "pole_angular_velocity": round(self._theta_dot, 4),
            "x_threshold": self._X_THRESHOLD,
            "theta_threshold": self._THETA_THRESHOLD,
            "state": self._encode_state(self._x, self._x_dot, self._theta, self._theta_dot),
            "step": self._step_count,
            "state_count": self.state_count,
            "action_count": self.action_count,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
