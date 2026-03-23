from __future__ import annotations

from dataclasses import dataclass, field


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
    name = "TabularGridEnv"
    env_type = "tabular"

    def __init__(self, spec: GridSpec, seed: int = 42):
        self.spec = spec
        self.seed = seed
        self._agent_state = spec.start_state
        self._visit_counts = [0 for _ in range(self.state_count)]
        self._current_trajectory: list[int] = []

    @property
    def state_count(self) -> int:
        return self.spec.width * self.spec.height

    @property
    def action_count(self) -> int:
        return 4

    def reset(self) -> int:
        self._agent_state = self.spec.start_state
        self._current_trajectory = [self._agent_state]
        self._visit_counts[self._agent_state] += 1
        return self._agent_state

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated = self.model_step(self._agent_state, action)
        info = {"from_state": self._agent_state, "to_state": next_state}

        if terminated:
            self._agent_state = next_state
        elif next_state in self.spec.cliff_states and self.spec.reset_on_cliff:
            self._agent_state = self.spec.start_state
            info["cliff_reset"] = True
        else:
            self._agent_state = next_state

        self._current_trajectory.append(self._agent_state)
        self._visit_counts[self._agent_state] += 1

        return self._agent_state, reward, terminated, False, info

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
            return state  # blocked — stay in place
        return next_state

    def is_terminal(self, state: int) -> bool:
        return state in self.spec.goal_states or state in self.spec.hole_states

    def render_state(self) -> dict:
        return {
            "width": self.spec.width,
            "height": self.spec.height,
            "agent_state": self._agent_state,
            "start_state": self.spec.start_state,
            "goal_states": sorted(self.spec.goal_states),
            "hole_states": sorted(self.spec.hole_states),
            "cliff_states": sorted(self.spec.cliff_states),
            "wall_states": sorted(self.spec.wall_states),
            "trajectory": self._current_trajectory,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
