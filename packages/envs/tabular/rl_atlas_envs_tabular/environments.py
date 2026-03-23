from __future__ import annotations

from .base import GridSpec, TabularGridEnv


class GridWorldEnv(TabularGridEnv):
    name = "GridWorld"

    def __init__(self, seed: int = 42):
        spec = GridSpec(
            width=5,
            height=5,
            start_state=0,
            goal_states={24},
            step_reward=-1.0,
            goal_reward=10.0,
        )
        super().__init__(spec, seed=seed)


class CliffWalkingEnv(TabularGridEnv):
    name = "CliffWalking"

    def __init__(self, seed: int = 42):
        width = 12
        cliff_states = {3 * width + c for c in range(1, 11)}
        spec = GridSpec(
            width=width,
            height=4,
            start_state=3 * width,
            goal_states={3 * width + 11},
            cliff_states=cliff_states,
            step_reward=-1.0,
            goal_reward=0.0,
            cliff_reward=-100.0,
            reset_on_cliff=True,
        )
        super().__init__(spec, seed=seed)


class FrozenLakeEnv(TabularGridEnv):
    name = "FrozenLake"

    def __init__(self, seed: int = 42):
        width = 4
        holes = {
            1 * width + 1,
            1 * width + 3,
            2 * width + 3,
            3 * width + 0,
        }
        spec = GridSpec(
            width=width,
            height=4,
            start_state=0,
            goal_states={15},
            hole_states=holes,
            step_reward=0.0,
            goal_reward=1.0,
            hole_reward=0.0,
        )
        super().__init__(spec, seed=seed)
