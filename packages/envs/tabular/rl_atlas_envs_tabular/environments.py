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


class MazeEnv(TabularGridEnv):
    """8×8 hand-crafted maze.

    Layout (. = open, # = wall):
        . . # . . . . .
        . . # . # # . .
        . . . . # . . .
        # # # . # . # #
        . . . . . . . #
        . . # # . # . .
        . . # . . # . .
        . . . . . . . .

    Start: top-left (0), Goal: bottom-right (63).
    """

    name = "Maze"

    def __init__(self, seed: int = 42):
        w = 8
        walls = {
            # row 0
            0 * w + 2,
            # row 1
            1 * w + 2, 1 * w + 4, 1 * w + 5,
            # row 2
            2 * w + 4,
            # row 3
            3 * w + 0, 3 * w + 1, 3 * w + 2, 3 * w + 4, 3 * w + 6, 3 * w + 7,
            # row 4
            4 * w + 7,
            # row 5
            5 * w + 2, 5 * w + 3, 5 * w + 5,
            # row 6
            6 * w + 2, 6 * w + 5,
        }
        spec = GridSpec(
            width=w,
            height=8,
            start_state=0,
            goal_states={63},
            wall_states=walls,
            step_reward=-1.0,
            goal_reward=20.0,
        )
        super().__init__(spec, seed=seed)


class FourRoomsEnv(TabularGridEnv):
    """Classic 4-room gridworld (9×9).

    Layout (# = wall, . = open, doorways at intersections):
        # # # # # # # # #
        # . . . # . . . #
        # . . . . . . . #   <- doorway at col 4
        # . . . # . . . #
        # . # # # # . # #   <- doorways at col 2 and col 6
        # . . . # . . . #
        # . . . . . . . #   <- doorway at col 4
        # . . . # . . . #
        # # # # # # # # #

    Start: room 1 top-left, Goal: room 4 bottom-right.
    """

    name = "FourRooms"

    def __init__(self, seed: int = 42):
        w = 9
        walls: set[int] = set()

        # Outer boundary
        for c in range(w):
            walls.add(0 * w + c)   # row 0
            walls.add(8 * w + c)   # row 8
        for r in range(1, 8):
            walls.add(r * w + 0)   # col 0
            walls.add(r * w + 8)   # col 8

        # Vertical wall at col=4 (rows 1–7), doorways at rows 2 and 6
        for r in range(1, 8):
            if r not in (2, 6):
                walls.add(r * w + 4)

        # Horizontal wall at row=4 (cols 1–7), doorways at cols 2 and 6
        for c in range(1, 8):
            if c not in (2, 6):
                walls.add(4 * w + c)

        spec = GridSpec(
            width=w,
            height=9,
            start_state=1 * w + 1,   # room 1: top-left
            goal_states={7 * w + 7},  # room 4: bottom-right
            wall_states=walls,
            step_reward=-1.0,
            goal_reward=20.0,
        )
        super().__init__(spec, seed=seed)


class WindyGridWorldEnv(TabularGridEnv):
    """Windy gridworld from Sutton & Barto Example 6.5.

    7 rows × 10 cols. Wind pushes the agent upward by column-dependent
    amounts: [0, 0, 0, 1, 1, 1, 2, 2, 1, 0].
    Start: (3, 0) = state 30.  Goal: (3, 7) = state 37.
    """

    name = "WindyGridWorld"
    _WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]

    def __init__(self, seed: int = 42):
        w = 10
        spec = GridSpec(
            width=w,
            height=7,
            start_state=3 * w,        # (3, 0)
            goal_states={3 * w + 7},  # (3, 7)
            step_reward=-1.0,
            goal_reward=0.0,
        )
        super().__init__(spec, seed=seed)

    def _move(self, state: int, action: int) -> int:
        w = self.spec.width
        h = self.spec.height
        row, col = divmod(state, w)

        # Apply chosen action
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(w - 1, col + 1)
        elif action == 2:
            row = min(h - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)

        # Apply upward wind for the destination column
        row = max(0, row - self._WIND[col])
        return row * w + col
