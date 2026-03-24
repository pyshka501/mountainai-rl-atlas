from __future__ import annotations

from .blackjack import BlackjackEnv
from .cartpole import CartPoleTabularEnv
from .environments import (
    CliffWalkingEnv,
    FourRoomsEnv,
    FrozenLakeEnv,
    GridWorldEnv,
    MazeEnv,
    WindyGridWorldEnv,
)

ENV_REGISTRY = {
    "gridworld-v1": GridWorldEnv,
    "cliffwalking-v1": CliffWalkingEnv,
    "frozenlake-v1": FrozenLakeEnv,
    "maze-v1": MazeEnv,
    "fourrooms-v1": FourRoomsEnv,
    "windy-gridworld-v1": WindyGridWorldEnv,
    "cartpole-v1": CartPoleTabularEnv,
    "blackjack-v1": BlackjackEnv,
}


def make_environment(env_id: str, seed: int):
    if env_id not in ENV_REGISTRY:
        raise ValueError(f"Unknown environment id: {env_id}")
    return ENV_REGISTRY[env_id](seed=seed)
