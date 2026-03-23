from __future__ import annotations

from .environments import CliffWalkingEnv, FrozenLakeEnv, GridWorldEnv

ENV_REGISTRY = {
    "gridworld-v1": GridWorldEnv,
    "cliffwalking-v1": CliffWalkingEnv,
    "frozenlake-v1": FrozenLakeEnv,
}


def make_environment(env_id: str, seed: int):
    if env_id not in ENV_REGISTRY:
        raise ValueError(f"Unknown environment id: {env_id}")
    return ENV_REGISTRY[env_id](seed=seed)
