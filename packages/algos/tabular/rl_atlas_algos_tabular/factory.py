from __future__ import annotations

from .adapters import (
    MonteCarloAdapter,
    PolicyIterationAdapter,
    QLearningAdapter,
    SarsaAdapter,
    TD0Adapter,
    ValueIterationAdapter,
)
from .dqn import DQNAdapter

ALGO_REGISTRY = {
    "value-iteration-v1": ValueIterationAdapter,
    "policy-iteration-v1": PolicyIterationAdapter,
    "td0-v1": TD0Adapter,
    "sarsa-v1": SarsaAdapter,
    "q-learning-v1": QLearningAdapter,
    "monte-carlo-v1": MonteCarloAdapter,
    "dqn-v1": DQNAdapter,
}


def make_algorithm(algo_id: str):
    if algo_id not in ALGO_REGISTRY:
        raise ValueError(f"Unknown algorithm id: {algo_id}")
    return ALGO_REGISTRY[algo_id]()
