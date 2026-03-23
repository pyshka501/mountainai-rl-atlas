from __future__ import annotations

import random


def argmax(values: list[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for idx, value in enumerate(values[1:], start=1):
        if value > best_val:
            best_idx = idx
            best_val = value
    return best_idx


def epsilon_greedy(q_values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(q_values))
    return argmax(q_values)


def policy_arrows(policy: list[int]) -> list[str]:
    mapping = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    return [mapping.get(action, "·") for action in policy]
