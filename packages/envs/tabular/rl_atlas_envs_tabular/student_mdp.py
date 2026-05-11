"""Student MDP (Книга, раздел 3.9 / пример 3.7).

A miniature MDP used in the textbook to illustrate value functions, the
Bellman equation and policy improvement on a graph rather than a grid.

States:
    s0  Занятия (Classes)
    s1  Рутуб   (Pub / scrolling)
    s2  Учёба   (Studying)
    s3  Сон     (Sleep, terminal)

Actions and deterministic dynamics (all transition probabilities = 1.0):

    Classes  → посещать   → Studying     r = -2
    Classes  → отвлечься  → Pub          r = -1
    Pub      → выйти      → Classes      r = -1
    Pub      → продолжить → Pub          r = -1
    Studying → сдать      → Sleep        r = +10
    Studying → учиться ещё → Studying    r = -2
    Sleep    → (any)      → Sleep        r = 0    (absorbing)

The optimal policy is "посещать → сдать", giving V*(Classes) = 7.0 at γ = 0.9.
This is a tiny but information-rich playground for Value Iteration, Policy
Iteration, TD(0), SARSA, Q-Learning and Monte Carlo. Visualised as a directed
graph rather than a grid.
"""
from __future__ import annotations


class StudentMDPEnv:
    """4-state graph MDP. Optimal V*(Classes) = 7 at γ = 0.9."""

    env_type = "graph-mdp"
    name = "StudentMDP"

    CLASSES = 0
    PUB = 1
    STUDYING = 2
    SLEEP = 3

    STATE_LABELS = ["Занятия", "Рутуб", "Учёба", "Сон"]
    STATE_LABELS_EN = ["Classes", "Pub", "Studying", "Sleep"]

    # Per-state action list (label, next_state, reward)
    _TRANSITIONS: dict[int, list[tuple[str, int, float]]] = {
        CLASSES:  [("посещать",   STUDYING, -2.0), ("отвлечься",  PUB,      -1.0)],
        PUB:      [("выйти",      CLASSES,  -1.0), ("продолжить", PUB,      -1.0)],
        STUDYING: [("сдать",      SLEEP,   +10.0), ("учиться ещё", STUDYING, -2.0)],
        SLEEP:    [("спать",      SLEEP,    0.0), ("спать",       SLEEP,    0.0)],
    }

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._state = self.CLASSES
        self._step_count = 0
        self._current_trajectory: list[int] = []
        self._visit_counts = [0] * self.state_count

    @property
    def state_count(self) -> int:
        return 4

    @property
    def action_count(self) -> int:
        return 2

    def reset(self) -> int:
        self._state = self.CLASSES
        self._step_count = 0
        self._current_trajectory = [self._state]
        self._visit_counts[self._state] += 1
        return self._state

    def is_terminal(self, state: int) -> bool:
        return state == self.SLEEP

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        action = max(0, min(self.action_count - 1, action))
        _label, next_state, reward = self._TRANSITIONS[state][action]
        return next_state, reward, self.is_terminal(next_state)

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated = self.model_step(self._state, action)
        self._state = next_state
        self._step_count += 1
        self._current_trajectory.append(self._state)
        self._visit_counts[self._state] += 1
        return self._state, reward, terminated, False, {"step": self._step_count}

    # ── Visualization ─────────────────────────────────────────────────────────

    def action_label(self, state: int, action: int) -> str:
        action = max(0, min(self.action_count - 1, action))
        return self._TRANSITIONS[state][action][0]

    def edges(self) -> list[dict]:
        """All directed (state, action) edges for rendering the MDP graph."""
        edges_list = []
        for s, transitions in self._TRANSITIONS.items():
            if s == self.SLEEP:
                continue
            for action_idx, (label, next_state, reward) in enumerate(transitions):
                edges_list.append({
                    "from": s,
                    "to": next_state,
                    "action": action_idx,
                    "label": label,
                    "reward": reward,
                })
        return edges_list

    def render_state(self) -> dict:
        return {
            "env_type": "graph-mdp",
            "state": self._state,
            "labels": list(self.STATE_LABELS),
            "labels_en": list(self.STATE_LABELS_EN),
            "edges": self.edges(),
            "terminal_states": [self.SLEEP],
            "step": self._step_count,
            "state_count": self.state_count,
            "action_count": self.action_count,
        }

    def get_overlay_data(self) -> dict:
        return {
            "visit_counts": self._visit_counts,
            "trajectory": self._current_trajectory,
        }
