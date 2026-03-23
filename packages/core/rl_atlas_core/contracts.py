from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .schemas import EvaluationResult, TrainingEvent


class EnvironmentAdapter(Protocol):
    name: str
    env_type: str

    def reset(self) -> int:
        ...

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        ...

    def render_state(self) -> dict:
        ...

    def get_overlay_data(self) -> dict:
        ...


class AlgorithmAdapter(Protocol):
    name: str
    family: str
    supported_env_types: list[str]

    def initialize(self, env: EnvironmentAdapter, config: dict) -> None:
        ...

    def train_step(self) -> list[TrainingEvent]:
        ...

    def evaluate(self, n_episodes: int) -> EvaluationResult:
        ...

    def get_state_snapshot(self) -> dict:
        ...

    def export_code_bundle(self) -> Path:
        ...
