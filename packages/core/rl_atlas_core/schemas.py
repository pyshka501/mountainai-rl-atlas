from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"


class TrainingEventType(StrEnum):
    TRAINING_STARTED = "training_started"
    EPISODE_FINISHED = "episode_finished"
    POLICY_UPDATED = "policy_updated"
    EVALUATION_FINISHED = "evaluation_finished"
    TRAINING_COMPLETED = "training_completed"
    ERROR = "error"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunBudget(BaseModel):
    max_steps: int = Field(default=200, ge=1, le=100_000)
    eval_interval: int = Field(default=10, ge=1, le=10_000)
    max_episode_steps: int = Field(default=200, ge=1, le=10_000)


class RenderOptions(BaseModel):
    include_snapshots: bool = True
    include_trajectories: bool = True


class RunConfig(BaseModel):
    schema_version: str = SCHEMA_VERSION
    env_id: str
    algo_id: str
    seed: int = Field(default=42, ge=0)
    hyperparameters: dict[str, float | int | bool] = Field(default_factory=dict)
    budget: RunBudget = Field(default_factory=RunBudget)
    render: RenderOptions = Field(default_factory=RenderOptions)


class TrainingEvent(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    type: TrainingEventType
    step: int = Field(default=0, ge=0)
    episode: int = Field(default=0, ge=0)
    metrics: dict[str, float | int] = Field(default_factory=dict)
    snapshot_refs: dict[str, str] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvaluationResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    mean_reward: float
    std_reward: float
    episodes: int
    policy_summary: dict[str, Any] = Field(default_factory=dict)


class CatalogEntry(BaseModel):
    schema_version: str = SCHEMA_VERSION
    id: str
    family: str
    name: str
    description: str
    supported_env_types: list[str]
    default_hyperparameters: dict[str, float | int | bool] = Field(default_factory=dict)
