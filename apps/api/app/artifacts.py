from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rl_atlas_core.schemas import TrainingEvent


class ArtifactManager:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.runs_dir = self.data_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_config(self, run_id: str, config_dict: dict[str, Any]) -> Path:
        path = self.run_dir(run_id) / "config.json"
        path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
        return path

    def append_event(self, run_id: str, event: TrainingEvent) -> Path:
        path = self.run_dir(run_id) / "events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json())
            handle.write("\n")
        return path

    def write_snapshot(self, run_id: str, step: int, snapshot: dict[str, Any]) -> Path:
        snapshot_dir = self.run_dir(run_id) / "snapshots"
        snapshot_dir.mkdir(exist_ok=True)
        path = snapshot_dir / f"step_{step:05d}.json"
        path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        return path

    def append_trajectory(self, run_id: str, trajectory: dict[str, Any]) -> Path:
        path = self.run_dir(run_id) / "trajectories.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trajectory))
            handle.write("\n")
        return path
