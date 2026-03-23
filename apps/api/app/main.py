from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from rl_atlas_algos_tabular import ALGO_REGISTRY
from rl_atlas_core.catalog import ALGORITHM_CATALOG, ENVIRONMENT_CATALOG
from rl_atlas_core.schemas import RunConfig
from rl_atlas_envs_tabular import ENV_REGISTRY

from .artifacts import ArtifactManager
from .config import get_settings
from .storage import build_store, serialize_run_config

settings = get_settings()
store = build_store(settings.db_url)
artifacts = ArtifactManager(settings.data_dir)

app = FastAPI(title="RL Atlas API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/catalog")
def get_catalog() -> dict:
    return {
        "environments": [entry.model_dump() for entry in ENVIRONMENT_CATALOG],
        "algorithms": [entry.model_dump() for entry in ALGORITHM_CATALOG],
    }


@app.post("/runs")
def create_run(config: RunConfig) -> dict:
    if config.env_id not in ENV_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown env_id: {config.env_id}")
    if config.algo_id not in ALGO_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown algo_id: {config.algo_id}")

    run_id = str(uuid.uuid4())
    config_json = serialize_run_config(config.model_dump())
    store.create_run(
        run_id=run_id,
        config_json=config_json,
        env_id=config.env_id,
        algo_id=config.algo_id,
        seed=config.seed,
    )

    config_path = artifacts.write_config(run_id, config.model_dump())
    store.add_artifact(run_id, "config", str(config_path.relative_to(artifacts.data_dir)))

    return {
        "run_id": run_id,
        "status": "queued",
        "config": config.model_dump(),
    }


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    row = store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")
    row["config"] = json.loads(row["config_json"])
    row["artifacts"] = store.list_artifacts(run_id)
    return row


@app.get("/runs/{run_id}/artifacts")
def get_run_artifacts(run_id: str) -> dict:
    row = store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")

    run_dir = artifacts.run_dir(run_id)
    events_path = run_dir / "events.jsonl"
    trajectories_path = run_dir / "trajectories.jsonl"
    snapshots_dir = run_dir / "snapshots"
    snapshots = sorted(
        str(path.relative_to(artifacts.data_dir))
        for path in snapshots_dir.glob("*.json")
    )

    return {
        "run_id": run_id,
        "events_path": (
            str(events_path.relative_to(artifacts.data_dir))
            if events_path.exists()
            else None
        ),
        "trajectories_path": (
            str(trajectories_path.relative_to(artifacts.data_dir))
            if trajectories_path.exists()
            else None
        ),
        "snapshot_paths": snapshots,
        "artifacts": store.list_artifacts(run_id),
    }


@app.get("/runs/{run_id}/events")
async def stream_events(run_id: str):
    row = store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")

    events_path = artifacts.run_dir(run_id) / "events.jsonl"

    async def event_generator():
        position = 0
        while True:
            if events_path.exists():
                with events_path.open("r", encoding="utf-8") as handle:
                    handle.seek(position)
                    for line in handle:
                        payload = line.strip()
                        if not payload:
                            continue
                        parsed = json.loads(payload)
                        yield f"data: {json.dumps(parsed)}\n\n"
                    position = handle.tell()

            latest = store.get_run(run_id)
            if latest is None:
                break
            if latest["status"] in {"completed", "failed"}:
                if events_path.exists():
                    with events_path.open("r", encoding="utf-8") as handle:
                        handle.seek(position)
                        for line in handle:
                            payload = line.strip()
                            if payload:
                                parsed = json.loads(payload)
                                yield f"data: {json.dumps(parsed)}\n\n"
                        position = handle.tell()
                break

            await asyncio.sleep(settings.sse_poll_seconds)

    return StreamingResponse(event_generator(), media_type="text/event-stream")
