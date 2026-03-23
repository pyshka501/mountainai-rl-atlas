# Architecture

RL Atlas v1 splits responsibilities across web UI, API orchestration, background execution, and shared adapter contracts.

## High-Level Components

- `apps/web` (Next.js)
  - Reads catalog from API.
  - Creates runs via `POST /runs`.
  - Subscribes to SSE events from `/runs/{run_id}/events`.
  - Renders snapshots, trajectories, and learning curves.

- `apps/api` (FastAPI)
  - Validates run requests.
  - Persists run metadata.
  - Exposes catalog, run state, artifact metadata, and event stream endpoints.

- `apps/api/app/worker.py`
  - Polls queued runs.
  - Executes training using selected environment + algorithm adapters.
  - Emits events and writes artifacts.

- `packages/core`
  - Shared schemas (`RunConfig`, `TrainingEvent`, `EvaluationResult`).
  - Environment and algorithm catalog entries.

- `packages/envs/tabular` / `packages/algos/tabular`
  - Pluggable adapter implementations.

## Run Lifecycle

1. Client sends `RunConfig` to `POST /runs`.
2. API validates `env_id` and `algo_id` against registries.
3. API stores the run as `queued` in SQLite.
4. Worker claims the oldest queued run and marks it `running`.
5. Training loop emits `TrainingEvent` records into `events.jsonl`.
6. Snapshots (`snapshots/step_*.json`) and trajectories are persisted per step/episode.
7. API streams events over SSE until run reaches `completed` or `failed`.
8. Metrics summary is stored and run status finalized.

## Storage Model

- Metadata DB (`SQLiteRunStore`):
  - `runs`
  - `metrics_summary`
  - `artifacts`
- File artifacts (`ArtifactManager`):
  - `data/runs/<run_id>/config.json`
  - `data/runs/<run_id>/events.jsonl`
  - `data/runs/<run_id>/trajectories.jsonl`
  - `data/runs/<run_id>/snapshots/step_*.json`

## Core Adapter Contracts

### Environment Adapter

- `reset()`
- `step(action)`
- `render_state()`
- `get_overlay_data()`

### Algorithm Adapter

- `initialize(env, config)`
- `train_step() -> list[TrainingEvent]`
- `evaluate(n_episodes)`
- `get_state_snapshot()`
- `export_code_bundle()`

## Event Types

- `training_started`
- `episode_finished`
- `policy_updated`
- `evaluation_finished`
- `training_completed`
- `error`
