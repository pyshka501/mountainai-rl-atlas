# Architecture

RL Atlas v1 separates concerns across adapters, event contracts, and presentation.

## Modules

- `apps/web`: Next.js UI for configuring runs and visualizing progress.
- `apps/api`: FastAPI endpoints for run lifecycle, catalog, SSE events, and artifacts.
- `packages/core`: schema and adapter contracts (`RunConfig`, `TrainingEvent`, `EvaluationResult`).
- `packages/envs/tabular`: environment adapters.
- `packages/algos/tabular`: algorithm adapters.

## Core Contracts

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

## Event Flow

1. API stores run config and marks run as queued.
2. Worker claims queued run and executes training loop.
3. Worker appends `TrainingEvent` objects into `events.jsonl`.
4. API streams the event file over SSE.
5. Web UI renders curves, policy/value snapshots, and trajectories from events.

## Storage

- Metadata: SQLite tables (`runs`, `metrics_summary`, `artifacts`).
- Artifacts: JSON files under `data/runs/<run_id>/`.
- MySQL path: abstract `RunStore` interface with a scaffolded `MySQLRunStore`.
