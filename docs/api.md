# API

Base URL (local): `http://localhost:8000`

## `GET /health`

Returns service health status.

### Example Response

```json
{"status":"ok"}
```

## `GET /catalog`

Returns available environments and algorithms.

### Example Response Shape

```json
{
  "environments": [{"id": "gridworld-v1", "name": "GridWorld"}],
  "algorithms": [{"id": "q-learning-v1", "name": "Q-Learning"}]
}
```

## `POST /runs`

Creates a queued run.

### Request Body

```json
{
  "env_id": "gridworld-v1",
  "algo_id": "q-learning-v1",
  "seed": 42,
  "hyperparameters": {
    "alpha": 0.1,
    "gamma": 0.99,
    "epsilon": 0.1
  },
  "budget": {
    "max_steps": 40,
    "eval_interval": 10,
    "max_episode_steps": 60
  },
  "render": {
    "include_snapshots": true,
    "include_trajectories": true
  }
}
```

### Success Response

```json
{
  "run_id": "<uuid>",
  "status": "queued",
  "config": {"...": "..."}
}
```

### Validation Errors

- `400` if `env_id` is unknown.
- `400` if `algo_id` is unknown.

## `GET /runs/{run_id}`

Returns run metadata and status.

### Response Includes

- Run metadata (`id`, `status`, `step`, `episode`, timestamps).
- `config_json` + parsed `config`.
- `metrics_summary` (when available).
- Artifact registry entries from DB.

## `GET /runs/{run_id}/artifacts`

Returns resolved artifact paths for run files.

### Response Includes

- `events_path`
- `trajectories_path`
- `snapshot_paths`
- DB artifact records (`kind`, `path`, `created_at`)

## `GET /runs/{run_id}/events`

Server-Sent Events stream (`text/event-stream`) of serialized training events.

### Notes

- Stream tails `events.jsonl` incrementally.
- Stream ends after final events when run status becomes `completed` or `failed`.
- Typical event types: `training_started`, `episode_finished`, `evaluation_finished`, `training_completed`, `error`.

### Example

```bash
curl -N http://localhost:8000/runs/<run_id>/events
```

## OpenAPI UI

When running locally, interactive docs are available at:

- `http://localhost:8000/docs`
