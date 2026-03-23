# API

## `GET /health`

Returns service health status.

## `GET /catalog`

Returns available environments and algorithms.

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

## `GET /runs/{run_id}`

Returns run metadata, status, config, artifacts, and summary metrics.

## `GET /runs/{run_id}/events`

Server-Sent Events stream of serialized training events.

## `GET /runs/{run_id}/artifacts`

Returns event/snapshot/trajectory references for the run.
