# Quickstart

## Prerequisites

- Python 3.11+
- Node.js 20+
- `uv`

## 1) Install Dependencies

```bash
uv sync
cd apps/web && npm install
```

## 2) Start Services (Manual)

Run in three terminals.

Terminal 1 (API):

```bash
uv run uvicorn apps.api.app.main:app --reload --port 8000
```

Terminal 2 (Worker):

```bash
uv run python -m apps.api.app.worker
```

Terminal 3 (Web):

```bash
cd apps/web
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

Open `http://localhost:3000`.

## 3) Start Services (Single Command)

```bash
bash scripts/dev.sh
```

This script starts API + worker, then launches the web app.

## 4) Verify API Quickly

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## 5) Run a Minimal Training Job

```bash
curl -X POST http://localhost:8000/runs \
  -H "Content-Type: application/json" \
  -d '{
    "env_id": "gridworld-v1",
    "algo_id": "q-learning-v1",
    "seed": 42,
    "hyperparameters": {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
    "budget": {"max_steps": 20, "eval_interval": 5, "max_episode_steps": 40},
    "render": {"include_snapshots": true, "include_trajectories": true}
  }'
```

Then stream events:

```bash
curl -N http://localhost:8000/runs/<run_id>/events
```

## 6) Alternative: Docker Compose

```bash
bash scripts/docker_up.sh
```

- Nginx: `http://localhost:8080`
- Web: `http://localhost:3000`
- API: `http://localhost:8000`

## 7) Build Documentation

```bash
uv run mkdocs serve -a 127.0.0.1:8001
```

Open `http://127.0.0.1:8001`.
