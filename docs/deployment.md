# Deployment

## Docker Compose Baseline

The repository includes a production-style local stack:

- `api` - FastAPI app
- `worker` - queued run processor
- `web` - Next.js frontend
- `nginx` - reverse proxy in front of web + API

Start stack:

```bash
bash scripts/docker_up.sh
```

Endpoints:

- `http://localhost:8080` (recommended, via Nginx)
- `http://localhost:3000` (web direct)
- `http://localhost:8000` (API direct)

## Required Runtime Paths

- Persistent data volume mapped to `/data` in `api` and `worker` containers.
- SQLite database path: `/data/atlas.db`.
- Artifacts written under `/data/runs/<run_id>/`.

## Environment Variables

API/worker:

- `RL_ATLAS_DATA_DIR` (default: `data`)
- `RL_ATLAS_DB_URL` (default: `sqlite:///.../atlas.db`)
- `RL_ATLAS_SSE_POLL_SECONDS` (API stream polling interval)

Web:

- `NEXT_PUBLIC_API_URL` (browser-facing API URL)
- `RL_ATLAS_SERVER_API_URL` (server-side fetch URL for Next.js)

## Hugging Face Space (Gradio)

Public demo app:

- [https://huggingface.co/spaces/pyshka501/rl-atlas-demo](https://huggingface.co/spaces/pyshka501/rl-atlas-demo)

Implementation source in this repo:

- `apps/demo-space`

Notes:

- The Space app is self-contained and runs without the full API + worker stack.
- It is designed as a lightweight public mirror for tabular RL demos.
