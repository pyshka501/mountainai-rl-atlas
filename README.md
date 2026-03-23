# RL Atlas

RL Atlas is a tabular-first reinforcement learning playground with live training streams, reproducible runs, and deployable web + API services.

## Monorepo layout

- `apps/web`: Next.js frontend for interactive experimentation.
- `apps/api`: FastAPI backend with SSE streaming and run lifecycle APIs.
- `apps/demo-space`: Hugging Face Space mirror app.
- `packages/core`: shared contracts and schemas.
- `packages/envs/tabular`: tabular environment adapters.
- `packages/algos/tabular`: tabular algorithm adapters.
- `docs`: MkDocs documentation.
- `tests`: unit, API, and integration tests.

## Quick start

```bash
uv sync
uv run pytest
```

Run API:

```bash
uv run uvicorn apps.api.app.main:app --reload --port 8000
```

Run worker:

```bash
uv run python -m apps.api.app.worker
```

Run web:

```bash
cd apps/web
npm install
npm run dev
```
