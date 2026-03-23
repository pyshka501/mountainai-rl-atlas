# Quickstart

## Prerequisites

- Python 3.11+
- Node.js 20+
- `uv` for Python environment and dependency management

## Install

```bash
uv sync
```

## Run API

```bash
uv run uvicorn apps.api.app.main:app --reload --port 8000
```

## Run Worker

```bash
uv run python -m apps.api.app.worker
```

## Run Web

```bash
cd apps/web
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

Open `http://localhost:3000`.
