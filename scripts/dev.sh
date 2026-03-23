#!/usr/bin/env bash
set -euo pipefail

uv run uvicorn apps.api.app.main:app --reload --port 8000 &
API_PID=$!

uv run python -m apps.api.app.worker &
WORKER_PID=$!

cleanup() {
  kill "$API_PID" "$WORKER_PID" 2>/dev/null || true
}
trap cleanup EXIT

cd apps/web
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
