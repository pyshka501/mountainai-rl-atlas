# Deployment

## Reg.ru Baseline

Use Docker Compose + Nginx as reverse proxy.

Services:

- `web` (Next.js)
- `api` (FastAPI)
- `worker` (run execution)
- `nginx` (routing and static front)

## Hugging Face Mirror

Use `apps/demo-space` as a constrained public mirror.

- Docker Space runtime
- Short tabular presets only
- Forwards run requests to public RL Atlas API endpoint
