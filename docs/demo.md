# Demo Space

## Public Gradio App

RL Atlas demo is available on Hugging Face Spaces:

- [https://huggingface.co/spaces/pyshka501/rl-atlas-demo](https://huggingface.co/spaces/pyshka501/rl-atlas-demo)

## Source in This Repository

- `apps/demo-space/app.py`
- `apps/demo-space/requirements.txt`
- `apps/demo-space/Dockerfile`

## Run Demo Locally

```bash
cd apps/demo-space
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860`.

## Functional Scope

- Single-run mode with step-by-step replay controls.
- Algorithm comparison mode with overlaid curves.
- Grid visualization with policy arrows and value heatmap.
- Supports the same tabular environment/algorithm IDs used in core catalog.

## Differences from Full RL Atlas Stack

- Demo Space is self-contained and does not depend on `apps/api` or worker queues.
- Full stack (`apps/web` + `apps/api` + worker) is intended for persistent run storage and SSE streaming.
