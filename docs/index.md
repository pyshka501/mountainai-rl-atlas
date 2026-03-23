# RL Atlas

RL Atlas is a modular reinforcement learning playground for tabular methods, focused on reproducible experiments and live, inspectable training.

## Live Demo

- Hugging Face Space (Gradio): [pyshka501/rl-atlas-demo](https://huggingface.co/spaces/pyshka501/rl-atlas-demo)

## What RL Atlas Provides

- Web UI for configuring runs and visualizing policy/value updates.
- API + worker architecture for queued training jobs.
- SSE event stream (`/runs/{run_id}/events`) for live dashboards.
- Artifact persistence: config, snapshots, trajectories, event logs.
- Clean adapter contracts for adding new environments and algorithms.

## v1 Scope

### Environments

- `gridworld-v1`
- `cliffwalking-v1`
- `frozenlake-v1`
- `maze-v1`
- `fourrooms-v1`
- `windy-gridworld-v1`

### Algorithms

- `value-iteration-v1`
- `policy-iteration-v1`
- `td0-v1`
- `sarsa-v1`
- `q-learning-v1`
- `monte-carlo-v1`

## Core Principles

- Keep algorithm internals explicit and educational.
- Decouple UI from algorithm implementation with shared schemas.
- Make runs reproducible through deterministic seeds and serialized configs.
- Maintain deployability for both full-stack hosting and lightweight demos.

## Next Steps

- Start with [Quickstart](quickstart.md).
- Review component boundaries in [Architecture](architecture.md).
- Use [API](api.md) for endpoint contracts and examples.
- Check [Demo Space](demo.md) for Gradio deployment details.
