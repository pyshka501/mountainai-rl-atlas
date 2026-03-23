# RL Atlas — Tabular Reinforcement Learning Playground

> An interactive, self-contained playground for exploring tabular RL algorithms — from Dynamic Programming to Monte Carlo and TD methods.
> Train agents, visualize value maps, replay learning dynamics, and compare algorithms side-by-side.

---

[![Hugging Face Space](https://img.shields.io/badge/🤗%20HF%20Space-rl--atlas--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/pyshka501/rl-atlas-demo)
[![Telegram](https://img.shields.io/badge/Telegram-mountainai__info-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white)](https://t.me/mountainai_info)

![interface](uploads/1.png)

---

## What is RL Atlas?

RL Atlas is a tabular-first RL research playground with:

- A **full-stack web app** (Next.js + FastAPI) for configuring experiments, streaming training events, and interactively exploring results
- A **standalone Gradio demo** deployed on Hugging Face Spaces — zero setup, runs entirely in the container
- A **modular Python backend** with pluggable environments and algorithm adapters
- **Live training streams** via SSE, with step-by-step replay and learning curve visualization

The goal is to make tabular RL algorithms transparent and educational — every algorithm can be watched step-by-step, with math formulas, pseudocode, and visual value maps updating in real time.

![interface](uploads/2.png)

---


## Algorithms

| ID | Name | Type | Key Hyperparams |
|---|---|---|---|
| `value-iteration-v1` | Value Iteration | Model-based DP | γ |
| `policy-iteration-v1` | Policy Iteration | Model-based DP | γ |
| `td0-v1` | TD(0) | TD Prediction | α, γ |
| `sarsa-v1` | SARSA | On-policy TD Control | α, γ, ε |
| `q-learning-v1` | Q-Learning | Off-policy TD Control | α, γ, ε |
| `monte-carlo-v1` | Monte Carlo | MC Control (every-visit, ε-greedy) | γ, ε |

Each algorithm comes with:
- **Update rule formula** — displayed in the UI when you select an algorithm
- **Pseudocode** — collapsible block with the full algorithm steps
- **Character description** — what the algorithm tends to learn (safe paths, risky shortcuts, etc.)
- **Compatibility notes** — if an algorithm struggles on a given environment, the UI explains why

---

## Environments

| ID | Grid | Description |
|---|---|---|
| `gridworld-v1` | 5×5 | Classic grid, start top-left, goal bottom-right |
| `cliffwalking-v1` | 4×12 | Cliff edge along the bottom (Sutton & Barto classic) |
| `frozenlake-v1` | 4×4 | Slippery frozen lake with holes |
| `maze-v1` | 8×8 | Hand-crafted maze with walls, requires navigation |
| `fourrooms-v1` | 9×9 | Four-room domain with doorways — tests long-horizon exploration |
| `windy-gridworld-v1` | 7×10 | Wind pushes the agent upward per column — tests adaptation to stochastic transitions |

---

## Features

### Value Map Visualization
- **Diverging red-white-green heatmap** — negative values shown in red, zero in white, positive in green
- Wall cells rendered with diagonal hatching (maze / fourrooms)
- Policy arrows overlaid on each cell

### Optimal Path Overlay
- Greedy path computed from the current policy, start → goal
- Highlighted with step-index badges
- Cycle detection prevents infinite loops

### Training Replay
- **Play / Pause / Reset** controls
- Speed selector: `0.5×`, `1×`, `2×`, `4×`
- Manual scrub slider through training snapshots
- Heatmap and learning curves update simultaneously

### Learning Curves
- Episode reward over time
- Episode length over time
- Smooth overlay when comparing two algorithms

### Algorithm Info Panel
- Shown automatically on algorithm selection
- Formula (HTML-rendered math notation)
- Pseudocode (collapsible `<details>` block)
- Character and tendency description
- Color-coded compatibility banner per (algo, env) pair

### Algorithm Comparison
- Run two algorithms on the same environment / seed
- Side-by-side value maps
- Overlaid learning curves (solid vs dashed lines)
- Available in both the Gradio demo and the full Next.js app

---

## Repository Layout

```
.
├── apps/
│   ├── web/              # Next.js dashboard
│   ├── api/              # FastAPI service + background worker
│   └── demo-space/       # Standalone Gradio app (HF Space)
├── packages/
│   ├── core/             # Schemas, catalog entries, contracts
│   ├── envs/tabular/     # Tabular environment adapters
│   └── algos/tabular/    # Tabular algorithm adapters
├── docs/                 # MkDocs documentation
├── tests/                # Unit, API, and integration tests
└── scripts/              # Dev and Docker helper scripts
```

---

## Quick Start (Local)

### Prerequisites

- Python 3.11+
- Node.js 20+
- [uv](https://github.com/astral-sh/uv)

### Install

```bash
uv sync
cd apps/web && npm install
```

### Run Full Stack

**Option A — manual (3 terminals):**

```bash
# Terminal 1 — API
uv run uvicorn apps.api.app.main:app --reload --port 8000

# Terminal 2 — Worker
uv run python -m apps.api.app.worker

# Terminal 3 — Web
cd apps/web
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

**Option B — single script:**

```bash
bash scripts/dev.sh
```

Open:
- Web UI: `http://localhost:3000`
- API health: `http://localhost:8000/health`

### Docker Compose

```bash
bash scripts/docker_up.sh
```

| Endpoint | URL |
|---|---|
| Nginx (recommended) | `http://localhost:8080` |
| Web (direct) | `http://localhost:3000` |
| API (direct) | `http://localhost:8000` |

---

## API Reference

### Create a run

```bash
curl -X POST http://localhost:8000/runs \
  -H "Content-Type: application/json" \
  -d '{
    "env_id": "q-learning-v1",
    "algo_id": "q-learning-v1",
    "seed": 42,
    "hyperparameters": {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
    "budget": {"max_steps": 40, "eval_interval": 10, "max_episode_steps": 60},
    "render": {"include_snapshots": true, "include_trajectories": true}
  }'
```

### Stream training events

```bash
curl -N http://localhost:8000/runs/<run_id>/events
```

### Catalog

```bash
curl http://localhost:8000/catalog
```

---

## Run Artifacts

Each run writes to `data/runs/<run_id>/`:

| File | Contents |
|---|---|
| `config.json` | Full run configuration |
| `events.jsonl` | SSE event log |
| `trajectories.jsonl` | Per-episode trajectory data |
| `snapshots/step_*.json` | Value/policy snapshots at eval intervals |

SQLite DB: `data/atlas.db`

---

## Tests & Quality

```bash
uv run pytest            # all tests
uv run ruff check .      # linting
uv run mkdocs build      # docs build check
```

---

## Documentation

```bash
uv run mkdocs serve -a 127.0.0.1:8001
```

Then open `http://127.0.0.1:8001`.

---

## Community

Questions, feedback, or ideas → **[t.me/mountainai_info](https://t.me/mountainai_info)**
