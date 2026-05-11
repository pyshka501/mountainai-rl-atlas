# RL Atlas — Reinforcement Learning Playground

> An interactive playground for classical and deep RL algorithms — from Dynamic Programming and Monte Carlo to DQN.
> Train agents, visualize value maps, watch a neural network learn Blackjack strategy, balance a pole, and compare algorithms side-by-side.

---

[![Hugging Face Space](https://img.shields.io/badge/🤗%20HF%20Space-rl--atlas--demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/pyshka501/rl-atlas-demo)
[![Telegram](https://img.shields.io/badge/Telegram-mountainai__info-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white)](https://t.me/mountainai_info)

![interface](uploads/1.png)

---

## What is RL Atlas?

RL Atlas is a RL research playground with:

- A **full-stack web app** (Next.js + FastAPI) for configuring experiments, streaming training events, and interactively exploring results
- A **standalone Gradio demo** deployed on Hugging Face Spaces — zero setup, runs entirely in the container
- A **modular Python backend** with pluggable environments and algorithm adapters
- **Live training streams** via SSE, with step-by-step replay and learning curve visualization

The goal is to make RL algorithms transparent and educational — every algorithm can be watched step-by-step, with math formulas, pseudocode, and visual value maps updating in real time. Now extended with CartPole physics simulation, Blackjack strategy visualization, a DQN deep RL agent, and three canonical environments from "Reinforcement Learning: From Bandits to RLHF" (Pchelin, 2026): **Jack's Car Rental** (§4.8), **Random Walk** (§6.1.6) and **Student MDP** (§3.9).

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
| `dqn-v1` | **DQN** | **Deep RL** — 2-layer MLP + replay buffer | lr, γ, ε, hidden_size |

Each algorithm comes with:
- **Update rule formula** — displayed in the UI when you select an algorithm
- **Pseudocode** — collapsible block with the full algorithm steps
- **Character description** — what the algorithm tends to learn (safe paths, risky shortcuts, etc.)
- **Compatibility notes** — if an algorithm struggles on a given environment, the UI explains why

> **Model-free algorithms** (SARSA, Q-Learning, Monte Carlo, DQN) work on all environments.
> **Model-based algorithms** (Value Iteration, Policy Iteration, TD(0)) require a deterministic transition model and only work on grid environments.

---

## Environments

### Grid environments (tabular, model-available)

| ID | Grid | Description |
|---|---|---|
| `gridworld-v1` | 5×5 | Classic grid, start top-left, goal bottom-right |
| `cliffwalking-v1` | 4×12 | Cliff edge along the bottom (Sutton & Barto classic) |
| `frozenlake-v1` | 4×4 | Slippery frozen lake with holes |
| `maze-v1` | 8×8 | Hand-crafted maze with walls, requires navigation |
| `fourrooms-v1` | 9×9 | Four-room domain with doorways — tests long-horizon exploration |
| `windy-gridworld-v1` | 7×10 | Wind pushes the agent upward per column — tests adaptation to stochastic transitions |

### Control & card environments (model-free only)

| ID | States | Description |
|---|---|---|
| `cartpole-v1` | 162 | **Balance a pole on a cart.** Continuous physics (Barto 1983) discretized into 3×3×6×3 bins. Live SVG visualization shows the pole angle in real time. Use SARSA, Q-Learning, or **DQN**. |
| `blackjack-v1` | 360 | **Hit or stick to beat the dealer.** Sutton & Barto Example 5.1. Strategy table shows the learned hit/stick policy per (player sum, dealer card, usable ace). Classic environment for **Monte Carlo** and DQN. |

### Textbook environments (new — from "Reinforcement Learning: From Bandits to RLHF")

| ID | States | Description |
|---|---|---|
| `car-rental-v1` | 441 (21 × 21) | **Jack's Car Rental** — Sutton & Barto Example 4.2 / Книга, §4.8. Move up to 5 cars overnight between two locations; rentals/returns follow independent Poisson processes. Earn $10 per rental, pay $2 per car moved. Canonical **Policy Iteration** example — the 21×21 policy/value heatmap matches the textbook figure. |
| `random-walk-v1` | 7 | **Random Walk** — Sutton & Barto Example 6.2 / Книга, §6.1.6. Five non-terminal states A–E with two terminals (reward +1 on the right). True values V\*(s) = s/6. The classic **TD(0) vs Monte Carlo** prediction benchmark; visualisation shows learned V alongside the analytical V\* and reports RMSE. |
| `student-mdp-v1` | 4 | **Student MDP** — Книга, §3.9 / Example 3.7. Four states (Занятия / Рутуб / Учёба / Сон) with two actions per state. Optimal V\*(Занятия) = 7.0 at γ = 0.9. Rendered as a directed graph with the chosen action highlighted in bold — perfect for visualising the Bellman equation on a small finite MDP. |

---

## Features

### Grid Value Map (grid environments)
- **Diverging red-white-green heatmap** — negative values shown in red, zero in white, positive in green
- Wall cells rendered with diagonal hatching (maze / fourrooms)
- Policy arrows overlaid on each cell
- Greedy path overlay with step-index badges and cycle detection

### CartPole Visualization (cartpole-v1)
- **Live SVG** drawing of the cart and pole, updated after every episode
- Pole color shifts green → orange → red as the angle approaches the failure threshold
- Real-time stats: cart position, velocity, pole angle, angular velocity
- Top-visited discrete states shown as a bar chart

### Blackjack Strategy Table (blackjack-v1)
- **2 × 18 × 10 strategy grids** — one for "no usable ace", one for "usable ace"
- Color encodes the learned policy: **green = hit**, **red = stick**; intensity encodes |Q-value|
- Updates live as the agent trains
- Classic visualization from Sutton & Barto Chapter 5

### Jack's Car Rental Heatmap (car-rental-v1)
- **21 × 21 policy / value grid** — x-axis = cars at A, y-axis = cars at B
- Each cell shows the net number of cars moved overnight (`+3` = move 3 cars A→B, `-2` = move 2 cars B→A)
- Background colour encodes V(s); current state outlined in blue
- Reproduces the canonical Sutton & Barto Figure 4.2

### Random Walk Row (random-walk-v1)
- Linear row of seven circular states (L, A, B, C, D, E, R) with the agent highlighted
- Each circle reports the learned V(s) **and** the analytical V\*(s) = s/6 underneath
- Live **RMSE between V and V\*** so you can compare TD(0) vs MC quantitatively

### Student MDP Graph (student-mdp-v1)
- **Directed SVG graph** with the four states (Занятия / Рутуб / Учёба / Сон) at fixed positions
- Edges labelled with the action name and the immediate reward
- The action chosen by the current policy is drawn **bold blue**; other actions stay grey
- Cell colour encodes V(s); the absorbing Sleep state has a double border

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
- Color-coded compatibility banner per (algo, env) pair — **red warning** for unsupported combos

### Algorithm Comparison
- Run two algorithms on the same environment / seed
- Side-by-side visualizations (adaptive to env type)
- Overlaid learning curves (solid vs dashed lines)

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
│   ├── envs/tabular/     # Environment adapters
│   │   ├── environments.py   # Grid worlds (GridWorld, CliffWalking, …)
│   │   ├── cartpole.py       # CartPole with physics simulation
│   │   ├── blackjack.py      # Blackjack card game
│   │   ├── car_rental.py     # Jack's Car Rental (Sutton & Barto Ex. 4.2)
│   │   ├── random_walk.py    # 5-state Random Walk (Sutton & Barto Ex. 6.2)
│   │   └── student_mdp.py    # 4-state graph MDP (Книга, §3.9)
│   └── algos/tabular/    # Algorithm adapters
│       ├── adapters.py       # VI, PI, TD(0), SARSA, Q-Learning, MC
│       └── dqn.py            # DQN (numpy MLP + replay buffer)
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
