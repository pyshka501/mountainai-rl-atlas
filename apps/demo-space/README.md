---
title: RL Atlas Demo
emoji: 🧭
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 7860
---

# RL Atlas — Tabular RL Playground

Self-contained tabular RL demo. Runs entirely inside the Space container — no external API required.

## Environments
- **gridworld-v1** — 5×5 grid, start top-left, goal bottom-right
- **cliffwalking-v1** — 4×12 grid with cliff edge (classic Sutton & Barto)
- **frozenlake-v1** — 4×4 frozen lake with holes

## Algorithms
- **value-iteration-v1** — model-based DP
- **policy-iteration-v1** — model-based DP with policy evaluation
- **td0-v1** — temporal-difference prediction
- **sarsa-v1** — on-policy TD control
- **q-learning-v1** — off-policy TD control
- **monte-carlo-v1** — MC control, every-visit, epsilon-greedy *(new)*

## Features
- Diverging red-green heatmap — negative values red, positive green, zero white
- Optimal path overlay — greedy path from start highlighted with step numbers
- Step-by-step replay — scrub through training history with the slider
- Play / Pause / Reset controls with 0.5×, 1×, 2×, 4× speed
- Learning curves — episode reward and length over time
