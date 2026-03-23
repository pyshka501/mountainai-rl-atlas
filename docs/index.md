# RL Atlas

RL Atlas is a modular reinforcement learning playground focused on live, interpretable experimentation.

## v1 Scope

- Tabular environments: GridWorld, CliffWalking, FrozenLake.
- Tabular algorithms: Value Iteration, Policy Iteration, TD(0), SARSA, Q-Learning.
- Live event stream: training lifecycle over SSE.
- Artifacts: config, snapshots, trajectories, event logs.
- Deployability: Reg.ru-compatible Docker Compose baseline and Hugging Face demo mirror.

## Guiding Principles

- Decouple algorithm internals from UI through a unified event contract.
- Keep educational implementations explicit and inspectable.
- Make runs reproducible via explicit seed and config export.
- Keep docs, examples, and starter comments in English.
