from rl_atlas_algos_tabular import make_algorithm
from rl_atlas_envs_tabular import make_environment


def train_snapshot(algo_id: str, seed: int, steps: int) -> dict:
    env = make_environment("gridworld-v1", seed=seed)
    algo = make_algorithm(algo_id)
    algo.initialize(
        env,
        {
            "run_id": "test-run",
            "seed": seed,
            "alpha": 0.1,
            "gamma": 0.99,
            "epsilon": 0.1,
            "eval_sweeps": 8,
            "max_episode_steps": 40,
        },
    )

    for _ in range(steps):
        algo.train_step()
    return algo.get_state_snapshot()


def test_q_learning_deterministic_with_fixed_seed() -> None:
    first = train_snapshot("q-learning-v1", seed=42, steps=5)
    second = train_snapshot("q-learning-v1", seed=42, steps=5)
    assert first["values"] == second["values"]
    assert first["policy"] == second["policy"]


def test_value_iteration_improves_non_terminal_values() -> None:
    snapshot = train_snapshot("value-iteration-v1", seed=1, steps=5)
    values = snapshot["values"]
    assert any(value != 0.0 for value in values)
    assert len(snapshot["policy"]) == len(values)
