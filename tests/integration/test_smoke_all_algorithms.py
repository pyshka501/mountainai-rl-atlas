import json
import uuid

from apps.api.app.artifacts import ArtifactManager
from apps.api.app.runner import process_next_queued_run_once
from apps.api.app.storage import SQLiteRunStore

ALGO_IDS = [
    "value-iteration-v1",
    "policy-iteration-v1",
    "td0-v1",
    "sarsa-v1",
    "q-learning-v1",
]


def test_smoke_run_for_each_tabular_algorithm(tmp_path):
    store = SQLiteRunStore(tmp_path / "smoke.db")
    store.init_schema()
    artifacts = ArtifactManager(tmp_path)

    for algo_id in ALGO_IDS:
        run_id = str(uuid.uuid4())
        config = {
            "schema_version": "1.0.0",
            "env_id": "gridworld-v1",
            "algo_id": algo_id,
            "seed": 123,
            "hyperparameters": {
                "alpha": 0.1,
                "gamma": 0.99,
                "epsilon": 0.1,
                "eval_sweeps": 4,
            },
            "budget": {
                "max_steps": 4,
                "eval_interval": 2,
                "max_episode_steps": 30,
            },
            "render": {
                "include_snapshots": True,
                "include_trajectories": True,
            },
        }

        store.create_run(
            run_id=run_id,
            config_json=json.dumps(config),
            env_id="gridworld-v1",
            algo_id=algo_id,
            seed=123,
        )

        assert process_next_queued_run_once(store=store, artifacts=artifacts) is True

        row = store.get_run(run_id)
        assert row is not None
        assert row["status"] == "completed"
        assert store.list_artifacts(run_id)
