import json

from fastapi.testclient import TestClient

from apps.api.app import main
from apps.api.app.artifacts import ArtifactManager
from apps.api.app.runner import process_next_queued_run_once
from apps.api.app.storage import SQLiteRunStore


def build_test_client(tmp_path):
    db_path = tmp_path / "test.db"
    main.store = SQLiteRunStore(db_path)
    main.store.init_schema()
    main.artifacts = ArtifactManager(tmp_path)
    return TestClient(main.app)


def test_create_run_rejects_unknown_environment(tmp_path):
    client = build_test_client(tmp_path)
    payload = {
        "env_id": "unknown-env",
        "algo_id": "q-learning-v1",
        "seed": 42,
        "hyperparameters": {},
        "budget": {"max_steps": 5, "eval_interval": 1, "max_episode_steps": 20},
        "render": {"include_snapshots": True, "include_trajectories": True},
    }
    response = client.post("/runs", json=payload)
    assert response.status_code == 400


def test_run_lifecycle_and_sse_stream(tmp_path):
    client = build_test_client(tmp_path)

    payload = {
        "env_id": "gridworld-v1",
        "algo_id": "q-learning-v1",
        "seed": 7,
        "hyperparameters": {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
        "budget": {"max_steps": 6, "eval_interval": 2, "max_episode_steps": 30},
        "render": {"include_snapshots": True, "include_trajectories": True},
    }

    created = client.post("/runs", json=payload)
    assert created.status_code == 200
    run_id = created.json()["run_id"]

    processed = process_next_queued_run_once(main.store, main.artifacts)
    assert processed is True

    status_response = client.get(f"/runs/{run_id}")
    assert status_response.status_code == 200
    assert status_response.json()["status"] in {"completed", "failed"}

    with client.stream("GET", f"/runs/{run_id}/events") as response:
        assert response.status_code == 200
        body = "".join(chunk.decode("utf-8") for chunk in response.iter_raw())

    assert "training_started" in body
    assert "training_completed" in body

    artifacts = client.get(f"/runs/{run_id}/artifacts")
    assert artifacts.status_code == 200
    assert artifacts.json()["snapshot_paths"]

    run_payload = status_response.json()
    assert json.loads(run_payload["config_json"])["env_id"] == "gridworld-v1"
