from __future__ import annotations

import statistics
import traceback
from pathlib import Path

from rl_atlas_algos_tabular import make_algorithm
from rl_atlas_core.schemas import RunConfig, RunStatus, TrainingEvent, TrainingEventType
from rl_atlas_envs_tabular import make_environment

from .artifacts import ArtifactManager
from .storage import RunStore


def relative_to(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def execute_run(
    run_row: dict,
    store: RunStore,
    artifacts: ArtifactManager,
) -> None:
    run_id = run_row["id"]
    artifacts.run_dir(run_id)

    try:
        config = RunConfig.model_validate_json(run_row["config_json"])
        env = make_environment(config.env_id, seed=config.seed)
        algo = make_algorithm(config.algo_id)
        algo.initialize(
            env,
            {
                **config.hyperparameters,
                "run_id": run_id,
                "seed": config.seed,
                "max_episode_steps": config.budget.max_episode_steps,
            },
        )

        start_event = TrainingEvent(
            run_id=run_id,
            type=TrainingEventType.TRAINING_STARTED,
            metrics={"max_steps": config.budget.max_steps},
            payload={"config": config.model_dump()},
        )
        event_path = artifacts.append_event(run_id, start_event)
        store.add_artifact(run_id, "events", relative_to(event_path, artifacts.data_dir))

        rewards: list[float] = []
        episode_lengths: list[int] = []

        for step in range(1, config.budget.max_steps + 1):
            events = algo.train_step()
            snapshot = algo.get_state_snapshot()
            snapshot_path = artifacts.write_snapshot(run_id, step, snapshot)
            snapshot_rel = relative_to(snapshot_path, artifacts.data_dir)
            store.add_artifact(run_id, "snapshot", snapshot_rel)

            for event in events:
                event.snapshot_refs["state"] = snapshot_rel
                event.payload["snapshot"] = snapshot

                if event.type == TrainingEventType.EPISODE_FINISHED:
                    reward = float(event.metrics.get("episode_reward", 0.0))
                    length = int(event.metrics.get("episode_length", 0))
                    rewards.append(reward)
                    episode_lengths.append(length)
                    if config.render.include_trajectories:
                        trajectory = {
                            "run_id": run_id,
                            "step": step,
                            "episode": event.episode,
                            "trajectory": snapshot.get("env", {}).get("trajectory", []),
                        }
                        traj_path = artifacts.append_trajectory(run_id, trajectory)
                        store.add_artifact(
                            run_id,
                            "trajectory",
                            relative_to(traj_path, artifacts.data_dir),
                        )

                artifacts.append_event(run_id, event)

            if step % config.budget.eval_interval == 0 or step == config.budget.max_steps:
                evaluation = algo.evaluate(n_episodes=5)
                eval_event = TrainingEvent(
                    run_id=run_id,
                    type=TrainingEventType.EVALUATION_FINISHED,
                    step=step,
                    episode=events[-1].episode if events else 0,
                    metrics={
                        "eval_mean_reward": evaluation.mean_reward,
                        "eval_std_reward": evaluation.std_reward,
                    },
                    payload={"evaluation": evaluation.model_dump()},
                )
                artifacts.append_event(run_id, eval_event)

            last_episode = events[-1].episode if events else 0
            store.update_progress(run_id, step=step, episode=last_episode)

        mean_reward = statistics.fmean(rewards) if rewards else 0.0
        std_reward = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        last_reward = rewards[-1] if rewards else 0.0
        last_episode_len = episode_lengths[-1] if episode_lengths else 0
        store.store_metrics_summary(
            run_id=run_id,
            mean_reward=mean_reward,
            std_reward=std_reward,
            last_reward=last_reward,
            last_episode_len=last_episode_len,
        )

        completed_event = TrainingEvent(
            run_id=run_id,
            type=TrainingEventType.TRAINING_COMPLETED,
            step=config.budget.max_steps,
            episode=run_row.get("episode", 0),
            metrics={
                "mean_episode_reward": mean_reward,
                "std_episode_reward": std_reward,
            },
        )
        artifacts.append_event(run_id, completed_event)

        bundle_path = algo.export_code_bundle()
        store.add_artifact(run_id, "code_bundle", relative_to(bundle_path, Path.cwd()))
        store.update_run_status(run_id, RunStatus.COMPLETED)
    except Exception as exc:  # noqa: BLE001
        error_event = TrainingEvent(
            run_id=run_id,
            type=TrainingEventType.ERROR,
            metrics={},
            payload={"error": str(exc), "traceback": traceback.format_exc()},
        )
        artifacts.append_event(run_id, error_event)
        store.update_run_status(run_id, RunStatus.FAILED, error_message=str(exc))


def process_next_queued_run_once(store: RunStore, artifacts: ArtifactManager) -> bool:
    run_row = store.claim_next_queued_run()
    if run_row is None:
        return False
    execute_run(run_row, store=store, artifacts=artifacts)
    return True
