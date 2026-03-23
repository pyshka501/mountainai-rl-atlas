from __future__ import annotations

import json
import os
import time
from typing import Any

import gradio as gr
import requests

DEFAULT_API = os.getenv("RL_ATLAS_PUBLIC_API", "http://127.0.0.1:8000")


def run_demo(api_base: str, env_id: str, algo_id: str, seed: int, max_steps: int) -> tuple[dict[str, Any], str]:
    payload = {
        "env_id": env_id,
        "algo_id": algo_id,
        "seed": int(seed),
        "hyperparameters": {
            "alpha": 0.1,
            "gamma": 0.99,
            "epsilon": 0.1,
            "eval_sweeps": 8,
        },
        "budget": {
            "max_steps": int(max_steps),
            "eval_interval": max(1, int(max_steps) // 4),
            "max_episode_steps": 80,
        },
        "render": {
            "include_snapshots": True,
            "include_trajectories": True,
        },
    }

    created = requests.post(f"{api_base}/runs", json=payload, timeout=20)
    created.raise_for_status()
    run = created.json()
    run_id = run["run_id"]

    deadline = time.time() + 120
    latest = None
    while time.time() < deadline:
        response = requests.get(f"{api_base}/runs/{run_id}", timeout=20)
        response.raise_for_status()
        latest = response.json()
        if latest.get("status") in {"completed", "failed"}:
            break
        time.sleep(1.0)

    if latest is None:
        raise RuntimeError("Run polling failed.")

    summary = {
        "run_id": run_id,
        "status": latest.get("status"),
        "env_id": latest.get("env_id"),
        "algo_id": latest.get("algo_id"),
        "step": latest.get("step"),
        "episode": latest.get("episode"),
        "metrics_summary": latest.get("metrics_summary"),
    }
    pretty = json.dumps(summary, indent=2)
    return summary, pretty


with gr.Blocks(title="RL Atlas Demo Mirror") as demo:
    gr.Markdown(
        "# RL Atlas Demo Mirror\n"
        "Launch short tabular runs through a public RL Atlas API endpoint."
    )

    with gr.Row():
        api_base = gr.Textbox(label="API Base URL", value=DEFAULT_API)
        env_id = gr.Dropdown(
            label="Environment",
            choices=["gridworld-v1", "cliffwalking-v1", "frozenlake-v1"],
            value="gridworld-v1",
        )
        algo_id = gr.Dropdown(
            label="Algorithm",
            choices=[
                "value-iteration-v1",
                "policy-iteration-v1",
                "td0-v1",
                "sarsa-v1",
                "q-learning-v1",
            ],
            value="q-learning-v1",
        )

    with gr.Row():
        seed = gr.Number(label="Seed", value=42, precision=0)
        max_steps = gr.Slider(label="Max Steps", minimum=10, maximum=120, value=40, step=5)

    run_button = gr.Button("Run Demo")
    summary_json = gr.JSON(label="Summary")
    summary_text = gr.Textbox(label="Raw Output", lines=12)

    run_button.click(
        fn=run_demo,
        inputs=[api_base, env_id, algo_id, seed, max_steps],
        outputs=[summary_json, summary_text],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
