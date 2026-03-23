from rl_atlas_envs_tabular import make_environment

ENV_IDS = ["gridworld-v1", "cliffwalking-v1", "frozenlake-v1"]


def test_environment_adapter_contracts() -> None:
    for env_id in ENV_IDS:
        env = make_environment(env_id, seed=123)

        state = env.reset()
        assert isinstance(state, int)

        next_state, reward, terminated, truncated, info = env.step(1)
        assert isinstance(next_state, int)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert truncated is False
        assert isinstance(info, dict)

        render = env.render_state()
        assert "width" in render
        assert "height" in render
        assert "trajectory" in render

        overlay = env.get_overlay_data()
        assert "visit_counts" in overlay
        assert len(overlay["visit_counts"]) == env.state_count
