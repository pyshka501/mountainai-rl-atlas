from __future__ import annotations

import random
import statistics
from pathlib import Path

from rl_atlas_core.schemas import EvaluationResult, TrainingEvent, TrainingEventType

from .utils import argmax, epsilon_greedy, policy_arrows


class BaseTabularAdapter:
    name = "BaseTabular"
    family = "tabular"
    supported_env_types = ["tabular"]

    def initialize(self, env, config: dict) -> None:
        self.env = env
        self.config = config
        self.run_id = config["run_id"]
        self.gamma = float(config.get("gamma", 0.99))
        self.alpha = float(config.get("alpha", 0.1))
        self.epsilon = float(config.get("epsilon", 0.1))
        self.eval_sweeps = int(config.get("eval_sweeps", 10))
        self.max_episode_steps = int(config.get("max_episode_steps", 200))
        self.rng = random.Random(int(config.get("seed", 42)))
        self.step_idx = 0
        self.episode_idx = 0
        self.state_count = env.state_count
        self.action_count = env.action_count

    def export_code_bundle(self) -> Path:
        return Path(__file__).resolve()

    def greedy_policy(self) -> list[int]:
        raise NotImplementedError

    def state_values(self) -> list[float]:
        raise NotImplementedError

    def evaluate(self, n_episodes: int) -> EvaluationResult:
        rewards = []
        policy = self.greedy_policy()
        for _ in range(n_episodes):
            state = self.env.reset()
            total_reward = 0.0
            for _ in range(self.max_episode_steps):
                action = policy[state]
                next_state, reward, terminated, _, _ = self.env.step(action)
                total_reward += reward
                state = next_state
                if terminated:
                    break
            rewards.append(total_reward)

        mean_reward = statistics.fmean(rewards) if rewards else 0.0
        std_reward = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        return EvaluationResult(
            mean_reward=mean_reward,
            std_reward=std_reward,
            episodes=n_episodes,
            policy_summary={"policy_arrows": policy_arrows(policy)},
        )

    def get_state_snapshot(self) -> dict:
        policy = self.greedy_policy()
        return {
            "policy": policy,
            "policy_arrows": policy_arrows(policy),
            "values": self.state_values(),
            "env": self.env.render_state(),
            "overlay": self.env.get_overlay_data(),
        }


class ValueIterationAdapter(BaseTabularAdapter):
    name = "ValueIteration"

    def initialize(self, env, config: dict) -> None:
        super().initialize(env, config)
        self.v = [0.0 for _ in range(self.state_count)]
        self.policy = [0 for _ in range(self.state_count)]

    def greedy_policy(self) -> list[int]:
        return self.policy

    def state_values(self) -> list[float]:
        return self.v

    def _q(self, state: int, action: int) -> float:
        next_state, reward, terminated = self.env.model_step(state, action)
        bootstrap = 0.0 if terminated else self.gamma * self.v[next_state]
        return reward + bootstrap

    def train_step(self) -> list[TrainingEvent]:
        next_v = self.v.copy()
        delta = 0.0
        for state in range(self.state_count):
            if self.env.is_terminal(state):
                continue
            q_values = [self._q(state, action) for action in range(self.action_count)]
            best_action = argmax(q_values)
            best_value = q_values[best_action]
            delta = max(delta, abs(best_value - self.v[state]))
            next_v[state] = best_value
            self.policy[state] = best_action

        self.v = next_v
        self.step_idx += 1

        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"delta": delta},
            )
        ]


class PolicyIterationAdapter(BaseTabularAdapter):
    name = "PolicyIteration"

    def initialize(self, env, config: dict) -> None:
        super().initialize(env, config)
        self.v = [0.0 for _ in range(self.state_count)]
        self.policy = [self.rng.randrange(self.action_count) for _ in range(self.state_count)]

    def greedy_policy(self) -> list[int]:
        return self.policy

    def state_values(self) -> list[float]:
        return self.v

    def train_step(self) -> list[TrainingEvent]:
        for _ in range(self.eval_sweeps):
            for state in range(self.state_count):
                if self.env.is_terminal(state):
                    continue
                action = self.policy[state]
                next_state, reward, terminated = self.env.model_step(state, action)
                td_target = reward + (0.0 if terminated else self.gamma * self.v[next_state])
                self.v[state] = td_target

        improved_states = 0
        for state in range(self.state_count):
            if self.env.is_terminal(state):
                continue
            q_values = []
            for action in range(self.action_count):
                next_state, reward, terminated = self.env.model_step(state, action)
                q_values.append(reward + (0.0 if terminated else self.gamma * self.v[next_state]))
            best_action = argmax(q_values)
            if best_action != self.policy[state]:
                improved_states += 1
            self.policy[state] = best_action

        self.step_idx += 1
        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"improved_states": improved_states},
            )
        ]


class TD0Adapter(BaseTabularAdapter):
    name = "TD0"

    def initialize(self, env, config: dict) -> None:
        super().initialize(env, config)
        self.v = [0.0 for _ in range(self.state_count)]

    def _lookahead_action(self, state: int) -> int:
        estimates = []
        for action in range(self.action_count):
            next_state, reward, terminated = self.env.model_step(state, action)
            estimates.append(reward + (0.0 if terminated else self.gamma * self.v[next_state]))
        return epsilon_greedy(estimates, self.epsilon, self.rng)

    def greedy_policy(self) -> list[int]:
        policy = []
        for state in range(self.state_count):
            if self.env.is_terminal(state):
                policy.append(0)
                continue
            q_like = []
            for action in range(self.action_count):
                next_state, reward, terminated = self.env.model_step(state, action)
                q_like.append(reward + (0.0 if terminated else self.gamma * self.v[next_state]))
            policy.append(argmax(q_like))
        return policy

    def state_values(self) -> list[float]:
        return self.v

    def train_step(self) -> list[TrainingEvent]:
        state = self.env.reset()
        total_reward = 0.0
        length = 0

        for _ in range(self.max_episode_steps):
            action = self._lookahead_action(state)
            next_state, reward, terminated, _, _ = self.env.step(action)
            td_target = reward + (0.0 if terminated else self.gamma * self.v[next_state])
            self.v[state] += self.alpha * (td_target - self.v[state])
            total_reward += reward
            length += 1
            state = next_state
            if terminated:
                break

        self.step_idx += 1
        self.episode_idx += 1

        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.EPISODE_FINISHED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"episode_reward": total_reward, "episode_length": length},
            ),
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"value_mean": statistics.fmean(self.v)},
            ),
        ]


class QControlBase(BaseTabularAdapter):
    def initialize(self, env, config: dict) -> None:
        super().initialize(env, config)
        self.q = [[0.0 for _ in range(self.action_count)] for _ in range(self.state_count)]

    def greedy_policy(self) -> list[int]:
        return [argmax(self.q[state]) for state in range(self.state_count)]

    def state_values(self) -> list[float]:
        return [max(self.q[state]) for state in range(self.state_count)]


class SarsaAdapter(QControlBase):
    name = "SARSA"

    def train_step(self) -> list[TrainingEvent]:
        state = self.env.reset()
        action = epsilon_greedy(self.q[state], self.epsilon, self.rng)
        total_reward = 0.0
        length = 0

        for _ in range(self.max_episode_steps):
            next_state, reward, terminated, _, _ = self.env.step(action)
            next_action = epsilon_greedy(self.q[next_state], self.epsilon, self.rng)
            td_target = reward + (0.0 if terminated else self.gamma * self.q[next_state][next_action])
            self.q[state][action] += self.alpha * (td_target - self.q[state][action])

            total_reward += reward
            length += 1
            state = next_state
            action = next_action
            if terminated:
                break

        self.step_idx += 1
        self.episode_idx += 1
        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.EPISODE_FINISHED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"episode_reward": total_reward, "episode_length": length},
            ),
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"q_max": max(max(row) for row in self.q)},
            ),
        ]


class QLearningAdapter(QControlBase):
    name = "QLearning"

    def train_step(self) -> list[TrainingEvent]:
        state = self.env.reset()
        total_reward = 0.0
        length = 0

        for _ in range(self.max_episode_steps):
            action = epsilon_greedy(self.q[state], self.epsilon, self.rng)
            next_state, reward, terminated, _, _ = self.env.step(action)
            td_target = reward + (0.0 if terminated else self.gamma * max(self.q[next_state]))
            self.q[state][action] += self.alpha * (td_target - self.q[state][action])
            total_reward += reward
            length += 1
            state = next_state
            if terminated:
                break

        self.step_idx += 1
        self.episode_idx += 1
        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.EPISODE_FINISHED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"episode_reward": total_reward, "episode_length": length},
            ),
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"q_max": max(max(row) for row in self.q)},
            ),
        ]


class MonteCarloAdapter(QControlBase):
    """Every-visit Monte Carlo Control with epsilon-greedy policy."""

    name = "MonteCarlo"

    def initialize(self, env, config: dict) -> None:
        super().initialize(env, config)
        self._n = [[0 for _ in range(self.action_count)] for _ in range(self.state_count)]

    def train_step(self) -> list[TrainingEvent]:
        # Generate one full episode using epsilon-greedy policy
        state = self.env.reset()
        episode: list[tuple[int, int, float]] = []

        for _ in range(self.max_episode_steps):
            action = epsilon_greedy(self.q[state], self.epsilon, self.rng)
            next_state, reward, terminated, _, _ = self.env.step(action)
            episode.append((state, action, reward))
            state = next_state
            if terminated:
                break

        # Backward pass: accumulate discounted return and update Q (incremental mean)
        G = 0.0
        for st, ac, rew in reversed(episode):
            G = rew + self.gamma * G
            self._n[st][ac] += 1
            self.q[st][ac] += (G - self.q[st][ac]) / self._n[st][ac]

        total_reward = sum(r for _, _, r in episode)
        self.step_idx += 1
        self.episode_idx += 1

        return [
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.EPISODE_FINISHED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"episode_reward": total_reward, "episode_length": len(episode)},
            ),
            TrainingEvent(
                run_id=self.run_id,
                type=TrainingEventType.POLICY_UPDATED,
                step=self.step_idx,
                episode=self.episode_idx,
                metrics={"q_max": max(max(row) for row in self.q)},
            ),
        ]
