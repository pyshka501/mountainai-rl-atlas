"""Deep Q-Network (DQN) algorithm — pure numpy implementation.

Architecture
------------
- Online network  : 2-layer MLP  (input → 64 → 64 → n_actions)
- Target network  : copy of online, synced every ``target_update_freq`` steps
- Input encoding  : one-hot vector over the tabular state index
- Loss            : MSE on a random mini-batch from the replay buffer
- Optimizer       : vanilla SGD (accumulated mini-batch gradients)

Key hyperparameters
-------------------
lr                  learning rate (default 0.005)
gamma               discount (default 0.99)
epsilon             initial exploration (default 1.0)
epsilon_min         minimum epsilon after decay (default 0.05)
epsilon_decay       per-episode multiplicative decay (default 0.995)
hidden_size         neurons per hidden layer (default 64)
batch_size          replay mini-batch size (default 32)
replay_capacity     max replay buffer size (default 2000)
target_update_freq  hard-sync target net every N learn steps (default 20)
"""
from __future__ import annotations

import statistics

import numpy as np

from rl_atlas_core.schemas import EvaluationResult, TrainingEvent, TrainingEventType

from .utils import policy_arrows


# ── Replay buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-capacity circular replay buffer."""

    def __init__(self, capacity: int, rng: np.random.RandomState):
        self._cap = capacity
        self._rng = rng
        self._states: list[int] = []
        self._actions: list[int] = []
        self._rewards: list[float] = []
        self._next_states: list[int] = []
        self._dones: list[bool] = []
        self._pos = 0

    def push(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        if len(self._states) < self._cap:
            self._states.append(state)
            self._actions.append(action)
            self._rewards.append(reward)
            self._next_states.append(next_state)
            self._dones.append(done)
        else:
            self._states[self._pos] = state
            self._actions[self._pos] = action
            self._rewards[self._pos] = reward
            self._next_states[self._pos] = next_state
            self._dones[self._pos] = done
        self._pos = (self._pos + 1) % self._cap

    def sample(self, batch_size: int) -> list[tuple[int, int, float, int, bool]]:
        n = len(self._states)
        idx = self._rng.choice(n, size=min(batch_size, n), replace=False)
        return [
            (self._states[i], self._actions[i], self._rewards[i],
             self._next_states[i], self._dones[i])
            for i in idx
        ]

    def __len__(self) -> int:
        return len(self._states)


# ── Simple 2-layer MLP ────────────────────────────────────────────────────────

class MLP:
    """2-layer fully-connected network with ReLU activations.

    Forward: x → W1·x + b1 →[ReLU]→ W2·h + b2 →[ReLU]→ W3·h2 + b3
    Gradients computed analytically for one (state, action, target) triple.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        rng: np.random.RandomState,
    ):
        scale1 = np.sqrt(2.0 / input_size)
        scale2 = np.sqrt(2.0 / hidden_size)
        self.W1 = rng.randn(input_size, hidden_size) * scale1
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.randn(hidden_size, hidden_size) * scale2
        self.b2 = np.zeros(hidden_size)
        self.W3 = rng.randn(hidden_size, output_size) * scale2
        self.b3 = np.zeros(output_size)
        # Cached activations for backward pass
        self._x: np.ndarray | None = None
        self._z1: np.ndarray | None = None
        self._a1: np.ndarray | None = None
        self._z2: np.ndarray | None = None
        self._a2: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        self._z1 = x @ self.W1 + self.b1
        self._a1 = np.maximum(0.0, self._z1)
        self._z2 = self._a1 @ self.W2 + self.b2
        self._a2 = np.maximum(0.0, self._z2)
        return self._a2 @ self.W3 + self.b3

    def gradients(self, target_q: float, action: int) -> dict[str, np.ndarray]:
        """Compute MSE gradients for one transition."""
        q_vals = self.forward(self._x)          # re-use cached state
        error = q_vals[action] - target_q

        d_out = np.zeros_like(q_vals)
        d_out[action] = error

        d_a2 = d_out @ self.W3.T
        d_z2 = d_a2 * (self._z2 > 0.0)
        d_a1 = d_z2 @ self.W2.T
        d_z1 = d_a1 * (self._z1 > 0.0)

        return {
            "dW3": self._a2[:, None] * d_out[None, :],
            "db3": d_out,
            "dW2": self._a1[:, None] * d_z2[None, :],
            "db2": d_z2,
            "dW1": self._x[:, None] * d_z1[None, :],
            "db1": d_z1,
            "td_error": error,
        }

    def apply_gradients(self, grads: dict[str, np.ndarray], lr: float, n: int) -> None:
        self.W3 -= lr * grads["dW3"] / n
        self.b3 -= lr * grads["db3"] / n
        self.W2 -= lr * grads["dW2"] / n
        self.b2 -= lr * grads["db2"] / n
        self.W1 -= lr * grads["dW1"] / n
        self.b1 -= lr * grads["db1"] / n

    def copy_from(self, other: "MLP") -> None:
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()
        self.W3 = other.W3.copy()
        self.b3 = other.b3.copy()


# ── DQN adapter ───────────────────────────────────────────────────────────────

class DQNAdapter:
    """DQN using one-hot state encoding — compatible with any tabular environment."""

    name = "DQN"
    family = "deep"
    supported_env_types = ["tabular", "cartpole", "blackjack"]

    def initialize(self, env, config: dict) -> None:
        self.env = env
        self.config = config
        self.run_id = config["run_id"]
        self.gamma = float(config.get("gamma", 0.99))
        self.epsilon = float(config.get("epsilon", 1.0))
        self.epsilon_min = float(config.get("epsilon_min", 0.05))
        self.epsilon_decay = float(config.get("epsilon_decay", 0.995))
        self.lr = float(config.get("lr", 0.005))
        self.hidden_size = int(config.get("hidden_size", 64))
        self.batch_size = int(config.get("batch_size", 32))
        self.replay_capacity = int(config.get("replay_capacity", 2000))
        self.target_update_freq = int(config.get("target_update_freq", 20))
        self.max_episode_steps = int(config.get("max_episode_steps", 500))

        self.state_count = env.state_count
        self.action_count = env.action_count

        seed = int(config.get("seed", 42))
        import random
        self._py_rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)

        self.online_net = MLP(self.state_count, self.hidden_size, self.action_count, self._np_rng)
        self.target_net = MLP(self.state_count, self.hidden_size, self.action_count, self._np_rng)
        self.target_net.copy_from(self.online_net)

        self.buffer = ReplayBuffer(self.replay_capacity, self._np_rng)

        self.step_idx = 0
        self.episode_idx = 0
        self._learn_steps = 0

    def _one_hot(self, state: int) -> np.ndarray:
        x = np.zeros(self.state_count, dtype=np.float32)
        x[state] = 1.0
        return x

    def _select_action(self, state: int) -> int:
        if self._py_rng.random() < self.epsilon:
            return self._py_rng.randrange(self.action_count)
        q = self.online_net.forward(self._one_hot(state))
        return int(np.argmax(q))

    def _learn(self) -> float:
        if len(self.buffer) < self.batch_size:
            return 0.0

        batch = self.buffer.sample(self.batch_size)
        n = len(batch)

        # Accumulate gradients across mini-batch
        acc: dict[str, np.ndarray] | None = None
        total_loss = 0.0

        for state, action, reward, next_state, done in batch:
            x = self._one_hot(state)
            xn = self._one_hot(next_state)

            q_next = self.target_net.forward(xn)
            target = reward if done else reward + self.gamma * float(np.max(q_next))

            self.online_net.forward(x)   # populate cache
            g = self.online_net.gradients(target, action)

            if acc is None:
                acc = {k: v.copy() for k, v in g.items() if k != "td_error"}
            else:
                for k in acc:
                    acc[k] += g[k]
            total_loss += float(g["td_error"] ** 2) / 2.0

        if acc is not None:
            self.online_net.apply_gradients(acc, self.lr, n)

        self._learn_steps += 1
        if self._learn_steps % self.target_update_freq == 0:
            self.target_net.copy_from(self.online_net)

        return total_loss / n

    def train_step(self) -> list[TrainingEvent]:
        state = self.env.reset()
        total_reward = 0.0
        length = 0
        total_loss = 0.0

        for _ in range(self.max_episode_steps):
            action = self._select_action(state)
            next_state, reward, terminated, _, _ = self.env.step(action)
            self.buffer.push(state, action, reward, next_state, terminated)
            total_loss += self._learn()
            total_reward += reward
            length += 1
            state = next_state
            if terminated:
                break

        # Epsilon decay after each episode
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.step_idx += 1
        self.episode_idx += 1

        # Sample Q-max from a small subset of states for logging
        sample_states = range(min(50, self.state_count))
        q_max = float(max(
            np.max(self.online_net.forward(self._one_hot(s)))
            for s in sample_states
        ))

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
                metrics={"q_max": q_max, "epsilon": round(self.epsilon, 4)},
            ),
        ]

    def greedy_policy(self) -> list[int]:
        policy = []
        for state in range(self.state_count):
            if hasattr(self.env, "is_terminal") and self.env.is_terminal(state):
                policy.append(0)
                continue
            q = self.online_net.forward(self._one_hot(state))
            policy.append(int(np.argmax(q)))
        return policy

    def state_values(self) -> list[float]:
        return [
            float(np.max(self.online_net.forward(self._one_hot(s))))
            for s in range(self.state_count)
        ]

    def evaluate(self, n_episodes: int) -> EvaluationResult:
        rewards: list[float] = []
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

    def export_code_bundle(self):
        from pathlib import Path
        return Path(__file__).resolve()
