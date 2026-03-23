from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass, field

import gradio as gr


# ── Grid Environment ──────────────────────────────────────────────────────────


@dataclass
class GridSpec:
    width: int
    height: int
    start_state: int
    goal_states: set[int]
    hole_states: set[int] = field(default_factory=set)
    cliff_states: set[int] = field(default_factory=set)
    wall_states: set[int] = field(default_factory=set)
    step_reward: float = -1.0
    goal_reward: float = 10.0
    hole_reward: float = 0.0
    cliff_reward: float = -100.0
    reset_on_cliff: bool = False


class TabularGridEnv:
    def __init__(self, spec: GridSpec):
        self.spec = spec
        self._agent_state = spec.start_state
        self._trajectory: list[int] = []

    @property
    def state_count(self) -> int:
        return self.spec.width * self.spec.height

    @property
    def action_count(self) -> int:
        return 4

    def reset(self) -> int:
        self._agent_state = self.spec.start_state
        self._trajectory = [self._agent_state]
        return self._agent_state

    def _move(self, state: int, action: int) -> int:
        row, col = divmod(state, self.spec.width)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(self.spec.width - 1, col + 1)
        elif action == 2:
            row = min(self.spec.height - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        next_state = row * self.spec.width + col
        if next_state in self.spec.wall_states:
            return state
        return next_state

    def is_terminal(self, state: int) -> bool:
        return state in self.spec.goal_states or state in self.spec.hole_states

    def model_step(self, state: int, action: int) -> tuple[int, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        next_state = self._move(state, action)
        if next_state in self.spec.goal_states:
            return next_state, self.spec.goal_reward, True
        if next_state in self.spec.hole_states:
            return next_state, self.spec.hole_reward, True
        if next_state in self.spec.cliff_states:
            return next_state, self.spec.cliff_reward, False
        return next_state, self.spec.step_reward, False

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated = self.model_step(self._agent_state, action)
        if next_state in self.spec.cliff_states and self.spec.reset_on_cliff and not terminated:
            self._agent_state = self.spec.start_state
        else:
            self._agent_state = next_state
        self._trajectory.append(self._agent_state)
        return self._agent_state, reward, terminated, False, {}

    def snapshot(self) -> dict:
        return {
            "width": self.spec.width,
            "height": self.spec.height,
            "start_state": self.spec.start_state,
            "goal_states": sorted(self.spec.goal_states),
            "hole_states": sorted(self.spec.hole_states),
            "cliff_states": sorted(self.spec.cliff_states),
            "wall_states": sorted(self.spec.wall_states),
            "trajectory": list(self._trajectory),
        }


class WindyGridEnv(TabularGridEnv):
    """Windy gridworld — wind pushes agent upward by column amount."""

    _WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]

    def _move(self, state: int, action: int) -> int:
        w, h = self.spec.width, self.spec.height
        row, col = divmod(state, w)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(w - 1, col + 1)
        elif action == 2:
            row = min(h - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        row = max(0, row - self._WIND[col])
        return row * w + col


# ── Environment factory ───────────────────────────────────────────────────────


def make_env(env_id: str) -> TabularGridEnv:
    if env_id == "gridworld-v1":
        return TabularGridEnv(
            GridSpec(width=5, height=5, start_state=0, goal_states={24},
                     step_reward=-1.0, goal_reward=10.0)
        )
    if env_id == "cliffwalking-v1":
        w = 12
        return TabularGridEnv(
            GridSpec(width=w, height=4, start_state=3 * w,
                     goal_states={3 * w + 11},
                     cliff_states={3 * w + c for c in range(1, 11)},
                     step_reward=-1.0, goal_reward=0.0,
                     cliff_reward=-100.0, reset_on_cliff=True)
        )
    if env_id == "frozenlake-v1":
        w = 4
        return TabularGridEnv(
            GridSpec(width=w, height=4, start_state=0, goal_states={15},
                     hole_states={1 * w + 1, 1 * w + 3, 2 * w + 3, 3 * w + 0},
                     step_reward=0.0, goal_reward=1.0, hole_reward=0.0)
        )
    if env_id == "maze-v1":
        w = 8
        walls = {
            0 * w + 2,
            1 * w + 2, 1 * w + 4, 1 * w + 5,
            2 * w + 4,
            3 * w + 0, 3 * w + 1, 3 * w + 2, 3 * w + 4, 3 * w + 6, 3 * w + 7,
            4 * w + 7,
            5 * w + 2, 5 * w + 3, 5 * w + 5,
            6 * w + 2, 6 * w + 5,
        }
        return TabularGridEnv(
            GridSpec(width=w, height=8, start_state=0, goal_states={63},
                     wall_states=walls, step_reward=-1.0, goal_reward=20.0)
        )
    if env_id == "fourrooms-v1":
        w = 9
        walls: set[int] = set()
        for c in range(w):
            walls.add(0 * w + c)
            walls.add(8 * w + c)
        for r in range(1, 8):
            walls.add(r * w + 0)
            walls.add(r * w + 8)
        for r in range(1, 8):
            if r not in (2, 6):
                walls.add(r * w + 4)
        for c in range(1, 8):
            if c not in (2, 6):
                walls.add(4 * w + c)
        return TabularGridEnv(
            GridSpec(width=w, height=9, start_state=1 * w + 1,
                     goal_states={7 * w + 7}, wall_states=walls,
                     step_reward=-1.0, goal_reward=20.0)
        )
    if env_id == "windy-gridworld-v1":
        w = 10
        env = WindyGridEnv(
            GridSpec(width=w, height=7, start_state=3 * w,
                     goal_states={3 * w + 7},
                     step_reward=-1.0, goal_reward=0.0)
        )
        return env
    raise ValueError(f"Unknown environment: {env_id}")


# ── Helpers ───────────────────────────────────────────────────────────────────


def argmax(values: list[float]) -> int:
    best_i, best_v = 0, values[0]
    for idx, v in enumerate(values[1:], 1):
        if v > best_v:
            best_i, best_v = idx, v
    return best_i


def eps_greedy(values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(values))
    return argmax(values)


def to_arrows(policy: list[int]) -> list[str]:
    m = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    return [m.get(a, "·") for a in policy]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def value_color(value: float, vmin: float, vmax: float) -> str:
    """Diverging red-white-green scale anchored at zero."""
    if vmax <= vmin:
        return "rgb(245,245,245)"
    vrange = vmax - vmin
    zero_pos = clamp(-vmin / vrange, 0.0, 1.0)
    val_pos = clamp((value - vmin) / vrange, 0.0, 1.0)
    if val_pos <= zero_pos:
        t = (zero_pos - val_pos) / max(zero_pos, 1e-9)
        r = min(255, int(248 + t * 7))
        g = max(0, int(248 - t * 210))
        b = max(0, int(248 - t * 215))
    else:
        remaining = 1.0 - zero_pos
        t = (val_pos - zero_pos) / max(remaining, 1e-9)
        r = max(0, int(248 - t * 225))
        g = min(255, int(248 - t * 80))
        b = max(0, int(248 - t * 165))
    return f"rgb({r},{g},{b})"


def compute_optimal_path(policy: list[int], env_state: dict, max_len: int = 300) -> list[int]:
    width = env_state["width"]
    height = env_state["height"]
    start = env_state["start_state"]
    goals = set(env_state["goal_states"])
    holes = set(env_state["hole_states"])
    cliffs = set(env_state["cliff_states"])
    walls = set(env_state.get("wall_states", []))

    path = [start]
    state = start
    visited: set[int] = set()
    for _ in range(max_len):
        if state in goals or state in holes:
            break
        if state in visited:
            break
        visited.add(state)
        action = policy[state] if state < len(policy) else 0
        row, col = divmod(state, width)
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(width - 1, col + 1)
        elif action == 2:
            row = min(height - 1, row + 1)
        elif action == 3:
            col = max(0, col - 1)
        next_state = row * width + col
        if next_state == state or next_state in walls:
            break
        if next_state in cliffs:
            path.append(next_state)
            break
        state = next_state
        path.append(state)
    return path


# ── Visualization ─────────────────────────────────────────────────────────────


def build_grid_html(env: dict, policy: list[int], values: list[float], title: str = "Policy / Value Heatmap") -> str:
    width = int(env["width"])
    goals = set(env["goal_states"])
    holes = set(env["hole_states"])
    cliffs = set(env["cliff_states"])
    walls = set(env.get("wall_states", []))
    start = int(env["start_state"])
    trajectory = env.get("trajectory", [])
    agent = trajectory[-1] if trajectory else start

    arrows = to_arrows(policy)
    non_wall_vals = [v for i, v in enumerate(values) if i not in walls]
    vmin = min(non_wall_vals) if non_wall_vals else 0.0
    vmax = max(non_wall_vals) if non_wall_vals else 0.0

    opt_path = compute_optimal_path(policy, env)
    opt_set = set(opt_path)
    opt_idx = {s: i for i, s in enumerate(opt_path)}
    reaches_goal = bool(opt_path) and opt_path[-1] in goals

    cells: list[str] = []
    for state in range(width * int(env["height"])):
        if state in walls:
            cell = (
                "<div style='border-radius:6px;min-height:52px;"
                "background:repeating-linear-gradient(45deg,#c8ccd2,#c8ccd2 3px,#dde1e7 3px,#dde1e7 8px);'>"
                "</div>"
            )
            cells.append(cell)
            continue

        value = values[state] if state < len(values) else 0.0
        arrow = arrows[state] if state < len(arrows) else "·"
        bg = value_color(value, vmin, vmax)

        if state == agent:
            badge, badge_col = "A", "#1a56d6"
        elif state in goals:
            badge, badge_col = "G", "#16a34a"
        elif state == start and state != agent:
            badge, badge_col = "S", "#7c3aed"
        elif state in holes:
            badge, badge_col = "H", "#dc2626"
        elif state in cliffs:
            badge, badge_col = "C", "#ea580c"
        else:
            badge, badge_col = "", "#555"

        path_mark = ""
        if state in opt_set:
            pidx = opt_idx[state]
            path_mark = (
                f"<span style='position:absolute;top:1px;right:2px;"
                f"font-size:8px;color:#2563eb;font-weight:700;'>{pidx}</span>"
            )
            border = "2px solid #2563eb"
        else:
            border = "1px solid #dde4ed"

        if state in goals:
            border = "2px solid #16a34a"
        elif state == start:
            border = "2px solid #7c3aed"

        cell = (
            f"<div style='position:relative;border:{border};border-radius:6px;"
            f"padding:4px 5px;background:{bg};min-height:52px;"
            f"display:flex;flex-direction:column;justify-content:space-between;'>"
            f"{path_mark}"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span style='font-size:8px;color:#aaa;'>s{state}</span>"
            f"<span style='font-size:20px;line-height:1;font-weight:bold;'>{arrow}</span>"
            f"</div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span style='font-size:10px;color:#555;'>{value:.2f}</span>"
            f"<b style='font-size:11px;color:{badge_col};'>{badge}</b>"
            f"</div>"
            f"</div>"
        )
        cells.append(cell)

    grid = "".join(cells)
    path_note = f"{len(opt_path)} steps {'✓' if reaches_goal else '(no goal)'}"
    legend = (
        "<div style='font-size:10px;color:#666;margin-bottom:5px;"
        "display:flex;gap:8px;flex-wrap:wrap;align-items:center;'>"
        "<span><b style='color:#1a56d6'>A</b>=Agent</span>"
        "<span><b style='color:#7c3aed'>S</b>=Start</span>"
        "<span><b style='color:#16a34a'>G</b>=Goal</span>"
        "<span><b style='color:#dc2626'>H</b>=Hole</span>"
        "<span><b style='color:#ea580c'>C</b>=Cliff</span>"
        f"<span style='border:2px solid #2563eb;padding:0 4px;border-radius:3px;'>"
        f"optimal path: {path_note}</span>"
        "</div>"
    )
    color_scale = (
        "<div style='font-size:10px;color:#666;margin-bottom:6px;"
        "display:flex;align-items:center;gap:4px;'>"
        "<span>Value:</span>"
        "<span style='padding:1px 7px;background:rgb(255,38,33);color:#fff;border-radius:3px;'>low</span>"
        "<span>→</span>"
        "<span style='padding:1px 7px;background:#f5f5f5;border:1px solid #ccc;border-radius:3px;'>0</span>"
        "<span>→</span>"
        "<span style='padding:1px 7px;background:rgb(23,168,83);color:#fff;border-radius:3px;'>high</span>"
        "</div>"
    )
    return (
        "<div>"
        f"<h3 style='margin:0 0 5px 0;font-size:14px;'>{title}</h3>"
        f"{legend}{color_scale}"
        f"<div style='display:grid;grid-template-columns:repeat({width},minmax(0,1fr));"
        f"gap:4px;max-width:{width * 100}px;'>{grid}</div>"
        "</div>"
    )


def sparkline(values: list[float], color: str, title: str, compare: list[float] | None = None, compare_color: str = "#7c3aed", compare_label: str = "") -> str:
    if not values:
        return (
            "<div style='padding:8px;border:1px solid #e3e8ee;border-radius:8px;'>"
            f"<b style='font-size:12px;'>{title}</b>"
            "<div style='font-size:11px;color:#999;margin-top:4px;'>No data yet.</div></div>"
        )
    W, H = 380.0, 100.0
    all_v = values + (compare or [])
    vmin, vmax = min(all_v), max(all_v)

    def yp(v: float) -> float:
        if vmax <= vmin:
            return H / 2
        return H - ((v - vmin) / (vmax - vmin)) * (H - 6) - 3

    def make_pts(vals: list[float]) -> str:
        step = W / max(1, len(vals) - 1)
        return " ".join(f"{i * step:.1f},{yp(v):.1f}" for i, v in enumerate(vals))

    pts1 = make_pts(values)
    grad_id = f"g{abs(hash(title)) % 9999}"
    svg = (
        f"<svg viewBox='0 0 {int(W)} {int(H)}' style='width:100%;height:80px;display:block;'>"
        f"<defs><linearGradient id='{grad_id}' x1='0' y1='0' x2='0' y2='1'>"
        f"<stop offset='0%' stop-color='{color}' stop-opacity='0.2'/>"
        f"<stop offset='100%' stop-color='{color}' stop-opacity='0.0'/></linearGradient></defs>"
        f"<polygon fill='url(#{grad_id})' points='0,{H} {pts1} {(len(values)-1)*W/max(1,len(values)-1):.1f},{H}'/>"
        f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{pts1}'/>"
    )
    if compare:
        pts2 = make_pts(compare)
        svg += f"<polyline fill='none' stroke='{compare_color}' stroke-width='2' stroke-dasharray='5,3' points='{pts2}'/>"
    svg += "</svg>"

    legend_html = ""
    if compare:
        legend_html = (
            f"<div style='font-size:10px;margin-bottom:3px;'>"
            f"<span style='color:{color};'>— primary</span>&nbsp;&nbsp;"
            f"<span style='color:{compare_color};'>-- {compare_label}</span></div>"
        )

    return (
        "<div style='padding:8px;border:1px solid #e3e8ee;border-radius:8px;'>"
        f"<b style='font-size:12px;'>{title}</b>"
        f"{legend_html}{svg}"
        f"<div style='font-size:10px;color:#888;'>min={vmin:.3f} · max={vmax:.3f} · last={values[-1]:.3f}</div>"
        "</div>"
    )


def build_curves_html(
    rewards: list[float], lengths: list[int],
    compare_rewards: list[float] | None = None,
    compare_lengths: list[int] | None = None,
    compare_label: str = "Compare",
) -> str:
    r_plot = sparkline(rewards, "#e05c3a", "Episode Reward",
                       compare_rewards, "#7c3aed", compare_label)
    l_plot = sparkline([float(v) for v in lengths], "#3f6fb5", "Episode Length",
                       [float(v) for v in compare_lengths] if compare_lengths else None,
                       "#059669", compare_label)
    return (
        "<div><h3 style='margin:0 0 6px 0;font-size:14px;'>Learning Curves</h3>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;'>"
        f"{r_plot}{l_plot}</div></div>"
    )


def build_trajectory_html(trajectory: list[int]) -> str:
    if not trajectory:
        return "<div style='font-size:11px;color:#999;'>No trajectory recorded.</div>"
    head = trajectory[:100]
    suffix = f" … (+{len(trajectory) - 100} more)" if len(trajectory) > 100 else ""
    path = " → ".join(str(v) for v in head) + suffix
    return (
        "<div><h3 style='margin:0 0 5px 0;font-size:14px;'>Last Episode Trajectory</h3>"
        f"<div style='font-size:10px;color:#888;margin-bottom:3px;'>steps={len(trajectory)}</div>"
        "<div style='font-size:11px;border:1px solid #e3e8ee;border-radius:7px;"
        f"padding:7px;max-height:80px;overflow:auto;'>{path}</div></div>"
    )


# ── Algorithm info ────────────────────────────────────────────────────────────

ALGO_INFO: dict[str, dict] = {
    "value-iteration-v1": {
        "formula": "V(s) ← max<sub>a</sub> [R(s,a) + γ · V(s')]",
        "pseudocode": (
            "Initialize V(s) = 0 for all s\n"
            "repeat:\n"
            "  for each s:\n"
            "    V(s) ← max_a [ R(s,a) + γ·V(s') ]\n"
            "until Δ < θ\n"
            "π(s) ← argmax_a [ R(s,a) + γ·V(s') ]"
        ),
        "character": (
            "Model-based DP. Guarantees optimal policy. Fast on small MDPs. "
            "Requires full transition model. Unaffected by episode length."
        ),
        "hyperparams": "γ (discount)",
    },
    "policy-iteration-v1": {
        "formula": "Eval: V<sup>π</sup>(s) = R(s,π(s)) + γ·V<sup>π</sup>(s')  |  Improve: π(s) ← argmax<sub>a</sub> Q(s,a)",
        "pseudocode": (
            "Initialize π(s) randomly\n"
            "repeat:\n"
            "  # Policy Evaluation\n"
            "  for each s: V(s) ← R(s,π(s)) + γ·V(s')\n"
            "  # Policy Improvement\n"
            "  for each s: π(s) ← argmax_a [R(s,a) + γ·V(s')]\n"
            "until π stable"
        ),
        "character": (
            "Model-based DP. Alternates evaluation and improvement. "
            "Fewer iterations than VI on smooth MDPs. Each step is costlier. Requires model."
        ),
        "hyperparams": "γ, eval_sweeps",
    },
    "td0-v1": {
        "formula": "V(S<sub>t</sub>) ← V(S<sub>t</sub>) + α[R<sub>t+1</sub> + γV(S<sub>t+1</sub>) − V(S<sub>t</sub>)]",
        "pseudocode": (
            "Initialize V(s) = 0\n"
            "for each episode:\n"
            "  S ← start\n"
            "  for each step:\n"
            "    A ← ε-greedy lookahead over V\n"
            "    S', R ← env.step(S, A)\n"
            "    V(S) += α[R + γV(S') − V(S)]\n"
            "    S ← S'"
        ),
        "character": (
            "Prediction algorithm (learns V(s), not Q). Policy extracted via model lookahead. "
            "Bootstraps one step: biased but low variance. No full episodes needed."
        ),
        "hyperparams": "α, γ, ε",
    },
    "sarsa-v1": {
        "formula": "Q(S,A) ← Q(S,A) + α[R + γQ(S',A') − Q(S,A)]  (A' ~ ε-greedy)",
        "pseudocode": (
            "Initialize Q(s,a) = 0\n"
            "for each episode:\n"
            "  S ← start; A ← ε-greedy(Q(S,·))\n"
            "  for each step:\n"
            "    S', R ← env.step(S, A)\n"
            "    A' ← ε-greedy(Q(S',·))\n"
            "    Q(S,A) += α[R + γQ(S',A') − Q(S,A)]\n"
            "    S, A ← S', A'"
        ),
        "character": (
            "On-policy TD control. Learns Q for the behavior policy (ε-greedy). "
            "Conservative near risky states — avoids cliff edge in CliffWalking. "
            "Converges to near-optimal under decreasing ε."
        ),
        "hyperparams": "α, γ, ε",
    },
    "q-learning-v1": {
        "formula": "Q(S,A) ← Q(S,A) + α[R + γ max<sub>a</sub> Q(S',a) − Q(S,A)]",
        "pseudocode": (
            "Initialize Q(s,a) = 0\n"
            "for each episode:\n"
            "  S ← start\n"
            "  for each step:\n"
            "    A ← ε-greedy(Q(S,·))\n"
            "    S', R ← env.step(S, A)\n"
            "    Q(S,A) += α[R + γ max_a Q(S',a) − Q(S,A)]\n"
            "    S ← S'"
        ),
        "character": (
            "Off-policy TD control. Bootstraps with greedy max — learns the optimal policy "
            "regardless of exploration. Takes riskier paths than SARSA. "
            "Compare with SARSA on CliffWalking to see the difference."
        ),
        "hyperparams": "α, γ, ε",
    },
    "monte-carlo-v1": {
        "formula": "G<sub>t</sub> = Σ γ<sup>k</sup>R<sub>t+k+1</sub>  |  Q(S<sub>t</sub>,A<sub>t</sub>) += (G<sub>t</sub> − Q) / N(S<sub>t</sub>,A<sub>t</sub>)",
        "pseudocode": (
            "Initialize Q(s,a) = 0, N(s,a) = 0\n"
            "for each episode:\n"
            "  Generate τ via ε-greedy policy\n"
            "  G ← 0\n"
            "  for (Sₜ,Aₜ,Rₜ) backward:\n"
            "    G ← Rₜ + γ·G\n"
            "    N(Sₜ,Aₜ) += 1\n"
            "    Q(Sₜ,Aₜ) += (G − Q(Sₜ,Aₜ)) / N(Sₜ,Aₜ)"
        ),
        "character": (
            "Every-visit MC control. Uses complete unbiased returns — zero bias but high variance. "
            "Updates only after full episodes. Slow on long-horizon tasks. "
            "Does not bootstrap from estimated values."
        ),
        "hyperparams": "γ, ε",
    },
}

# ── Compatibility notes (algo_id → env_id → note) ────────────────────────────

COMPAT_NOTES: dict[str, dict[str, dict]] = {
    "td0-v1": {
        "maze-v1": {
            "level": "info",
            "msg": "TD(0) propagates values one step at a time. Long maze paths require many episodes before goal reward reaches the start. Increase training steps.",
        },
        "fourrooms-v1": {
            "level": "warning",
            "msg": "FourRooms has very long optimal paths. TD(0) value propagation is slow — policy quality will be poor with default step count. Increase max steps significantly.",
        },
        "windy-gridworld-v1": {
            "level": "info",
            "msg": "Wind is part of the deterministic model. TD(0) lookahead accounts for wind correctly, but convergence may require more episodes.",
        },
    },
    "monte-carlo-v1": {
        "maze-v1": {
            "level": "info",
            "msg": "Long episodes in the maze increase return variance. MC will learn, but slower than TD. Consider more training steps.",
        },
        "fourrooms-v1": {
            "level": "warning",
            "msg": "Episodes in FourRooms can be extremely long (agent gets stuck between rooms). Very high variance — MC may not converge well. Consider TD or DP methods instead.",
        },
        "windy-gridworld-v1": {
            "level": "info",
            "msg": "Wind increases episode length and therefore MC return variance. More training steps recommended.",
        },
        "cliffwalking-v1": {
            "level": "info",
            "msg": "Cliff resets create short truncated episodes. MC still works but cliff avoidance takes longer to learn than with TD methods.",
        },
    },
    "value-iteration-v1": {
        "windy-gridworld-v1": {
            "level": "ok",
            "msg": "VI uses model_step which includes wind. Finds the wind-optimal policy quickly and exactly.",
        },
        "maze-v1": {
            "level": "ok",
            "msg": "VI handles maze walls correctly — sweep-based updates are unaffected by path length.",
        },
        "fourrooms-v1": {
            "level": "ok",
            "msg": "VI is unaffected by episode length — model-based updates propagate values globally each sweep.",
        },
    },
    "sarsa-v1": {
        "cliffwalking-v1": {
            "level": "info",
            "msg": "SARSA learns a safer upper path, avoiding the cliff (on-policy, conservative). Compare with Q-Learning to see the difference!",
        },
        "fourrooms-v1": {
            "level": "info",
            "msg": "On-policy exploration through narrow doorways takes time. More steps or slightly lower ε helps.",
        },
    },
    "q-learning-v1": {
        "cliffwalking-v1": {
            "level": "info",
            "msg": "Q-Learning finds the optimal cliff-edge path (off-policy, bootstraps with max Q). Compare with SARSA!",
        },
    },
}

COMPAT_COLORS = {
    "ok": ("background:#f0fdf4;border:1px solid #86efac;", "#166534"),
    "info": ("background:#eff6ff;border:1px solid #93c5fd;", "#1e40af"),
    "warning": ("background:#fffbeb;border:1px solid #fcd34d;", "#92400e"),
    "error": ("background:#fef2f2;border:1px solid #fca5a5;", "#991b1b"),
}
COMPAT_ICONS = {"ok": "✓", "info": "ℹ", "warning": "⚠", "error": "✕"}


def build_algo_info_html(algo_id: str, env_id: str) -> str:
    info = ALGO_INFO.get(algo_id)
    if not info:
        return ""

    compat = COMPAT_NOTES.get(algo_id, {}).get(env_id)
    compat_html = ""
    if compat:
        lvl = compat["level"]
        style, color = COMPAT_COLORS.get(lvl, COMPAT_COLORS["info"])
        icon = COMPAT_ICONS.get(lvl, "ℹ")
        compat_html = (
            f"<div style='{style}border-radius:8px;padding:8px 10px;margin-top:8px;"
            f"font-size:12px;color:{color};display:flex;gap:6px;'>"
            f"<b>{icon}</b><span>{compat['msg']}</span></div>"
        )

    formula_html = (
        "<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;"
        "padding:8px 10px;margin-bottom:8px;font-size:12px;'>"
        f"<b>Update rule:</b> <span style='font-family:monospace;'>{info['formula']}</span></div>"
    )
    char_html = (
        f"<p style='font-size:12px;color:#475569;margin:0 0 8px 0;'>{info['character']}</p>"
    )
    pseudo_html = (
        "<details style='margin-bottom:6px;'>"
        "<summary style='cursor:pointer;font-size:12px;font-weight:600;color:#334155;'>Pseudocode ▸</summary>"
        "<pre style='margin:6px 0 0 0;background:#0f172a;color:#86efac;border-radius:8px;"
        f"padding:10px;font-size:11px;overflow-x:auto;white-space:pre;'>{info['pseudocode']}</pre>"
        "</details>"
    )
    hyper_html = f"<p style='font-size:11px;color:#94a3b8;margin:0;'>Hyperparams: {info['hyperparams']}</p>"

    return (
        "<div style='border:1px solid #e2e8f0;border-radius:10px;padding:10px;background:#fafbfc;'>"
        f"{formula_html}{char_html}{pseudo_html}{hyper_html}"
        f"{compat_html}</div>"
    )


# ── Algorithms ────────────────────────────────────────────────────────────────


class BaseAlgo:
    def __init__(self, env: TabularGridEnv, seed: int):
        self.env = env
        self.gamma = 0.99
        self.alpha = 0.1
        self.epsilon = 0.1
        self.eval_sweeps = 8
        self.max_episode_steps = 150
        self.rng = random.Random(seed)
        self.state_count = env.state_count
        self.action_count = env.action_count

    def train_step(self) -> tuple[float, int]:
        raise NotImplementedError

    def policy(self) -> list[int]:
        raise NotImplementedError

    def values(self) -> list[float]:
        raise NotImplementedError

    def evaluate(self, episodes: int = 5) -> tuple[float, float]:
        pol = self.policy()
        total_rewards: list[float] = []
        for _ in range(episodes):
            s = self.env.reset()
            total = 0.0
            for _ in range(self.max_episode_steps):
                a = pol[s]
                ns, r, term, _, _ = self.env.step(a)
                total += r
                s = ns
                if term:
                    break
            total_rewards.append(total)
        return statistics.fmean(total_rewards), statistics.pstdev(total_rewards) if len(total_rewards) > 1 else 0.0


class ValueIterationAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count
        self.p = [0] * self.state_count

    def _q(self, s: int, a: int) -> float:
        ns, r, term = self.env.model_step(s, a)
        return r + (0.0 if term else self.gamma * self.v[ns])

    def train_step(self) -> tuple[float, int]:
        nv = self.v.copy()
        for s in range(self.state_count):
            if self.env.is_terminal(s) or s in self.env.spec.wall_states:
                continue
            qs = [self._q(s, a) for a in range(self.action_count)]
            ba = argmax(qs)
            nv[s] = qs[ba]
            self.p[s] = ba
        self.v = nv
        mean_r, _ = self.evaluate(episodes=1)
        return mean_r, self.max_episode_steps

    def policy(self) -> list[int]:
        return self.p

    def values(self) -> list[float]:
        return self.v


class PolicyIterationAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count
        self.p = [self.rng.randrange(self.action_count) for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        for _ in range(self.eval_sweeps):
            for s in range(self.state_count):
                if self.env.is_terminal(s) or s in self.env.spec.wall_states:
                    continue
                ns, r, term = self.env.model_step(s, self.p[s])
                self.v[s] = r + (0.0 if term else self.gamma * self.v[ns])
        for s in range(self.state_count):
            if self.env.is_terminal(s) or s in self.env.spec.wall_states:
                continue
            qs = []
            for a in range(self.action_count):
                ns, r, term = self.env.model_step(s, a)
                qs.append(r + (0.0 if term else self.gamma * self.v[ns]))
            self.p[s] = argmax(qs)
        mean_r, _ = self.evaluate(episodes=1)
        return mean_r, self.max_episode_steps

    def policy(self) -> list[int]:
        return self.p

    def values(self) -> list[float]:
        return self.v


class TD0Algo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.v = [0.0] * self.state_count

    def _action(self, s: int) -> int:
        estimates = []
        for a in range(self.action_count):
            ns, r, term = self.env.model_step(s, a)
            estimates.append(r + (0.0 if term else self.gamma * self.v[ns]))
        return eps_greedy(estimates, self.epsilon, self.rng)

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            a = self._action(s)
            ns, r, term, _, _ = self.env.step(a)
            td_target = r + (0.0 if term else self.gamma * self.v[ns])
            self.v[s] += self.alpha * (td_target - self.v[s])
            total += r
            length += 1
            s = ns
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        pol = []
        for s in range(self.state_count):
            qs = []
            for a in range(self.action_count):
                ns, r, term = self.env.model_step(s, a)
                qs.append(r + (0.0 if term else self.gamma * self.v[ns]))
            pol.append(argmax(qs))
        return pol

    def values(self) -> list[float]:
        return self.v


class SarsaAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        a = eps_greedy(self.q[s], self.epsilon, self.rng)
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            ns, r, term, _, _ = self.env.step(a)
            na = eps_greedy(self.q[ns], self.epsilon, self.rng)
            target = r + (0.0 if term else self.gamma * self.q[ns][na])
            self.q[s][a] += self.alpha * (target - self.q[s][a])
            total += r
            length += 1
            s, a = ns, na
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class QLearningAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        total, length = 0.0, 0
        for _ in range(self.max_episode_steps):
            a = eps_greedy(self.q[s], self.epsilon, self.rng)
            ns, r, term, _, _ = self.env.step(a)
            target = r + (0.0 if term else self.gamma * max(self.q[ns]))
            self.q[s][a] += self.alpha * (target - self.q[s][a])
            total += r
            length += 1
            s = ns
            if term:
                break
        return total, length

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


class MonteCarloAlgo(BaseAlgo):
    def __init__(self, env: TabularGridEnv, seed: int):
        super().__init__(env, seed)
        self.q = [[0.0] * self.action_count for _ in range(self.state_count)]
        self._n = [[0] * self.action_count for _ in range(self.state_count)]

    def train_step(self) -> tuple[float, int]:
        s = self.env.reset()
        episode: list[tuple[int, int, float]] = []
        for _ in range(self.max_episode_steps):
            a = eps_greedy(self.q[s], self.epsilon, self.rng)
            ns, r, term, _, _ = self.env.step(a)
            episode.append((s, a, r))
            s = ns
            if term:
                break
        G = 0.0
        for st, ac, rew in reversed(episode):
            G = rew + self.gamma * G
            self._n[st][ac] += 1
            self.q[st][ac] += (G - self.q[st][ac]) / self._n[st][ac]
        total = sum(r for _, _, r in episode)
        return total, len(episode)

    def policy(self) -> list[int]:
        return [argmax(self.q[s]) for s in range(self.state_count)]

    def values(self) -> list[float]:
        return [max(self.q[s]) for s in range(self.state_count)]


def make_algo(algo_id: str, env: TabularGridEnv, seed: int) -> BaseAlgo:
    mapping = {
        "value-iteration-v1": ValueIterationAlgo,
        "policy-iteration-v1": PolicyIterationAlgo,
        "td0-v1": TD0Algo,
        "sarsa-v1": SarsaAlgo,
        "q-learning-v1": QLearningAlgo,
        "monte-carlo-v1": MonteCarloAlgo,
    }
    if algo_id not in mapping:
        raise ValueError(f"Unknown algorithm: {algo_id}")
    return mapping[algo_id](env, seed)


# ── Training logic ────────────────────────────────────────────────────────────

Snapshot = dict
SPEED_TO_INTERVAL = {"0.5x": 2.0, "1x": 1.0, "2x": 0.5, "4x": 0.25}

ENV_CHOICES = [
    "gridworld-v1", "cliffwalking-v1", "frozenlake-v1",
    "maze-v1", "fourrooms-v1", "windy-gridworld-v1",
]
ALGO_CHOICES = [
    "value-iteration-v1", "policy-iteration-v1",
    "td0-v1", "sarsa-v1", "q-learning-v1", "monte-carlo-v1",
]


def run_training(env_id: str, algo_id: str, seed: int, max_steps: int):
    try:
        env = make_env(env_id)
        algo = make_algo(algo_id, env, int(seed))
        rewards: list[float] = []
        lengths: list[int] = []
        snapshots: list[Snapshot] = []

        for step_i in range(int(max_steps)):
            r, ll = algo.train_step()
            rewards.append(float(r))
            lengths.append(int(ll))
            snapshots.append({
                "step": step_i + 1,
                "policy": algo.policy(),
                "values": algo.values(),
                "env_state": env.snapshot(),
                "rewards": rewards.copy(),
                "lengths": lengths.copy(),
            })

        eval_mean, eval_std = algo.evaluate(episodes=5)
        last = snapshots[-1]
        grid_html = build_grid_html(last["env_state"], last["policy"], last["values"])
        curves_html = build_curves_html(rewards, lengths)
        traj_html = build_trajectory_html(last["env_state"]["trajectory"])
        summary = {
            "status": "completed", "env_id": env_id, "algo_id": algo_id,
            "seed": int(seed), "steps": int(max_steps),
            "metrics": {
                "mean_episode_reward": round(statistics.fmean(rewards), 4) if rewards else 0.0,
                "last_reward": round(rewards[-1], 4) if rewards else 0.0,
                "eval_mean_reward": round(eval_mean, 4),
                "eval_std_reward": round(eval_std, 4),
            },
        }
        slider_upd = gr.update(minimum=0, maximum=len(snapshots) - 1, value=len(snapshots) - 1, step=1)
        return snapshots, grid_html, curves_html, traj_html, summary, json.dumps(summary, indent=2), slider_upd
    except Exception as exc:  # noqa: BLE001
        err = {"status": "error", "error": str(exc)}
        err_html = (
            f"<div style='padding:10px;border:1px solid #fca5a5;background:#fef2f2;"
            f"border-radius:8px;'><b>Error:</b> {exc}</div>"
        )
        return [], err_html, err_html, err_html, err, json.dumps(err, indent=2), gr.update(minimum=0, maximum=0, value=0)


def render_snapshot(step_idx: int, snapshots: list) -> tuple[str, str, str]:
    if not snapshots:
        return "", "", ""
    idx = max(0, min(int(step_idx), len(snapshots) - 1))
    snap = snapshots[idx]
    return (
        build_grid_html(snap["env_state"], snap["policy"], snap["values"]),
        build_curves_html(snap["rewards"], snap["lengths"]),
        build_trajectory_html(snap["env_state"]["trajectory"]),
    )


def advance_step(current: int, snapshots: list) -> tuple[int, str, str, str]:
    if not snapshots:
        return 0, "", "", ""
    nxt = (int(current) + 1) % len(snapshots)
    g, c, t = render_snapshot(nxt, snapshots)
    return nxt, g, c, t


def reset_to_start(snapshots: list) -> tuple[int, int, str, str, str]:
    g, c, t = render_snapshot(0, snapshots)
    return 0, 0, g, c, t


def run_comparison(env_id: str, algo1_id: str, algo2_id: str, seed: int, max_steps: int):
    """Run two algorithms on the same env/seed and return side-by-side results."""
    try:
        results = []
        for algo_id in (algo1_id, algo2_id):
            env = make_env(env_id)
            algo = make_algo(algo_id, env, int(seed))
            rewards: list[float] = []
            lengths: list[int] = []
            for _ in range(int(max_steps)):
                r, ll = algo.train_step()
                rewards.append(float(r))
                lengths.append(int(ll))
            pol = algo.policy()
            vals = algo.values()
            env_state = env.snapshot()
            results.append({"algo_id": algo_id, "policy": pol, "values": vals,
                            "env_state": env_state, "rewards": rewards, "lengths": lengths})

        r1, r2 = results[0], results[1]
        a1_name = algo1_id.replace("-v1", "").replace("-", " ").title()
        a2_name = algo2_id.replace("-v1", "").replace("-", " ").title()

        grid1 = build_grid_html(r1["env_state"], r1["policy"], r1["values"], title=f"[{a1_name}] Policy/Value")
        grid2 = build_grid_html(r2["env_state"], r2["policy"], r2["values"], title=f"[{a2_name}] Policy/Value")
        curves = build_curves_html(
            r1["rewards"], r1["lengths"],
            compare_rewards=r2["rewards"],
            compare_lengths=r2["lengths"],
            compare_label=a2_name,
        )
        summary = {
            "status": "completed",
            "env_id": env_id, "seed": int(seed), "steps": int(max_steps),
            algo1_id: {
                "mean_reward": round(statistics.fmean(r1["rewards"]), 4) if r1["rewards"] else 0.0,
                "last_reward": round(r1["rewards"][-1], 4) if r1["rewards"] else 0.0,
            },
            algo2_id: {
                "mean_reward": round(statistics.fmean(r2["rewards"]), 4) if r2["rewards"] else 0.0,
                "last_reward": round(r2["rewards"][-1], 4) if r2["rewards"] else 0.0,
            },
        }
        return grid1, grid2, curves, json.dumps(summary, indent=2)
    except Exception as exc:  # noqa: BLE001
        err_html = (
            f"<div style='padding:10px;border:1px solid #fca5a5;background:#fef2f2;"
            f"border-radius:8px;'><b>Error:</b> {exc}</div>"
        )
        return err_html, err_html, err_html, json.dumps({"status": "error", "error": str(exc)}, indent=2)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="RL Atlas — Tabular RL Playground", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# RL Atlas — Tabular RL Playground\n"
        "Classic tabular RL algorithms on grid environments. "
        "Train, replay step-by-step, inspect algorithm formulas, and compare algorithms side-by-side."
    )

    with gr.Tabs():

        # ── Tab 1: Single Run ─────────────────────────────────────────────────
        with gr.Tab("Single Run"):

            with gr.Row():
                with gr.Column(scale=1):
                    env_dd = gr.Dropdown(label="Environment", choices=ENV_CHOICES, value="gridworld-v1")
                    algo_dd = gr.Dropdown(label="Algorithm", choices=ALGO_CHOICES, value="q-learning-v1")
                    algo_info_html = gr.HTML(value=build_algo_info_html("q-learning-v1", "gridworld-v1"))
                with gr.Column(scale=1):
                    seed_num = gr.Number(label="Seed", value=42, precision=0)
                    max_steps_sl = gr.Slider(label="Training Steps", minimum=10, maximum=300, value=60, step=5)
                    run_btn = gr.Button("Run Training", variant="primary")

            # Replay controls
            with gr.Group():
                gr.Markdown("**Replay**")
                step_slider = gr.Slider(label="Step", minimum=0, maximum=59, value=59, step=1)
                with gr.Row():
                    play_btn = gr.Button("Play", scale=1)
                    pause_btn = gr.Button("Pause", scale=1)
                    reset_btn_single = gr.Button("Reset", scale=1)
                    speed_radio = gr.Radio(["0.5x", "1x", "2x", "4x"], value="1x", label="Speed", scale=3)

            # Outputs
            with gr.Row():
                with gr.Column(scale=3):
                    grid_out = gr.HTML()
                with gr.Column(scale=2):
                    curves_out = gr.HTML()
            traj_out = gr.HTML()

            with gr.Accordion("Summary JSON", open=False):
                summary_json_out = gr.JSON()
                summary_text_out = gr.Textbox(label="Raw JSON", lines=10)

            # State
            snapshots_state = gr.State([])
            current_step_state = gr.State(0)
            timer = gr.Timer(value=1.0, active=False)

            # Events: algo/env change → update info panel
            def on_algo_or_env_change(algo_id, env_id):
                return build_algo_info_html(algo_id, env_id)

            algo_dd.change(fn=on_algo_or_env_change, inputs=[algo_dd, env_dd], outputs=[algo_info_html])
            env_dd.change(fn=on_algo_or_env_change, inputs=[algo_dd, env_dd], outputs=[algo_info_html])

            # Run
            run_btn.click(
                fn=run_training,
                inputs=[env_dd, algo_dd, seed_num, max_steps_sl],
                outputs=[snapshots_state, grid_out, curves_out, traj_out,
                         summary_json_out, summary_text_out, step_slider],
            ).then(
                fn=lambda snaps: len(snaps) - 1 if snaps else 0,
                inputs=[snapshots_state], outputs=[current_step_state],
            )

            # Slider scrub
            step_slider.change(
                fn=render_snapshot,
                inputs=[step_slider, snapshots_state],
                outputs=[grid_out, curves_out, traj_out],
            ).then(fn=lambda s: int(s), inputs=[step_slider], outputs=[current_step_state])

            # Play / Pause / Reset
            play_btn.click(
                fn=lambda speed: gr.update(active=True, value=SPEED_TO_INTERVAL.get(speed, 1.0)),
                inputs=[speed_radio], outputs=[timer],
            )
            pause_btn.click(fn=lambda: gr.update(active=False), outputs=[timer])
            reset_btn_single.click(
                fn=reset_to_start, inputs=[snapshots_state],
                outputs=[current_step_state, step_slider, grid_out, curves_out, traj_out],
            )

            # Timer tick
            timer.tick(
                fn=advance_step,
                inputs=[current_step_state, snapshots_state],
                outputs=[current_step_state, grid_out, curves_out, traj_out],
            ).then(fn=lambda s: int(s), inputs=[current_step_state], outputs=[step_slider])

            speed_radio.change(
                fn=lambda speed: gr.update(value=SPEED_TO_INTERVAL.get(speed, 1.0)),
                inputs=[speed_radio], outputs=[timer],
            )

        # ── Tab 2: Compare Algorithms ─────────────────────────────────────────
        with gr.Tab("Compare Algorithms"):
            gr.Markdown(
                "Run two algorithms on the same environment and seed. "
                "Grids and learning curves are shown side-by-side / overlaid."
            )

            with gr.Row():
                cmp_env_dd = gr.Dropdown(label="Environment", choices=ENV_CHOICES, value="cliffwalking-v1")
                cmp_seed = gr.Number(label="Seed", value=42, precision=0)
                cmp_steps = gr.Slider(label="Training Steps", minimum=10, maximum=300, value=80, step=5)

            with gr.Row():
                cmp_algo1 = gr.Dropdown(label="Algorithm A", choices=ALGO_CHOICES, value="sarsa-v1")
                cmp_algo2 = gr.Dropdown(label="Algorithm B", choices=ALGO_CHOICES, value="q-learning-v1")

            with gr.Row():
                cmp_algo1_info = gr.HTML(value=build_algo_info_html("sarsa-v1", "cliffwalking-v1"))
                cmp_algo2_info = gr.HTML(value=build_algo_info_html("q-learning-v1", "cliffwalking-v1"))

            cmp_run_btn = gr.Button("Run Comparison", variant="primary")

            with gr.Row():
                cmp_grid1 = gr.HTML()
                cmp_grid2 = gr.HTML()

            cmp_curves = gr.HTML()

            with gr.Accordion("Comparison Summary", open=False):
                cmp_summary = gr.Textbox(label="JSON", lines=14)

            # Info panels update on selection
            cmp_algo1.change(
                fn=lambda a, e: build_algo_info_html(a, e),
                inputs=[cmp_algo1, cmp_env_dd], outputs=[cmp_algo1_info],
            )
            cmp_algo2.change(
                fn=lambda a, e: build_algo_info_html(a, e),
                inputs=[cmp_algo2, cmp_env_dd], outputs=[cmp_algo2_info],
            )
            cmp_env_dd.change(
                fn=lambda e, a1, a2: (build_algo_info_html(a1, e), build_algo_info_html(a2, e)),
                inputs=[cmp_env_dd, cmp_algo1, cmp_algo2],
                outputs=[cmp_algo1_info, cmp_algo2_info],
            )

            cmp_run_btn.click(
                fn=run_comparison,
                inputs=[cmp_env_dd, cmp_algo1, cmp_algo2, cmp_seed, cmp_steps],
                outputs=[cmp_grid1, cmp_grid2, cmp_curves, cmp_summary],
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
