'use client';

import { GridEnvState, Snapshot } from '../lib/types';

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

function valueColor(value: number, vmin: number, vmax: number): string {
  if (vmax === vmin) return 'rgb(245,245,245)';
  const vrange = vmax - vmin;
  const zeroPos = clamp(-vmin / vrange, 0, 1);
  const valPos = clamp((value - vmin) / vrange, 0, 1);

  if (valPos <= zeroPos) {
    const t = zeroPos > 0 ? (zeroPos - valPos) / zeroPos : 0;
    return `rgb(${Math.min(255, Math.round(248 + t * 7))},${Math.max(0, Math.round(248 - t * 210))},${Math.max(0, Math.round(248 - t * 215))})`;
  } else {
    const remaining = 1 - zeroPos;
    const t = remaining > 0 ? (valPos - zeroPos) / remaining : 0;
    return `rgb(${Math.max(0, Math.round(248 - t * 225))},${Math.min(255, Math.round(248 - t * 80))},${Math.max(0, Math.round(248 - t * 165))})`;
  }
}

function computeOptimalPath(
  policy: number[],
  env: GridEnvState,
  maxLen = 300
): number[] {
  const { width, height, start_state, goal_states, hole_states, cliff_states, wall_states } = env;
  const goals = new Set(goal_states);
  const holes = new Set(hole_states);
  const cliffs = new Set(cliff_states);
  const walls = new Set(wall_states ?? []);
  const path: number[] = [start_state];
  let state = start_state;
  const visited = new Set<number>();

  for (let i = 0; i < maxLen; i++) {
    if (goals.has(state) || holes.has(state)) break;
    if (visited.has(state)) break;
    visited.add(state);

    const action = policy[state] ?? 0;
    let row = Math.floor(state / width);
    let col = state % width;
    if (action === 0) row = Math.max(0, row - 1);
    else if (action === 1) col = Math.min(width - 1, col + 1);
    else if (action === 2) row = Math.min(height - 1, row + 1);
    else col = Math.max(0, col - 1);
    const next = row * width + col;
    if (next === state || walls.has(next)) break;
    if (cliffs.has(next)) { path.push(next); break; }
    state = next;
    path.push(state);
  }
  return path;
}

type Props = {
  snapshot: Snapshot | null;
  label?: string;
};

export function GridHeatmap({ snapshot, label }: Props) {
  if (!snapshot) {
    return (
      <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
        <h2 className="text-xl font-semibold">{label ?? 'Environment Canvas'}</h2>
        <p className="mt-2 text-sm text-slate-600">Run an experiment to see policy/value heatmaps.</p>
      </section>
    );
  }

  const gridEnv = snapshot.env as GridEnvState;
  const { width, height, start_state, goal_states, hole_states, cliff_states, agent_state } = gridEnv;
  const wall_states = gridEnv.wall_states ?? [];
  const wallSet = new Set(wall_states);
  const goalSet = new Set(goal_states);
  const holeSet = new Set(hole_states);
  const cliffSet = new Set(cliff_states);

  const nonWallValues = snapshot.values.filter((_, i) => !wallSet.has(i));
  const minValue = nonWallValues.length ? Math.min(...nonWallValues) : 0;
  const maxValue = nonWallValues.length ? Math.max(...nonWallValues) : 0;

  const optPath = computeOptimalPath(snapshot.policy, gridEnv);
  const optPathSet = new Set(optPath);
  const optPathIdx = new Map(optPath.map((s, i) => [s, i]));
  const reachesGoal = optPath.length > 0 && goalSet.has(optPath[optPath.length - 1]);

  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-xl font-semibold">{label ?? 'Environment Canvas'}</h2>
        <span className="text-xs text-slate-500">
          optimal path: {optPath.length} steps {reachesGoal ? '✓' : '(no goal)'}
        </span>
      </div>

      {/* Color scale legend */}
      <div className="mb-3 flex items-center gap-2 text-xs text-slate-500">
        <span>Value:</span>
        <span className="rounded px-2 py-0.5 text-white" style={{ background: 'rgb(255,38,33)' }}>low</span>
        <span>→</span>
        <span className="rounded border border-slate-200 px-2 py-0.5">0</span>
        <span>→</span>
        <span className="rounded px-2 py-0.5 text-white" style={{ background: 'rgb(23,168,83)' }}>high</span>
      </div>

      <div
        className="grid gap-1"
        style={{ gridTemplateColumns: `repeat(${width}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: width * height }).map((_, state) => {
          const isWall = wallSet.has(state);
          const isGoal = goalSet.has(state);
          const isHole = holeSet.has(state);
          const isCliff = cliffSet.has(state);
          const isStart = state === start_state;
          const isAgent = state === agent_state;
          const isOnPath = optPathSet.has(state);
          const pathIdx = optPathIdx.get(state);

          if (isWall) {
            return (
              <div
                key={state}
                className="flex h-14 items-center justify-center rounded-lg text-xs text-slate-400"
                style={{
                  background: 'repeating-linear-gradient(45deg,#d1d5db,#d1d5db 3px,#e5e7eb 3px,#e5e7eb 8px)',
                }}
                title={`Wall — state ${state}`}
              />
            );
          }

          const bg = valueColor(snapshot.values[state] ?? 0, minValue, maxValue);
          const border = isOnPath
            ? '2px solid #2563eb'
            : isGoal
            ? '2px solid #16a34a'
            : isStart
            ? '2px solid #7c3aed'
            : '1px solid #e2e8f0';

          const badge = isAgent ? 'A' : isGoal ? 'G' : isStart ? 'S' : isHole ? 'H' : isCliff ? 'C' : '';
          const badgeColor = isAgent
            ? '#1a56d6'
            : isGoal
            ? '#16a34a'
            : isStart
            ? '#7c3aed'
            : isHole
            ? '#dc2626'
            : isCliff
            ? '#ea580c'
            : '#64748b';

          return (
            <div
              key={state}
              className="relative flex h-14 flex-col justify-between rounded-lg p-1 text-xs"
              style={{ background: bg, border }}
            >
              {isOnPath && pathIdx !== undefined && (
                <span
                  className="absolute right-1 top-0.5 text-[9px] font-bold text-blue-600"
                >
                  {pathIdx}
                </span>
              )}
              <div className="flex items-center justify-between">
                <span className="text-[9px] text-slate-400">s{state}</span>
                <span className="text-lg font-bold leading-none">{snapshot.policy_arrows[state] ?? '·'}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[10px] text-slate-500">{(snapshot.values[state] ?? 0).toFixed(2)}</span>
                <span className="text-[11px] font-bold" style={{ color: badgeColor }}>{badge}</span>
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-slate-500">
        A=Agent · S=Start · G=Goal · H=Hole · C=Cliff ·{' '}
        <span className="font-medium text-blue-600">blue border = optimal path</span> ·{' '}
        <span
          className="inline-block h-3 w-5 rounded"
          style={{
            background: 'repeating-linear-gradient(45deg,#d1d5db,#d1d5db 2px,#e5e7eb 2px,#e5e7eb 6px)',
          }}
        />{' '}
        = wall
      </p>
    </section>
  );
}
