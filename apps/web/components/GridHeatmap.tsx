'use client';

import { Snapshot } from '../lib/types';

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function valueColor(value: number, min: number, max: number): string {
  if (max === min) {
    return 'rgb(235, 241, 248)';
  }
  const ratio = clamp((value - min) / (max - min), 0, 1);
  const r = Math.round(242 - ratio * 90);
  const g = Math.round(239 - ratio * 110);
  const b = Math.round(232 - ratio * 160);
  return `rgb(${r}, ${g}, ${b})`;
}

type Props = {
  snapshot: Snapshot | null;
};

export function GridHeatmap({ snapshot }: Props) {
  if (!snapshot) {
    return (
      <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
        <h2 className="text-xl font-semibold">Environment Canvas</h2>
        <p className="mt-2 text-sm text-slate-600">Run an experiment to see policy/value heatmaps.</p>
      </section>
    );
  }

  const { width, height, start_state, goal_states, hole_states, cliff_states, agent_state } = snapshot.env;
  const minValue = Math.min(...snapshot.values);
  const maxValue = Math.max(...snapshot.values);

  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <h2 className="text-xl font-semibold">Environment Canvas</h2>
      <div
        className="mt-4 grid gap-2"
        style={{ gridTemplateColumns: `repeat(${width}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: width * height }).map((_, state) => {
          const isStart = state === start_state;
          const isGoal = goal_states.includes(state);
          const isHole = hole_states.includes(state);
          const isCliff = cliff_states.includes(state);
          const isAgent = state === agent_state;
          const bg = valueColor(snapshot.values[state] ?? 0, minValue, maxValue);
          return (
            <div
              key={state}
              className="flex h-16 flex-col justify-between rounded-xl border border-slate-200 p-2 text-xs"
              style={{ background: bg }}
            >
              <div className="flex items-center justify-between">
                <span>S{state}</span>
                <span>{snapshot.policy_arrows[state] ?? '·'}</span>
              </div>
              <div className="flex items-center justify-between">
                <span>{(snapshot.values[state] ?? 0).toFixed(2)}</span>
                <span className="font-semibold">
                  {isAgent ? 'A' : isGoal ? 'G' : isStart ? 'S' : isHole ? 'H' : isCliff ? 'C' : ''}
                </span>
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-3 text-xs text-slate-600">A=Agent, S=Start, G=Goal, H=Hole, C=Cliff.</p>
    </section>
  );
}
