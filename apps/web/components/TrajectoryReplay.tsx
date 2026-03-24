'use client';

import { useMemo, useState } from 'react';

import { GridEnvState, Snapshot } from '../lib/types';

type Props = {
  snapshot: Snapshot | null;
};

export function TrajectoryReplay({ snapshot }: Props) {
  const trajectory = (snapshot?.env as GridEnvState | undefined)?.trajectory ?? [];
  const [index, setIndex] = useState(0);

  const currentState = useMemo(() => {
    if (!trajectory.length) {
      return null;
    }
    const safeIndex = Math.min(index, trajectory.length - 1);
    return trajectory[safeIndex];
  }, [index, trajectory]);

  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <h2 className="text-xl font-semibold">Trajectory Replay</h2>
      {!trajectory.length ? (
        <p className="mt-2 text-sm text-slate-600">Trajectory will appear after episode events.</p>
      ) : (
        <>
          <p className="mt-2 text-sm text-slate-700">
            Step {Math.min(index + 1, trajectory.length)} / {trajectory.length} | State {currentState}
          </p>
          <input
            className="mt-3 w-full"
            min={0}
            max={Math.max(0, trajectory.length - 1)}
            step={1}
            type="range"
            value={Math.min(index, trajectory.length - 1)}
            onChange={(event) => setIndex(Number(event.target.value))}
          />
          <div className="mt-3 max-h-24 overflow-y-auto rounded-xl border border-slate-200 p-2 text-xs text-slate-700">
            {trajectory.join(' -> ')}
          </div>
        </>
      )}
    </section>
  );
}
