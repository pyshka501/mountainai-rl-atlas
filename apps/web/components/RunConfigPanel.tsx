'use client';

import { CatalogEntry } from '../lib/types';

type Props = {
  environments: CatalogEntry[];
  algorithms: CatalogEntry[];
  envId: string;
  algoId: string;
  seed: number;
  maxSteps: number;
  evalInterval: number;
  maxEpisodeSteps: number;
  running: boolean;
  onChange: (next: {
    envId?: string;
    algoId?: string;
    seed?: number;
    maxSteps?: number;
    evalInterval?: number;
    maxEpisodeSteps?: number;
  }) => void;
  onRun: () => void;
};

export function RunConfigPanel(props: Props) {
  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <h2 className="text-xl font-semibold">Run Config</h2>
      <p className="mt-1 text-sm text-slate-600">Choose environment, algorithm, and budget.</p>

      <div className="mt-4 space-y-3">
        <label className="block text-sm font-medium">
          Environment
          <select
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            value={props.envId}
            onChange={(event) => props.onChange({ envId: event.target.value })}
          >
            {props.environments.map((env) => (
              <option key={env.id} value={env.id}>
                {env.name}
              </option>
            ))}
          </select>
        </label>

        <label className="block text-sm font-medium">
          Algorithm
          <select
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            value={props.algoId}
            onChange={(event) => props.onChange({ algoId: event.target.value })}
          >
            {props.algorithms.map((algo) => (
              <option key={algo.id} value={algo.id}>
                {algo.name}
              </option>
            ))}
          </select>
        </label>

        <label className="block text-sm font-medium">
          Seed
          <input
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            type="number"
            value={props.seed}
            min={0}
            onChange={(event) => props.onChange({ seed: Number(event.target.value) })}
          />
        </label>

        <label className="block text-sm font-medium">
          Max Steps
          <input
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            type="number"
            value={props.maxSteps}
            min={1}
            onChange={(event) => props.onChange({ maxSteps: Number(event.target.value) })}
          />
        </label>

        <label className="block text-sm font-medium">
          Eval Interval
          <input
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            type="number"
            value={props.evalInterval}
            min={1}
            onChange={(event) => props.onChange({ evalInterval: Number(event.target.value) })}
          />
        </label>

        <label className="block text-sm font-medium">
          Max Episode Steps
          <input
            className="mt-1 w-full rounded-xl border border-slate-200 p-2"
            type="number"
            value={props.maxEpisodeSteps}
            min={1}
            onChange={(event) => props.onChange({ maxEpisodeSteps: Number(event.target.value) })}
          />
        </label>
      </div>

      <button
        className="mt-5 w-full rounded-xl bg-atlas-accent px-4 py-2 font-semibold text-white disabled:opacity-50"
        disabled={props.running}
        onClick={props.onRun}
        type="button"
      >
        {props.running ? 'Training...' : 'Start Run'}
      </button>
    </section>
  );
}
