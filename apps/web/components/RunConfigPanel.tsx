'use client';

import { CatalogEntry } from '../lib/types';
import { ALGO_INFO, COMPAT_NOTES } from '../lib/algoInfo';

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

const COMPAT_COLORS = {
  ok: 'bg-green-50 border-green-200 text-green-800',
  info: 'bg-blue-50 border-blue-200 text-blue-800',
  warning: 'bg-amber-50 border-amber-300 text-amber-900',
  error: 'bg-red-50 border-red-300 text-red-900',
};

const COMPAT_ICONS = { ok: '✓', info: 'ℹ', warning: '⚠', error: '✕' };

export function RunConfigPanel(props: Props) {
  const info = ALGO_INFO[props.algoId];
  const compatNote = COMPAT_NOTES[props.algoId]?.[props.envId];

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

        {/* Algorithm info panel */}
        {info && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
            {/* Formula */}
            <div className="mb-2">
              <span className="font-semibold text-slate-700">Update rule: </span>
              <span
                className="font-mono text-slate-600"
                dangerouslySetInnerHTML={{ __html: info.formula }}
              />
            </div>

            {/* Character */}
            <p className="mb-2 text-slate-600">{info.character}</p>

            {/* Pseudocode */}
            <details>
              <summary className="cursor-pointer font-semibold text-slate-700 hover:text-slate-900">
                Pseudocode ▸
              </summary>
              <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-900 p-3 text-xs leading-5 text-green-300">
                {info.pseudocode}
              </pre>
            </details>

            <p className="mt-2 text-slate-500">
              <span className="font-medium">Hyperparams:</span> {info.hyperparams}
            </p>
          </div>
        )}

        {/* Compatibility note */}
        {compatNote && (
          <div
            className={`flex gap-2 rounded-xl border p-3 text-xs ${COMPAT_COLORS[compatNote.level]}`}
          >
            <span className="shrink-0 font-bold">{COMPAT_ICONS[compatNote.level]}</span>
            <span>{compatNote.message}</span>
          </div>
        )}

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
          <div className="mt-1 flex gap-1">
            {[200, 1000, 5000, 10000].map((n) => (
              <button
                key={n}
                type="button"
                className="flex-1 rounded-lg border border-slate-200 bg-slate-50 py-0.5 text-xs text-slate-600 hover:bg-slate-100"
                onClick={() => props.onChange({ maxSteps: n })}
              >
                {n}
              </button>
            ))}
          </div>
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
