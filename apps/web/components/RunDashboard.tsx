'use client';

import { useMemo, useRef, useState } from 'react';

import { CatalogResponse, Snapshot, TrainingEvent } from '../lib/types';
import { BlackjackStrategyViz } from './BlackjackStrategyViz';
import { CartPolePlayground } from './CartPolePlayground';
import { CartPoleViz } from './CartPoleViz';
import { GridHeatmap } from './GridHeatmap';
import { LearningCurves } from './LearningCurves';
import { RunConfigPanel } from './RunConfigPanel';
import { TrajectoryReplay } from './TrajectoryReplay';

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

type Props = {
  catalog: CatalogResponse;
};

function buildPayload(
  envId: string,
  algoId: string,
  seed: number,
  maxSteps: number,
  evalInterval: number,
  maxEpisodeSteps: number
) {
  return {
    env_id: envId,
    algo_id: algoId,
    seed,
    hyperparameters: { alpha: 0.1, gamma: 0.99, epsilon: 0.1, eval_sweeps: 8 },
    budget: { max_steps: maxSteps, eval_interval: evalInterval, max_episode_steps: maxEpisodeSteps },
    render: { include_snapshots: true, include_trajectories: true },
  };
}

function envType(snapshot: Snapshot | null): string {
  return (snapshot?.env as { env_type?: string } | undefined)?.env_type ?? 'grid';
}

function EnvViz({ snapshot, label }: { snapshot: Snapshot | null; label?: string }) {
  const type = envType(snapshot);
  if (type === 'cartpole') return <CartPoleViz snapshot={snapshot} label={label} />;
  if (type === 'blackjack') return <BlackjackStrategyViz snapshot={snapshot} label={label} />;
  return <GridHeatmap snapshot={snapshot} label={label} />;
}

export function RunDashboard({ catalog }: Props) {
  // ── Primary run config ───────────────────────────────────────────────────
  const [envId, setEnvId] = useState(catalog.environments[0]?.id ?? 'gridworld-v1');
  const [algoId, setAlgoId] = useState(catalog.algorithms[0]?.id ?? 'q-learning-v1');
  const [seed, setSeed] = useState(42);
  const [maxSteps, setMaxSteps] = useState(200);
  const [evalInterval, setEvalInterval] = useState(10);
  const [maxEpisodeSteps, setMaxEpisodeSteps] = useState(60);

  // ── Comparison ────────────────────────────────────────────────────────────
  const [compareMode, setCompareMode] = useState(false);
  const [compareAlgoId, setCompareAlgoId] = useState(catalog.algorithms[1]?.id ?? 'sarsa-v1');

  // ── Primary run state ────────────────────────────────────────────────────
  const [runId, setRunId] = useState<string | null>(null);
  const [status, setStatus] = useState('idle');
  const [events, setEvents] = useState<TrainingEvent[]>([]);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const sourceRef = useRef<EventSource | null>(null);

  // ── Compare run state ────────────────────────────────────────────────────
  const [compareRunId, setCompareRunId] = useState<string | null>(null);
  const [compareStatus, setCompareStatus] = useState('idle');
  const [compareEvents, setCompareEvents] = useState<TrainingEvent[]>([]);
  const [compareSnapshot, setCompareSnapshot] = useState<Snapshot | null>(null);
  const compareSourceRef = useRef<EventSource | null>(null);

  // ── Derived metrics ──────────────────────────────────────────────────────
  const rewards = useMemo(
    () =>
      events
        .filter((e) => e.type === 'episode_finished')
        .map((e) => Number(e.metrics.episode_reward ?? 0)),
    [events]
  );
  const lengths = useMemo(
    () =>
      events
        .filter((e) => e.type === 'episode_finished')
        .map((e) => Number(e.metrics.episode_length ?? 0)),
    [events]
  );
  const lastEval = useMemo(() => {
    const ev = [...events].reverse().find((e) => e.type === 'evaluation_finished');
    return ev?.metrics.eval_mean_reward;
  }, [events]);

  const compareRewards = useMemo(
    () =>
      compareEvents
        .filter((e) => e.type === 'episode_finished')
        .map((e) => Number(e.metrics.episode_reward ?? 0)),
    [compareEvents]
  );
  const compareLengths = useMemo(
    () =>
      compareEvents
        .filter((e) => e.type === 'episode_finished')
        .map((e) => Number(e.metrics.episode_length ?? 0)),
    [compareEvents]
  );

  // ── Stream helpers ───────────────────────────────────────────────────────
  const closeStream = () => {
    sourceRef.current?.close();
    sourceRef.current = null;
  };
  const closeCompareStream = () => {
    compareSourceRef.current?.close();
    compareSourceRef.current = null;
  };

  async function runAlgo(
    algoIdToRun: string,
    onEvent: (e: TrainingEvent) => void,
    onComplete: () => void,
    sourceRefToUse: React.MutableRefObject<EventSource | null>,
    setRunIdFn: (id: string) => void
  ) {
    const payload = buildPayload(envId, algoIdToRun, seed, maxSteps, evalInterval, maxEpisodeSteps);
    const response = await fetch(`${apiBase}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error('Failed to start run');
    const created = await response.json();
    setRunIdFn(created.run_id);

    const source = new EventSource(`${apiBase}/runs/${created.run_id}/events`);
    sourceRefToUse.current = source;

    source.onmessage = (msg) => {
      const parsed: TrainingEvent = JSON.parse(msg.data);
      onEvent(parsed);
      if (parsed.type === 'training_completed' || parsed.type === 'error') {
        source.close();
        sourceRefToUse.current = null;
        onComplete();
      }
    };
    source.onerror = () => {
      source.close();
      sourceRefToUse.current = null;
    };
  }

  // ── Start run ────────────────────────────────────────────────────────────
  const startRun = async () => {
    closeStream();
    closeCompareStream();
    setEvents([]);
    setSnapshot(null);
    setCompareEvents([]);
    setCompareSnapshot(null);
    setStatus('running');
    setCompareStatus(compareMode ? 'queued' : 'idle');

    try {
      await runAlgo(
        algoId,
        (ev) => {
          setEvents((prev) => [...prev, ev]);
          if (ev.payload?.snapshot) setSnapshot(ev.payload.snapshot);
          if (ev.type === 'training_completed') setStatus('completed');
          if (ev.type === 'error') setStatus('failed');
        },
        async () => {
          if (!compareMode) return;
          setCompareStatus('running');
          try {
            await runAlgo(
              compareAlgoId,
              (ev) => {
                setCompareEvents((prev) => [...prev, ev]);
                if (ev.payload?.snapshot) setCompareSnapshot(ev.payload.snapshot);
                if (ev.type === 'training_completed') setCompareStatus('completed');
                if (ev.type === 'error') setCompareStatus('failed');
              },
              () => {},
              compareSourceRef,
              setCompareRunId
            );
          } catch {
            setCompareStatus('failed');
          }
        },
        sourceRef,
        setRunId
      );
    } catch {
      setStatus('failed');
    }
  };

  const primaryAlgoName = catalog.algorithms.find((a) => a.id === algoId)?.name ?? algoId;
  const compareAlgoName = catalog.algorithms.find((a) => a.id === compareAlgoId)?.name ?? compareAlgoId;
  const isRunning = status === 'running' || status === 'queuing' || compareStatus === 'running';

  return (
    <main className="mx-auto max-w-7xl px-4 py-6 md:px-8 md:py-10">
      <header className="mb-6">
        <h1 className="text-4xl font-bold tracking-tight">RL Atlas Tabular Lab</h1>
        <p className="mt-2 max-w-2xl text-sm text-slate-700">
          Compare tabular algorithms with live policy/value updates, trajectories, and reproducible run
          configs.
        </p>
      </header>

      {/* Status bar */}
      <section className="mb-6 grid gap-4 rounded-3xl bg-atlas-panel p-4 shadow-card md:grid-cols-4">
        <div>
          <p className="text-xs uppercase text-slate-500">Run ID</p>
          <p className="truncate text-sm font-semibold">{runId ?? 'not started'}</p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Status</p>
          <p className="text-sm font-semibold">{status}{compareMode ? ` / ${compareStatus}` : ''}</p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Events</p>
          <p className="text-sm font-semibold">
            {events.length}{compareMode ? ` / ${compareEvents.length}` : ''}
          </p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Last Eval Mean Reward</p>
          <p className="text-sm font-semibold">{lastEval?.toFixed(3) ?? 'n/a'}</p>
        </div>
      </section>

      <div className="grid gap-5 lg:grid-cols-[320px_1fr]">
        {/* Config panel */}
        <div className="space-y-3">
          <RunConfigPanel
            algorithms={catalog.algorithms}
            environments={catalog.environments}
            envId={envId}
            algoId={algoId}
            seed={seed}
            maxSteps={maxSteps}
            evalInterval={evalInterval}
            maxEpisodeSteps={maxEpisodeSteps}
            running={isRunning}
            onChange={(next) => {
              if (next.envId !== undefined) setEnvId(next.envId);
              if (next.algoId !== undefined) setAlgoId(next.algoId);
              if (next.seed !== undefined) setSeed(next.seed);
              if (next.maxSteps !== undefined) setMaxSteps(next.maxSteps);
              if (next.evalInterval !== undefined) setEvalInterval(next.evalInterval);
              if (next.maxEpisodeSteps !== undefined) setMaxEpisodeSteps(next.maxEpisodeSteps);
            }}
            onRun={startRun}
          />

          {/* Compare toggle + selector */}
          <section className="rounded-3xl bg-atlas-panel p-4 shadow-card">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-slate-800">Compare Algorithms</h3>
              <button
                className={`rounded-lg px-3 py-1 text-sm font-medium transition-colors ${
                  compareMode
                    ? 'bg-violet-600 text-white'
                    : 'bg-slate-200 text-slate-700 hover:bg-slate-300'
                }`}
                onClick={() => setCompareMode((m) => !m)}
                type="button"
              >
                {compareMode ? 'On' : 'Off'}
              </button>
            </div>

            {compareMode && (
              <label className="mt-3 block text-sm font-medium">
                Compare with
                <select
                  className="mt-1 w-full rounded-xl border border-slate-200 p-2"
                  value={compareAlgoId}
                  onChange={(e) => setCompareAlgoId(e.target.value)}
                >
                  {catalog.algorithms.map((algo) => (
                    <option key={algo.id} value={algo.id}>
                      {algo.name}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-xs text-slate-500">
                  Runs after the primary algorithm on the same env/seed.
                </p>
              </label>
            )}
          </section>
        </div>

        {/* Main content */}
        <div className="space-y-5">
          {/* Visualization — adapts to env type (grid / cartpole / blackjack) */}
          {compareMode ? (
            <div className="grid gap-4 lg:grid-cols-2">
              <EnvViz snapshot={snapshot} label={`${primaryAlgoName}`} />
              <EnvViz snapshot={compareSnapshot} label={`${compareAlgoName}`} />
            </div>
          ) : (
            <EnvViz snapshot={snapshot} />
          )}

          {/* Learning curves (overlay both series) */}
          <LearningCurves
            rewards={rewards}
            lengths={lengths}
            compareRewards={compareMode ? compareRewards : undefined}
            compareLengths={compareMode ? compareLengths : undefined}
            primaryLabel={primaryAlgoName}
            compareLabel={compareAlgoName}
          />

          {envType(snapshot) === 'grid' || envType(snapshot) === 'cartpole' || !snapshot ? (
            <TrajectoryReplay snapshot={snapshot} />
          ) : null}

          {/* CartPole interactive playground — shown after training completes */}
          {envType(snapshot) === 'cartpole' && status === 'completed' && runId && (
            <CartPolePlayground runId={runId} />
          )}
        </div>
      </div>
    </main>
  );
}
