'use client';

import { useMemo, useRef, useState } from 'react';

import { CatalogResponse, Snapshot, TrainingEvent } from '../lib/types';
import { GridHeatmap } from './GridHeatmap';
import { LearningCurves } from './LearningCurves';
import { RunConfigPanel } from './RunConfigPanel';
import { TrajectoryReplay } from './TrajectoryReplay';

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

type Props = {
  catalog: CatalogResponse;
};

export function RunDashboard({ catalog }: Props) {
  const [envId, setEnvId] = useState(catalog.environments[0]?.id ?? 'gridworld-v1');
  const [algoId, setAlgoId] = useState(catalog.algorithms[0]?.id ?? 'q-learning-v1');
  const [seed, setSeed] = useState(42);
  const [maxSteps, setMaxSteps] = useState(40);
  const [evalInterval, setEvalInterval] = useState(10);
  const [maxEpisodeSteps, setMaxEpisodeSteps] = useState(60);

  const [runId, setRunId] = useState<string | null>(null);
  const [status, setStatus] = useState('idle');
  const [events, setEvents] = useState<TrainingEvent[]>([]);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const sourceRef = useRef<EventSource | null>(null);

  const rewards = useMemo(
    () =>
      events
        .filter((event) => event.type === 'episode_finished')
        .map((event) => Number(event.metrics.episode_reward ?? 0)),
    [events]
  );

  const lengths = useMemo(
    () =>
      events
        .filter((event) => event.type === 'episode_finished')
        .map((event) => Number(event.metrics.episode_length ?? 0)),
    [events]
  );

  const lastEval = useMemo(() => {
    const evalEvent = [...events].reverse().find((event) => event.type === 'evaluation_finished');
    return evalEvent?.metrics.eval_mean_reward;
  }, [events]);

  const closeStream = () => {
    if (sourceRef.current) {
      sourceRef.current.close();
      sourceRef.current = null;
    }
  };

  const startRun = async () => {
    closeStream();
    setEvents([]);
    setSnapshot(null);
    setStatus('queuing');

    const payload = {
      env_id: envId,
      algo_id: algoId,
      seed,
      hyperparameters: {
        alpha: 0.1,
        gamma: 0.99,
        epsilon: 0.1,
        eval_sweeps: 8
      },
      budget: {
        max_steps: maxSteps,
        eval_interval: evalInterval,
        max_episode_steps: maxEpisodeSteps
      },
      render: {
        include_snapshots: true,
        include_trajectories: true
      }
    };

    const response = await fetch(`${apiBase}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      setStatus('error');
      return;
    }

    const created = await response.json();
    setRunId(created.run_id);
    setStatus('running');

    const source = new EventSource(`${apiBase}/runs/${created.run_id}/events`);
    sourceRef.current = source;

    source.onmessage = (message) => {
      const parsed: TrainingEvent = JSON.parse(message.data);
      setEvents((prev) => [...prev, parsed]);
      if (parsed.payload?.snapshot) {
        setSnapshot(parsed.payload.snapshot);
      }
      if (parsed.type === 'training_completed') {
        setStatus('completed');
        closeStream();
      }
      if (parsed.type === 'error') {
        setStatus('failed');
        closeStream();
      }
    };

    source.onerror = () => {
      setStatus((prev) => (prev === 'completed' ? prev : 'stream_lost'));
      closeStream();
    };
  };

  return (
    <main className="mx-auto max-w-7xl px-4 py-6 md:px-8 md:py-10">
      <header className="mb-6">
        <h1 className="text-4xl font-bold tracking-tight">RL Atlas Tabular Lab</h1>
        <p className="mt-2 max-w-2xl text-sm text-slate-700">
          Compare tabular algorithms with live policy/value updates, trajectories, and reproducible run
          configs.
        </p>
      </header>

      <section className="mb-6 grid gap-4 rounded-3xl bg-atlas-panel p-4 shadow-card md:grid-cols-4">
        <div>
          <p className="text-xs uppercase text-slate-500">Run ID</p>
          <p className="truncate text-sm font-semibold">{runId ?? 'not started'}</p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Status</p>
          <p className="text-sm font-semibold">{status}</p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Events</p>
          <p className="text-sm font-semibold">{events.length}</p>
        </div>
        <div>
          <p className="text-xs uppercase text-slate-500">Last Eval Mean Reward</p>
          <p className="text-sm font-semibold">{lastEval?.toFixed(3) ?? 'n/a'}</p>
        </div>
      </section>

      <div className="grid gap-5 lg:grid-cols-[320px_1fr]">
        <RunConfigPanel
          algorithms={catalog.algorithms}
          environments={catalog.environments}
          envId={envId}
          algoId={algoId}
          seed={seed}
          maxSteps={maxSteps}
          evalInterval={evalInterval}
          maxEpisodeSteps={maxEpisodeSteps}
          running={status === 'queuing' || status === 'running'}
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

        <div className="space-y-5">
          <GridHeatmap snapshot={snapshot} />
          <LearningCurves rewards={rewards} lengths={lengths} />
          <TrajectoryReplay snapshot={snapshot} />
        </div>
      </div>
    </main>
  );
}
