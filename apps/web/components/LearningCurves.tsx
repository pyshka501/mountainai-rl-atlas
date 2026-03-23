'use client';

type Series = {
  values: number[];
  color: string;
  label: string;
};

function LineChart({ series }: { series: Series[] }) {
  const allValues = series.flatMap((s) => s.values);
  if (!allValues.length) {
    return <p className="text-sm text-slate-500">No points yet.</p>;
  }

  const width = 420;
  const height = 130;
  const min = Math.min(...allValues);
  const max = Math.max(...allValues);

  const yScale = (value: number) => {
    if (max === min) return height / 2;
    return height - ((value - min) / (max - min)) * (height - 4) - 2;
  };

  return (
    <svg className="w-full" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Learning curve">
      {series.map((s) => {
        if (!s.values.length) return null;
        const xStep = s.values.length > 1 ? width / (s.values.length - 1) : width;
        const points = s.values
          .map((v, i) => `${(i * xStep).toFixed(1)},${yScale(v).toFixed(1)}`)
          .join(' ');
        return <polyline key={s.label} fill="none" stroke={s.color} strokeWidth="2.5" points={points} />;
      })}
    </svg>
  );
}

type Props = {
  rewards: number[];
  lengths: number[];
  compareRewards?: number[];
  compareLengths?: number[];
  compareLabel?: string;
  primaryLabel?: string;
};

export function LearningCurves({
  rewards,
  lengths,
  compareRewards,
  compareLengths,
  compareLabel = 'Compare',
  primaryLabel = 'Run',
}: Props) {
  const hasCompare = (compareRewards?.length ?? 0) > 0 || (compareLengths?.length ?? 0) > 0;

  const rewardSeries: Series[] = [
    { values: rewards, color: '#d95d39', label: primaryLabel },
    ...(hasCompare && compareRewards ? [{ values: compareRewards, color: '#7c3aed', label: compareLabel }] : []),
  ];

  const lengthSeries: Series[] = [
    { values: lengths, color: '#3f6fb5', label: primaryLabel },
    ...(hasCompare && compareLengths ? [{ values: compareLengths, color: '#059669', label: compareLabel }] : []),
  ];

  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <h2 className="text-xl font-semibold">Learning Curves</h2>

      {hasCompare && (
        <div className="mt-2 flex gap-4 text-xs">
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-6 rounded" style={{ background: '#d95d39' }} />
            {primaryLabel}
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-6 rounded" style={{ background: '#7c3aed' }} />
            {compareLabel} (reward)
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-6 rounded" style={{ background: '#3f6fb5' }} />
            {primaryLabel}
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-6 rounded" style={{ background: '#059669' }} />
            {compareLabel} (length)
          </span>
        </div>
      )}

      <div className="mt-4 grid gap-6 md:grid-cols-2">
        <div>
          <h3 className="mb-2 text-sm font-semibold text-slate-700">Episode Reward</h3>
          <LineChart series={rewardSeries} />
        </div>
        <div>
          <h3 className="mb-2 text-sm font-semibold text-slate-700">Episode Length</h3>
          <LineChart series={lengthSeries} />
        </div>
      </div>
    </section>
  );
}
