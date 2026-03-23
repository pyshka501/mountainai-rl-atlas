'use client';

type Props = {
  rewards: number[];
  lengths: number[];
};

function LineChart({ values, color }: { values: number[]; color: string }) {
  if (!values.length) {
    return <p className="text-sm text-slate-500">No points yet.</p>;
  }

  const width = 420;
  const height = 140;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const xStep = values.length > 1 ? width / (values.length - 1) : width;
  const yScale = (value: number) => {
    if (max === min) {
      return height / 2;
    }
    return height - ((value - min) / (max - min)) * height;
  };

  const points = values
    .map((value, index) => `${(index * xStep).toFixed(2)},${yScale(value).toFixed(2)}`)
    .join(' ');

  return (
    <svg className="w-full" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Learning curve">
      <polyline fill="none" stroke={color} strokeWidth="3" points={points} />
    </svg>
  );
}

export function LearningCurves({ rewards, lengths }: Props) {
  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <h2 className="text-xl font-semibold">Learning Curves</h2>
      <div className="mt-4 grid gap-6 md:grid-cols-2">
        <div>
          <h3 className="mb-2 text-sm font-semibold text-slate-700">Episode Reward</h3>
          <LineChart values={rewards} color="#d95d39" />
        </div>
        <div>
          <h3 className="mb-2 text-sm font-semibold text-slate-700">Episode Length</h3>
          <LineChart values={lengths} color="#3f6fb5" />
        </div>
      </div>
    </section>
  );
}
