'use client';

import { Snapshot } from '../lib/types';

type CartPoleEnvState = {
  env_type: 'cartpole';
  cart_position: number;
  cart_velocity: number;
  pole_angle: number;
  pole_angular_velocity: number;
  x_threshold: number;
  theta_threshold: number;
  state: number;
  step: number;
  state_count: number;
  action_count: number;
};

type Props = {
  snapshot: Snapshot | null;
  label?: string;
};

export function CartPoleViz({ snapshot, label }: Props) {
  const env = snapshot?.env as CartPoleEnvState | undefined;

  // SVG canvas dimensions
  const W = 420;
  const H = 200;
  const groundY = 160;
  const cartW = 60;
  const cartH = 24;
  const poleLen = 90;
  const wheelR = 8;

  // Map cart position to SVG x-coordinate
  const xThreshold = env?.x_threshold ?? 2.4;
  const cartX = env
    ? W / 2 + (env.cart_position / xThreshold) * (W / 2 - cartW / 2 - 20)
    : W / 2;

  const theta = env?.pole_angle ?? 0;
  const poleTopX = cartX + poleLen * Math.sin(theta);
  const poleTopY = groundY - cartH - poleLen * Math.cos(theta);

  const thetaDeg = ((theta * 180) / Math.PI).toFixed(2);
  const thetaThreshDeg = (((env?.theta_threshold ?? 0.2095) * 180) / Math.PI).toFixed(1);
  const pctAngle = Math.abs(theta) / (env?.theta_threshold ?? 0.2095);
  const poleColor = pctAngle > 0.8 ? '#ef4444' : pctAngle > 0.5 ? '#f97316' : '#22c55e';

  // Visit count heatmap: show top-10 most visited states as bars
  const visitCounts = snapshot?.overlay?.visit_counts ?? [];
  const maxVisits = Math.max(1, ...visitCounts);
  const topStates = [...visitCounts]
    .map((v, i) => ({ state: i, count: v }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 10);

  return (
    <section className="rounded-3xl bg-atlas-panel p-4 shadow-card">
      <h2 className="mb-3 text-lg font-semibold text-slate-800">
        {label ?? 'CartPole — Pole Balance'}
      </h2>

      {!snapshot ? (
        <div className="flex h-48 items-center justify-center text-sm text-slate-400">
          Start a run to see the pole visualization
        </div>
      ) : (
        <div className="space-y-4">
          {/* SVG CartPole drawing */}
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full rounded-xl border border-slate-200 bg-slate-50"
            style={{ maxHeight: 220 }}
          >
            {/* Track */}
            <line x1={20} y1={groundY + cartH / 2 + wheelR} x2={W - 20} y2={groundY + cartH / 2 + wheelR} stroke="#94a3b8" strokeWidth={2} />

            {/* Left / right threshold markers */}
            {[
              W / 2 - (W / 2 - cartW / 2 - 20),
              W / 2 + (W / 2 - cartW / 2 - 20),
            ].map((tx, i) => (
              <line key={i} x1={tx} y1={groundY - 20} x2={tx} y2={groundY + cartH / 2 + wheelR + 4}
                stroke="#f87171" strokeWidth={1.5} strokeDasharray="4 3" />
            ))}

            {/* Cart body */}
            <rect
              x={cartX - cartW / 2}
              y={groundY - cartH}
              width={cartW}
              height={cartH}
              rx={5}
              fill="#3b82f6"
              opacity={0.85}
            />

            {/* Wheels */}
            {[-1, 1].map((side, i) => (
              <circle key={i} cx={cartX + side * (cartW / 2 - wheelR - 4)} cy={groundY + wheelR - 4} r={wheelR} fill="#1e40af" />
            ))}

            {/* Pole */}
            <line
              x1={cartX}
              y1={groundY - cartH}
              x2={poleTopX}
              y2={poleTopY}
              stroke={poleColor}
              strokeWidth={6}
              strokeLinecap="round"
            />

            {/* Pole tip */}
            <circle cx={poleTopX} cy={poleTopY} r={5} fill={poleColor} />

            {/* Angle arc */}
            <text x={cartX + 8} y={groundY - cartH - 12} fontSize={10} fill="#475569">
              θ = {thetaDeg}°
            </text>
          </svg>

          {/* Stats row */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: 'Cart pos', value: env?.cart_position.toFixed(3) ?? '—' },
              { label: 'Cart vel', value: env?.cart_velocity.toFixed(3) ?? '—' },
              { label: 'Pole angle', value: `${thetaDeg}° / ±${thetaThreshDeg}°` },
              { label: 'Angular vel', value: env?.pole_angular_velocity.toFixed(3) ?? '—' },
            ].map(({ label: l, value }) => (
              <div key={l} className="rounded-xl border border-slate-100 bg-white p-2 text-center">
                <p className="text-xs text-slate-500">{l}</p>
                <p className="mt-0.5 text-sm font-semibold text-slate-800">{value}</p>
              </div>
            ))}
          </div>

          {/* Top visited states */}
          {topStates.some((s) => s.count > 0) && (
            <div>
              <p className="mb-1.5 text-xs font-medium text-slate-600">Top visited discrete states</p>
              <div className="space-y-1">
                {topStates.map(({ state, count }) => (
                  <div key={state} className="flex items-center gap-2 text-xs text-slate-600">
                    <span className="w-14 shrink-0">State {state}</span>
                    <div className="h-3 flex-1 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-blue-400"
                        style={{ width: `${(count / maxVisits) * 100}%` }}
                      />
                    </div>
                    <span className="w-8 text-right">{count}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
