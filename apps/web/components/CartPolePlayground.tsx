'use client';

import { useEffect, useRef, useState } from 'react';

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

const W = 460;
const H = 230;
const GROUND_Y = 175;
const CART_W = 64;
const CART_H = 26;
const POLE_LEN = 105;
const WHEEL_R = 9;
const PIVOT_X = W / 2;
const PIVOT_Y = GROUND_Y - CART_H;
const THETA_MAX = 0.2095;

type Frame = {
  step: number;
  cart_position: number;
  cart_velocity: number;
  pole_angle: number;
  pole_angular_velocity: number;
  action: number;
  reward: number;
  done: boolean;
};

type Props = { runId: string };

export function CartPolePlayground({ runId }: Props) {
  const [initialTheta, setInitialTheta] = useState(0.0);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [totalReward, setTotalReward] = useState<number | null>(null);
  const [xThreshold, setXThreshold] = useState(2.4);
  const [thetaThreshold, setThetaThreshold] = useState(THETA_MAX);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const isDragging = useRef(false);

  const isSetupMode = frames.length === 0;
  const currentFrame = frames[frameIdx] ?? null;

  // Derived SVG coords for playback or setup
  const cartXPx = (x: number, xThr: number) =>
    W / 2 + (x / xThr) * (W / 2 - CART_W / 2 - 20);

  const cx = currentFrame ? cartXPx(currentFrame.cart_position, xThreshold) : W / 2;
  const pivX = cx;
  const pivY = GROUND_Y - CART_H;
  const theta = currentFrame?.pole_angle ?? initialTheta;
  const poleTopX = pivX + POLE_LEN * Math.sin(theta);
  const poleTopY = pivY - POLE_LEN * Math.cos(theta);
  const pct = Math.abs(theta) / thetaThreshold;
  const poleColor = pct > 0.8 ? '#ef4444' : pct > 0.5 ? '#f97316' : '#22c55e';

  // Setup mode: pole drawn at fixed center
  const setupPoleTopX = PIVOT_X + POLE_LEN * Math.sin(initialTheta);
  const setupPoleTopY = PIVOT_Y - POLE_LEN * Math.cos(initialTheta);
  const setupPct = Math.abs(initialTheta) / THETA_MAX;
  const setupPoleColor = setupPct > 0.8 ? '#ef4444' : setupPct > 0.5 ? '#f97316' : '#22c55e';

  // Playback ticker
  useEffect(() => {
    if (playing) {
      intervalRef.current = setInterval(() => {
        setFrameIdx((i) => {
          if (i >= frames.length - 1) {
            setPlaying(false);
            return i;
          }
          return i + 1;
        });
      }, 50);
    } else {
      if (intervalRef.current) clearInterval(intervalRef.current);
    }
    return () => { if (intervalRef.current) clearInterval(intervalRef.current); };
  }, [playing, frames.length]);

  // Stop playing when frame reaches a "done" frame
  useEffect(() => {
    if (currentFrame?.done) setPlaying(false);
  }, [currentFrame]);

  // ── SVG drag to set initial angle ──────────────────────────────────────────
  const getSVGCoords = (e: React.MouseEvent) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * W,
      y: ((e.clientY - rect.top) / rect.height) * H,
    };
  };

  const applyAngleFromCoords = (e: React.MouseEvent) => {
    const pt = getSVGCoords(e);
    if (!pt) return;
    const dx = pt.x - PIVOT_X;
    const dy = PIVOT_Y - pt.y;
    const raw = Math.atan2(dx, dy); // angle from vertical
    setInitialTheta(Math.max(-THETA_MAX * 0.94, Math.min(THETA_MAX * 0.94, raw)));
  };

  const onMouseDown = (e: React.MouseEvent) => {
    if (!isSetupMode) return;
    isDragging.current = true;
    applyAngleFromCoords(e);
  };
  const onMouseMove = (e: React.MouseEvent) => {
    if (!isDragging.current) return;
    applyAngleFromCoords(e);
  };
  const stopDrag = () => { isDragging.current = false; };

  // ── API call ───────────────────────────────────────────────────────────────
  const runEpisode = async () => {
    setLoading(true);
    setFrames([]);
    setFrameIdx(0);
    setPlaying(false);
    try {
      const res = await fetch(`${API_BASE}/runs/${runId}/episode`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ initial_theta: initialTheta, initial_x: 0, max_steps: 400 }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setFrames(data.frames);
      setTotalReward(data.total_reward);
      setXThreshold(data.x_threshold);
      setThetaThreshold(data.theta_threshold);
      setFrameIdx(0);
      setPlaying(true);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFrames([]);
    setFrameIdx(0);
    setPlaying(false);
    setTotalReward(null);
  };

  const cartFill = currentFrame?.done ? '#ef4444' : '#3b82f6';
  const thetaDeg = ((theta * 180) / Math.PI).toFixed(1);
  const threshDeg = ((thetaThreshold * 180) / Math.PI).toFixed(1);

  const trackMarginX = W / 2 - (W / 2 - CART_W / 2 - 20);

  return (
    <section className="rounded-3xl bg-atlas-panel p-5 shadow-card">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-xl font-semibold">CartPole Playground</h2>
        {totalReward !== null && (
          <span className="rounded-full bg-blue-100 px-3 py-0.5 text-sm font-medium text-blue-800">
            {Math.round(totalReward)} steps survived
          </span>
        )}
      </div>
      <p className="mb-3 text-sm text-slate-500">
        {isSetupMode
          ? 'Click or drag on the canvas to set the initial pole angle, then run the episode.'
          : `Step ${frameIdx} / ${frames.length - 1}`}
      </p>

      {/* SVG canvas */}
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className={`w-full rounded-xl border border-slate-200 bg-slate-50 select-none${isSetupMode ? ' cursor-crosshair' : ''}`}
        style={{ maxHeight: 260 }}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={stopDrag}
        onMouseLeave={stopDrag}
      >
        {/* Track */}
        <line x1={20} y1={GROUND_Y + WHEEL_R + 4} x2={W - 20} y2={GROUND_Y + WHEEL_R + 4}
          stroke="#94a3b8" strokeWidth={2} />

        {/* Position threshold markers */}
        {[W / 2 - trackMarginX, W / 2 + trackMarginX].map((tx, i) => (
          <line key={i} x1={tx} y1={GROUND_Y - 35} x2={tx} y2={GROUND_Y + WHEEL_R + 8}
            stroke="#f87171" strokeWidth={1.5} strokeDasharray="4 3" />
        ))}

        {/* Cart */}
        <rect
          x={(isSetupMode ? PIVOT_X : cx) - CART_W / 2}
          y={GROUND_Y - CART_H}
          width={CART_W}
          height={CART_H}
          rx={5}
          fill={isSetupMode ? '#3b82f6' : cartFill}
          opacity={0.88}
        />

        {/* Wheels */}
        {[-1, 1].map((side, i) => (
          <circle
            key={i}
            cx={(isSetupMode ? PIVOT_X : cx) + side * (CART_W / 2 - WHEEL_R - 4)}
            cy={GROUND_Y + WHEEL_R - 4}
            r={WHEEL_R}
            fill="#1e40af"
          />
        ))}

        {/* Pole */}
        <line
          x1={isSetupMode ? PIVOT_X : pivX}
          y1={isSetupMode ? PIVOT_Y : pivY}
          x2={isSetupMode ? setupPoleTopX : poleTopX}
          y2={isSetupMode ? setupPoleTopY : poleTopY}
          stroke={isSetupMode ? setupPoleColor : poleColor}
          strokeWidth={7}
          strokeLinecap="round"
        />

        {/* Pole tip — draggable in setup mode */}
        <circle
          cx={isSetupMode ? setupPoleTopX : poleTopX}
          cy={isSetupMode ? setupPoleTopY : poleTopY}
          r={isSetupMode ? 9 : 5}
          fill={isSetupMode ? setupPoleColor : poleColor}
          style={isSetupMode ? { cursor: 'grab' } : undefined}
        />

        {/* Angle label */}
        <text
          x={(isSetupMode ? PIVOT_X : cx) + 8}
          y={GROUND_Y - CART_H - 14}
          fontSize={11}
          fill="#475569"
        >
          θ = {thetaDeg}° / ±{threshDeg}°
        </text>

        {/* Action arrow */}
        {!isSetupMode && currentFrame && currentFrame.action >= 0 && (
          <text
            x={currentFrame.action === 1 ? cx + CART_W / 2 + 6 : cx - CART_W / 2 - 22}
            y={GROUND_Y - CART_H / 2 + 6}
            fontSize={22}
            fill="#1e40af"
          >
            {currentFrame.action === 1 ? '→' : '←'}
          </text>
        )}

        {/* Setup mode hint */}
        {isSetupMode && (
          <text x={W / 2} y={H - 8} fontSize={10} fill="#94a3b8" textAnchor="middle">
            drag to set angle
          </text>
        )}
      </svg>

      {/* Controls */}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {isSetupMode ? (
          <button
            className="rounded-xl bg-atlas-accent px-5 py-2 text-sm font-semibold text-white disabled:opacity-50"
            onClick={runEpisode}
            disabled={loading}
            type="button"
          >
            {loading ? 'Running…' : '▶ Run Episode'}
          </button>
        ) : (
          <>
            <button
              className="rounded-xl bg-blue-600 px-4 py-1.5 text-sm font-semibold text-white"
              onClick={() => setPlaying((p) => !p)}
              type="button"
            >
              {playing ? '⏸ Pause' : '▶ Play'}
            </button>
            <input
              type="range"
              className="flex-1"
              min={0}
              max={frames.length - 1}
              value={frameIdx}
              onChange={(e) => { setPlaying(false); setFrameIdx(Number(e.target.value)); }}
            />
            <button
              className="rounded-xl bg-slate-200 px-4 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-300"
              onClick={reset}
              type="button"
            >
              ↩ New setup
            </button>
          </>
        )}
      </div>

      {/* Stats */}
      {currentFrame && (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
          {[
            { label: 'Cart pos', value: currentFrame.cart_position.toFixed(3) },
            { label: 'Cart vel', value: currentFrame.cart_velocity.toFixed(3) },
            { label: 'Pole angle', value: `${((currentFrame.pole_angle * 180) / Math.PI).toFixed(2)}°` },
            { label: 'Angular vel', value: currentFrame.pole_angular_velocity.toFixed(3) },
          ].map(({ label, value }) => (
            <div key={label} className="rounded-xl border border-slate-100 bg-white p-2 text-center">
              <p className="text-xs text-slate-500">{label}</p>
              <p className="mt-0.5 text-sm font-semibold text-slate-800">{value}</p>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
