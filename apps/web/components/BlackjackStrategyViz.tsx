'use client';

import { Snapshot } from '../lib/types';

type StateInfo = {
  state: number;
  player_sum: number;
  dealer_card: number;
  usable_ace: boolean;
};

type BlackjackEnvState = {
  env_type: 'blackjack';
  player_hand: number[];
  dealer_card: number;
  player_sum: number;
  usable_ace: boolean;
  state_info: StateInfo[];
  state_count: number;
  action_count: number;
};

type Props = {
  snapshot: Snapshot | null;
  label?: string;
};

const DEALER_LABELS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10'];
const PLAYER_SUMS = Array.from({ length: 18 }, (_, i) => 21 - i); // 21 down to 4

function StrategyTable({
  title,
  stateInfo,
  policy,
  values,
}: {
  title: string;
  stateInfo: StateInfo[];
  policy: number[];
  values: number[];
}) {
  // Build lookup: (player_sum, dealer_card) → {action, value}
  const lookup = new Map<string, { action: number; value: number }>();
  for (const info of stateInfo) {
    const key = `${info.player_sum}-${info.dealer_card}`;
    lookup.set(key, {
      action: policy[info.state] ?? 0,
      value: values[info.state] ?? 0,
    });
  }

  const maxAbsVal = Math.max(1, ...Array.from(lookup.values()).map((v) => Math.abs(v.value)));

  const cellColor = (val: number, action: number) => {
    // Action color: green = hit (1), red/salmon = stick (0)
    const intensity = Math.min(1, Math.abs(val) / maxAbsVal);
    if (action === 1) {
      // Hit — green tones
      const g = Math.round(150 + intensity * 80);
      return `rgb(60, ${g}, 80)`;
    } else {
      // Stick — red tones
      const r = Math.round(160 + intensity * 80);
      return `rgb(${r}, 60, 60)`;
    }
  };

  return (
    <div>
      <p className="mb-1.5 text-sm font-semibold text-slate-700">{title}</p>
      <div className="overflow-x-auto">
        <table className="text-center text-xs">
          <thead>
            <tr>
              <th className="w-8 pr-1 text-right text-slate-500">↓P/D→</th>
              {DEALER_LABELS.map((d) => (
                <th key={d} className="w-7 px-0.5 text-slate-500 font-medium">{d}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {PLAYER_SUMS.map((ps) => (
              <tr key={ps}>
                <td className="pr-1 text-right font-semibold text-slate-600">{ps}</td>
                {[1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((dc) => {
                  const entry = lookup.get(`${ps}-${dc}`);
                  const action = entry?.action ?? 0;
                  const val = entry?.value ?? 0;
                  return (
                    <td
                      key={dc}
                      title={`P=${ps} D=${dc} | ${action === 1 ? 'Hit' : 'Stick'} | Q=${val.toFixed(2)}`}
                      className="h-5 w-7 cursor-default rounded-sm"
                      style={{ backgroundColor: cellColor(val, action) }}
                    />
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {/* Legend */}
      <div className="mt-1 flex items-center gap-3 text-xs text-slate-500">
        <span className="flex items-center gap-1">
          <span className="inline-block h-3 w-4 rounded-sm" style={{ backgroundColor: 'rgb(60,200,80)' }} />
          Hit
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-3 w-4 rounded-sm" style={{ backgroundColor: 'rgb(210,60,60)' }} />
          Stick
        </span>
        <span className="text-slate-400">Darker = higher |Q-value|</span>
      </div>
    </div>
  );
}

export function BlackjackStrategyViz({ snapshot, label }: Props) {
  const env = snapshot?.env as BlackjackEnvState | undefined;
  const policy = snapshot?.policy ?? [];
  const values = snapshot?.values ?? [];

  const noAceStates = env?.state_info.filter((s) => !s.usable_ace) ?? [];
  const aceStates = env?.state_info.filter((s) => s.usable_ace) ?? [];

  const hasData = policy.length > 0 && env?.state_info.length;

  return (
    <section className="rounded-3xl bg-atlas-panel p-4 shadow-card">
      <h2 className="mb-1 text-lg font-semibold text-slate-800">
        {label ?? 'Blackjack — Optimal Strategy'}
      </h2>
      <p className="mb-4 text-xs text-slate-500">
        Rows = player sum (4–21), columns = dealer showing (A–10).
        Colors show the learned policy: <span className="font-medium text-green-700">green = hit</span>,{' '}
        <span className="font-medium text-red-700">red = stick</span>.
      </p>

      {!hasData ? (
        <div className="flex h-40 items-center justify-center text-sm text-slate-400">
          Start a run to see the learned strategy
        </div>
      ) : (
        <div className="space-y-5">
          {/* Current hand status */}
          {env && env.player_hand.length > 0 && (
            <div className="flex flex-wrap gap-3 rounded-xl border border-slate-100 bg-white p-3 text-sm">
              <span className="text-slate-600">
                <span className="font-medium">Hand:</span>{' '}
                {env.player_hand.join(', ')} (sum {env.player_sum}
                {env.usable_ace ? ', usable ace' : ''})
              </span>
              <span className="text-slate-600">
                <span className="font-medium">Dealer shows:</span> {env.dealer_card}
              </span>
            </div>
          )}

          <StrategyTable
            title="Without usable ace"
            stateInfo={noAceStates}
            policy={policy}
            values={values}
          />

          <StrategyTable
            title="With usable ace"
            stateInfo={aceStates}
            policy={policy}
            values={values}
          />
        </div>
      )}
    </section>
  );
}
