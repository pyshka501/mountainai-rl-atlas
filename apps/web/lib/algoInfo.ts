export type AlgoInfo = {
  formula: string;          // HTML string with update rule
  pseudocode: string;       // plain text pseudocode
  character: string;        // short note on algorithm tendencies
  hyperparams: string;      // key hyperparameters
};

export type CompatNote = {
  level: 'ok' | 'info' | 'warning' | 'error';
  message: string;
};

export const ALGO_INFO: Record<string, AlgoInfo> = {
  'value-iteration-v1': {
    formula:
      'V(s) ← max<sub>a</sub> [R(s,a) + γ · V(s\')] <br/>' +
      'π(s) ← argmax<sub>a</sub> [R(s,a) + γ · V(s\')]',
    pseudocode: [
      'Initialize V(s) = 0 for all s',
      'repeat:',
      '  for each s ∈ S:',
      '    V(s) ← max_a [ R(s,a) + γ·V(s\') ]',
      'until Δ < θ',
      'π(s) ← argmax_a [ R(s,a) + γ·V(s\') ]',
    ].join('\n'),
    character:
      'Model-based DP. Guarantees the optimal policy. Converges fast on small MDPs. ' +
      'Requires full knowledge of transition dynamics (model).',
    hyperparams: 'γ (discount)',
  },

  'policy-iteration-v1': {
    formula:
      'Eval: V<sup>π</sup>(s) = R(s,π(s)) + γ·V<sup>π</sup>(s\') <br/>' +
      'Improve: π(s) ← argmax<sub>a</sub> [R(s,a) + γ·V(s\')]',
    pseudocode: [
      'Initialize π(s) randomly',
      'repeat:',
      '  # Policy Evaluation',
      '  repeat:',
      '    for each s: V(s) ← R(s,π(s)) + γ·V(s\')',
      '  until converged',
      '  # Policy Improvement',
      '  for each s: π(s) ← argmax_a [R(s,a) + γ·V(s\')]',
      'until π stable',
    ].join('\n'),
    character:
      'Model-based DP. Usually converges in fewer iterations than Value Iteration on smooth MDPs. ' +
      'Each step is more expensive (full evaluation sweep). Requires model.',
    hyperparams: 'γ, eval_sweeps',
  },

  'td0-v1': {
    formula:
      'V(S<sub>t</sub>) ← V(S<sub>t</sub>) + α[R<sub>t+1</sub> + γV(S<sub>t+1</sub>) − V(S<sub>t</sub>)]',
    pseudocode: [
      'Initialize V(s) = 0',
      'for each episode:',
      '  S ← start',
      '  for each step:',
      '    A ← ε-greedy lookahead over V',
      '    S\', R ← env.step(S, A)',
      '    V(S) ← V(S) + α[R + γV(S\') − V(S)]',
      '    S ← S\'',
    ].join('\n'),
    character:
      'Prediction algorithm — learns V(s), not Q(s,a). Policy is derived via model lookahead. ' +
      'Bootstraps from next-state value (biased but low variance). Does not require full episodes.',
    hyperparams: 'α, γ, ε',
  },

  'sarsa-v1': {
    formula:
      'Q(S,A) ← Q(S,A) + α[R + γQ(S\',A\') − Q(S,A)] <br/>' +
      'A\' ~ ε-greedy(Q(S\',·))',
    pseudocode: [
      'Initialize Q(s,a) = 0',
      'for each episode:',
      '  S ← start; A ← ε-greedy(Q(S,·))',
      '  for each step:',
      '    S\', R ← env.step(S, A)',
      '    A\' ← ε-greedy(Q(S\',·))',
      '    Q(S,A) += α[R + γQ(S\',A\') − Q(S,A)]',
      '    S, A ← S\', A\'',
    ].join('\n'),
    character:
      'On-policy TD control. Learns Q-values for the behaviour policy (ε-greedy). ' +
      'Conservative near dangerous states — e.g. avoids the cliff in CliffWalking. ' +
      'Converges to near-optimal policy under decreasing ε.',
    hyperparams: 'α, γ, ε',
  },

  'q-learning-v1': {
    formula:
      'Q(S,A) ← Q(S,A) + α[R + γ max<sub>a</sub> Q(S\',a) − Q(S,A)]',
    pseudocode: [
      'Initialize Q(s,a) = 0',
      'for each episode:',
      '  S ← start',
      '  for each step:',
      '    A ← ε-greedy(Q(S,·))',
      '    S\', R ← env.step(S, A)',
      '    Q(S,A) += α[R + γ max_a Q(S\',a) − Q(S,A)]',
      '    S ← S\'',
    ].join('\n'),
    character:
      'Off-policy TD control. Bootstraps with greedy max — learns the optimal policy ' +
      'regardless of the exploration policy. Takes riskier cliff-edge paths than SARSA. ' +
      'Can diverge with function approximation.',
    hyperparams: 'α, γ, ε',
  },

  'monte-carlo-v1': {
    formula:
      'G<sub>t</sub> = Σ<sub>k≥0</sub> γ<sup>k</sup>R<sub>t+k+1</sub> <br/>' +
      'Q(S<sub>t</sub>,A<sub>t</sub>) ← Q + (G<sub>t</sub> − Q) / N(S<sub>t</sub>,A<sub>t</sub>)',
    pseudocode: [
      'Initialize Q(s,a) = 0, N(s,a) = 0',
      'for each episode:',
      '  Generate τ = (S₀,A₀,R₁,…) via ε-greedy',
      '  G ← 0',
      '  for each (Sₜ, Aₜ, Rₜ) backward:',
      '    G ← Rₜ + γ·G',
      '    N(Sₜ,Aₜ) += 1',
      '    Q(Sₜ,Aₜ) += (G − Q(Sₜ,Aₜ)) / N(Sₜ,Aₜ)',
    ].join('\n'),
    character:
      'Every-visit MC control. Uses complete unbiased returns — zero bias, but high variance. ' +
      'Only updates after full episodes. Slow on long-horizon tasks. ' +
      'Does not bootstrap from estimated values.',
    hyperparams: 'γ, ε',
  },

  'dqn-v1': {
    formula:
      'Q(S,A) ← Q(S,A) + α[R + γ max<sub>a</sub> Q<sub>target</sub>(S\',a) − Q(S,A)] <br/>' +
      'θ<sup>−</sup> ← θ &nbsp; (every C steps)',
    pseudocode: [
      'Initialize online network θ, target network θ⁻ = θ',
      'Initialize replay buffer D',
      'for each episode:',
      '  S ← start',
      '  for each step:',
      '    A ← ε-greedy(Q(S,·; θ))',
      '    S\', R, done ← env.step(A)',
      '    D.push(S, A, R, S\', done)',
      '    if |D| ≥ batch_size:',
      '      sample mini-batch from D',
      '      y = R + γ · max_a Q(S\',a; θ⁻)  [if not done]',
      '      update θ to minimize (Q(S,A;θ) − y)²',
      '    every C steps: θ⁻ ← θ',
      '  ε ← max(ε_min, ε · decay)',
    ].join('\n'),
    character:
      'Deep Q-Network. Replaces the Q-table with a 2-layer MLP trained on random mini-batches ' +
      'from an experience replay buffer. The target network stabilises training. ' +
      'Works on any tabular env via one-hot encoding — ideal for CartPole and Blackjack.',
    hyperparams: 'lr, γ, ε, ε_decay, hidden_size, batch_size, target_update_freq',
  },
};

// Environment-specific compatibility notes per algorithm
export const COMPAT_NOTES: Record<string, Record<string, CompatNote>> = {
  'td0-v1': {
    'maze-v1': {
      level: 'info',
      message:
        'TD(0) propagates values one step at a time. Long maze paths mean many episodes before goal value reaches the start. Increase training steps.',
    },
    'fourrooms-v1': {
      level: 'warning',
      message:
        'FourRooms has very long optimal paths. TD(0) value propagation is slow — expect poor policy quality with default step count.',
    },
    'windy-gridworld-v1': {
      level: 'info',
      message:
        'Wind is part of the deterministic model. TD(0) lookahead accounts for wind correctly, but convergence may require more steps.',
    },
    'cartpole-v1': {
      level: 'error',
      message:
        'TD(0) uses model-based lookahead for action selection. CartPole has no analytical model — this run will fail.',
    },
    'blackjack-v1': {
      level: 'error',
      message:
        'TD(0) needs model_step for greedy lookahead. Blackjack is stochastic — this run will fail.',
    },
  },
  'monte-carlo-v1': {
    'maze-v1': {
      level: 'info',
      message:
        'Long episodes increase return variance. MC will learn eventually but needs more episodes than TD methods on this maze.',
    },
    'fourrooms-v1': {
      level: 'warning',
      message:
        'FourRooms episodes can be extremely long (agent gets stuck between rooms). Very high variance and slow convergence for MC. Consider TD methods instead.',
    },
    'windy-gridworld-v1': {
      level: 'info',
      message:
        'Wind can lead to long detours, increasing episode length and MC variance. More training steps recommended.',
    },
    'cliffwalking-v1': {
      level: 'info',
      message:
        'Cliff resets create short but sparse reward episodes. MC works, but cliff avoidance takes longer to learn than with TD.',
    },
    'cartpole-v1': {
      level: 'info',
      message:
        'Monte Carlo on CartPole works but converges slowly — episodes are short on early random policies. More steps needed than TD methods.',
    },
    'blackjack-v1': {
      level: 'ok',
      message:
        'Monte Carlo is the classic algorithm for Blackjack (Sutton & Barto, Chapter 5). Short episodes and clear returns make it ideal here.',
    },
  },
  'value-iteration-v1': {
    'windy-gridworld-v1': {
      level: 'info',
      message:
        'Value Iteration uses model_step which includes wind in transitions. VI finds the wind-optimal policy quickly and exactly.',
    },
    'maze-v1': {
      level: 'ok',
      message: 'VI sweeps find shortest paths around walls efficiently. Expect fast convergence.',
    },
    'fourrooms-v1': {
      level: 'ok',
      message: 'VI handles FourRooms well — model-based updates are not affected by episode length.',
    },
    'cartpole-v1': {
      level: 'error',
      message:
        'Value Iteration requires a deterministic transition model. CartPole uses physics simulation with no analytical model — this run will fail.',
    },
    'blackjack-v1': {
      level: 'error',
      message:
        'Value Iteration requires a deterministic model. Blackjack has stochastic card draws — this run will fail.',
    },
  },
  'policy-iteration-v1': {
    'fourrooms-v1': {
      level: 'ok',
      message: 'Policy Iteration is unaffected by episode length — evaluates policy analytically.',
    },
    'cartpole-v1': {
      level: 'error',
      message:
        'Policy Iteration requires model_step. CartPole has no analytical model — this run will fail.',
    },
    'blackjack-v1': {
      level: 'error',
      message:
        'Policy Iteration requires model_step. Blackjack is stochastic — this run will fail.',
    },
  },
  'sarsa-v1': {
    'cliffwalking-v1': {
      level: 'info',
      message:
        'SARSA learns a safer upper path, avoiding the cliff edge (on-policy, accounts for ε-exploration). Compare with Q-Learning to see the difference!',
    },
    'fourrooms-v1': {
      level: 'info',
      message: 'On-policy exploration through doorways takes time. More steps or lower ε helps.',
    },
    'cartpole-v1': {
      level: 'info',
      message:
        'SARSA works on discretized CartPole. Increase max_episode_steps to 500 and max_steps to 300+ for meaningful pole-balancing behaviour.',
    },
    'blackjack-v1': {
      level: 'info',
      message:
        'SARSA learns a slightly conservative strategy in Blackjack. On-policy updates account for exploration, so the policy may differ slightly from the optimal.',
    },
  },
  'q-learning-v1': {
    'cliffwalking-v1': {
      level: 'info',
      message:
        'Q-Learning learns the optimal (cliff-edge) path because it bootstraps from max Q regardless of exploration. Compare with SARSA!',
    },
    'blackjack-v1': {
      level: 'info',
      message:
        'Q-Learning works well for Blackjack. Off-policy learning converges to the near-optimal strategy. Compare with Monte Carlo — the classic choice for this task.',
    },
    'cartpole-v1': {
      level: 'info',
      message:
        'Q-Learning on discretized CartPole converges faster than Monte Carlo. Increase max_episode_steps to 300+ for longer balancing episodes.',
    },
  },
  'dqn-v1': {
    'cartpole-v1': {
      level: 'ok',
      message:
        'DQN is the recommended algorithm for CartPole. Set max_episode_steps ≥ 500 and max_steps ≥ 200 for best results. Watch epsilon decay in the metrics.',
    },
    'blackjack-v1': {
      level: 'ok',
      message:
        'DQN on Blackjack learns a near-optimal hit/stick policy via neural value function approximation. Compare the strategy table with Monte Carlo.',
    },
    'gridworld-v1': {
      level: 'info',
      message:
        'DQN on a 25-state grid uses one-hot encoding as input. It works correctly but offers no advantage over Q-Learning here — great for understanding how neural networks approximate tabular Q-values.',
    },
  },
};
