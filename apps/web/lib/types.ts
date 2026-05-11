export type CatalogEntry = {
  id: string;
  family: string;
  name: string;
  description: string;
  supported_env_types: string[];
  default_hyperparameters: Record<string, number | boolean>;
};

export type CatalogResponse = {
  environments: CatalogEntry[];
  algorithms: CatalogEntry[];
};

export type TrainingEvent = {
  run_id: string;
  type: string;
  step: number;
  episode: number;
  metrics: Record<string, number>;
  payload: {
    snapshot?: Snapshot;
    evaluation?: {
      mean_reward: number;
      std_reward: number;
      episodes: number;
    };
    error?: string;
  };
};

export type GridEnvState = {
  env_type?: 'grid' | undefined;
  width: number;
  height: number;
  agent_state: number;
  start_state: number;
  goal_states: number[];
  hole_states: number[];
  cliff_states: number[];
  wall_states: number[];
  trajectory: number[];
};

export type CartPoleEnvState = {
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

export type BlackjackEnvState = {
  env_type: 'blackjack';
  player_hand: number[];
  dealer_card: number;
  player_sum: number;
  usable_ace: boolean;
  state_info: Array<{
    state: number;
    player_sum: number;
    dealer_card: number;
    usable_ace: boolean;
  }>;
  state_count: number;
  action_count: number;
};

export type Snapshot = {
  policy: number[];
  policy_arrows: string[];
  values: number[];
  env: GridEnvState | CartPoleEnvState | BlackjackEnvState;
  overlay: {
    visit_counts: number[];
    trajectory: number[];
  };
};
