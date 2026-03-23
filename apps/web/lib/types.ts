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

export type Snapshot = {
  policy: number[];
  policy_arrows: string[];
  values: number[];
  env: {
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
  overlay: {
    visit_counts: number[];
    trajectory: number[];
  };
};
