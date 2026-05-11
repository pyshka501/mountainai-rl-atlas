from .schemas import CatalogEntry

ENVIRONMENT_CATALOG = [
    CatalogEntry(
        id="gridworld-v1",
        family="tabular",
        name="GridWorld",
        description="Deterministic 5×5 grid navigation with sparse terminal reward.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="cliffwalking-v1",
        family="tabular",
        name="CliffWalking",
        description="Classic cliff task with high negative penalties near goal path.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="frozenlake-v1",
        family="tabular",
        name="FrozenLake",
        description="Frozen lake with holes and sparse success reward.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="maze-v1",
        family="tabular",
        name="Maze",
        description="8×8 maze with internal walls. Agent must navigate from top-left to bottom-right.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="fourrooms-v1",
        family="tabular",
        name="FourRooms",
        description="Classic 4-room 9×9 gridworld. Agent must find narrow doorways to reach the goal.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="windy-gridworld-v1",
        family="tabular",
        name="WindyGridWorld",
        description="Sutton & Barto Example 6.5. Upward wind varies by column, distorting optimal paths.",
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="cartpole-v1",
        family="control",
        name="CartPole",
        description="Balance a pole on a cart. Continuous physics discretized into 162 states. Classic benchmark for control algorithms.",
        supported_env_types=["cartpole"],
    ),
    CatalogEntry(
        id="blackjack-v1",
        family="card",
        name="Blackjack",
        description="Hit or stick to beat the dealer without exceeding 21. 360 tabular states. Visualizes the optimal strategy table.",
        supported_env_types=["blackjack"],
    ),
    CatalogEntry(
        id="car-rental-v1",
        family="tabular",
        name="Jack's Car Rental",
        description=(
            "Sutton & Barto Example 4.2. Move cars overnight between two rental"
            " locations to maximize daily profit. 441 states × 11 actions."
            " Canonical Policy Iteration example."
        ),
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="random-walk-v1",
        family="tabular",
        name="Random Walk",
        description=(
            "Sutton & Barto Example 6.2. Five-state linear chain with terminals"
            " at both ends. True values are 1/6, 2/6, …, 5/6."
            " Classic TD(0) vs Monte Carlo demonstration."
        ),
        supported_env_types=["tabular"],
    ),
    CatalogEntry(
        id="student-mdp-v1",
        family="tabular",
        name="Student MDP",
        description=(
            "Textbook Example 3.7 — a 4-state graph MDP (Classes, Pub, Studying,"
            " Sleep). Optimal V*(Classes) = 7 at γ = 0.9. Ideal for visualising"
            " the Bellman equation on a small graph."
        ),
        supported_env_types=["tabular"],
    ),
]

ALGORITHM_CATALOG = [
    CatalogEntry(
        id="value-iteration-v1",
        family="tabular",
        name="Value Iteration",
        description="Dynamic programming updates using Bellman optimality backup.",
        supported_env_types=["tabular"],
        default_hyperparameters={"gamma": 0.99},
    ),
    CatalogEntry(
        id="policy-iteration-v1",
        family="tabular",
        name="Policy Iteration",
        description="Alternates policy evaluation and policy improvement.",
        supported_env_types=["tabular"],
        default_hyperparameters={"gamma": 0.99, "eval_sweeps": 10},
    ),
    CatalogEntry(
        id="td0-v1",
        family="tabular",
        name="TD(0)",
        description="One-step temporal-difference value prediction.",
        supported_env_types=["tabular"],
        default_hyperparameters={"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
    ),
    CatalogEntry(
        id="sarsa-v1",
        family="tabular",
        name="SARSA",
        description="On-policy temporal-difference control. Safer near cliffs.",
        supported_env_types=["tabular"],
        default_hyperparameters={"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
    ),
    CatalogEntry(
        id="q-learning-v1",
        family="tabular",
        name="Q-Learning",
        description="Off-policy temporal-difference control with greedy bootstrap.",
        supported_env_types=["tabular"],
        default_hyperparameters={"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1},
    ),
    CatalogEntry(
        id="monte-carlo-v1",
        family="tabular",
        name="Monte Carlo",
        description="Every-visit MC control with epsilon-greedy. Unbiased returns, high variance.",
        supported_env_types=["tabular"],
        default_hyperparameters={"gamma": 0.99, "epsilon": 0.1},
    ),
    CatalogEntry(
        id="dqn-v1",
        family="deep",
        name="DQN",
        description="Deep Q-Network with experience replay and target network. 2-layer MLP trained with mini-batch SGD.",
        supported_env_types=["tabular", "cartpole", "blackjack"],
        default_hyperparameters={
            "gamma": 0.99,
            "epsilon": 1.0,
            "epsilon_min": 0.05,
            "epsilon_decay": 0.995,
            "lr": 0.005,
            "hidden_size": 64,
            "batch_size": 32,
            "replay_capacity": 2000,
            "target_update_freq": 20,
        },
    ),
]
