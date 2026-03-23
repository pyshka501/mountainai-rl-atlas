from .schemas import CatalogEntry

ENVIRONMENT_CATALOG = [
    CatalogEntry(
        id="gridworld-v1",
        family="tabular",
        name="GridWorld",
        description="Deterministic grid navigation with sparse terminal reward.",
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
        description="On-policy temporal-difference control.",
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
]
