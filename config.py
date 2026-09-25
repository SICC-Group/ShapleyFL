"""Central configuration for the shared-actor Shapley FL experiment.

Edit this file for the main experiment protocol.  CLI arguments in ``main.py``
remain available for short ablations, but default values are defined here so
the number of FL rounds, RL trajectory length and all learning coefficients
stay in one place.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ExperimentConfig:
    # Current processed data has four label categories and four agents.
    agents: int = 4
    categories: int = 4

    # Match the paper protocol: 150 FL rounds per episode and 150 episodes.
    fl_rounds: int = 150
    rl_episodes: int = 150
    local_budget: int = 128
    local_lr: float = 0.001
    predictor_hidden: int = 32

    # Shared deterministic actor and centralized Q critic.
    actor_hidden: int = 64
    critic_hidden: int = 128
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    discount: float = 0.95
    target_tau: float = 0.01
    replay_capacity: int = 4096
    replay_batch: int = 64
    replay_warmup: int = 32
    # Complete the FL trajectory before changing the policy. Several replay
    # minibatches at the episode boundary keep the 150-episode run trainable.
    rl_updates_per_episode: int = 16
    policy_snapshot_interval_episodes: int = 10
    exploration_noise: float = 0.15
    gradient_clip: float = 1.0

    # Reward: alpha * (RMSE_t - RMSE_t+1) - beta * mean drift.
    reward_alpha: float = 1.0
    reward_beta: float = 0.01
    drift_epsilon: float = 1e-8
    target_epsilon: float = 1e-8

    # Exact four-player category Shapley.  One common-random-number local
    # update is used for each coalition; 2^4 coalitions remain tractable.
    shapley_repeats: int = 1
    shapley_aux_weight: float = 0.05
    shapley_rho: float = 0.8
    shapley_tau: float = 1.0
    contribution_epsilon: float = 1e-8
    history_lambda: float = 0.8
    reliability_current_weight: float = 0.5
    keep_fraction: float = 2.0 / 3.0
    # Reliability based client exclusion is opt-in.
    fldefense: bool = False

    # Byzantine count is zero by default.  If positive, clients 0, 1, ... are
    # Byzantine and their actor action is forcibly [0, 0, 0, 1].
    byzantine_agents: int = 0
    byzantine_forced_action: tuple = (0.0, 0.0, 0.0, 1.0)

    # Independent final comparisons use the same ten seeds for paired runs.
    evaluation_seed_count: int = 10
    evaluation_seed_start: int = 2000
    # Reuse a completed baseline-only run; set to None for automatic cache matching.
    baseline_run: Optional[str] = None


DEFAULT_CONFIG = ExperimentConfig()
