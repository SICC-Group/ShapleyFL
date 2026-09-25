"""Adaptive cluster sampling for FL; legacy feature search is explicitly selectable."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aggregator import Aggregator
from config import DEFAULT_CONFIG
from dataset import DataBundle
from environment import FeatureSearchEnv, choose_smallest
from federated import FLConfig, train_fl
from models import metrics
from policy import ActorCritic, PPO
from results import create_run_directory, dump, save_plots


BASE = Path(__file__).resolve().parent


def _parse_bool(value):
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sampling", "search", "fl"), default="sampling")
    parser.add_argument("--sampling-method", choices=("rl", "uniform"), default="rl")
    parser.add_argument("--min-samples", type=int, default=1, help="Minimum records per present category")
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--uniform-fraction", type=float, default=0.5)
    parser.add_argument("--sampling-budget-fraction", type=float,
                        help="Fix each client's per-round sample count at this fraction; RL reallocates across clusters")
    parser.add_argument("--sampling-cap-fraction", type=float,
                        help="RL may use less, but never more than this fraction in any client cluster per round")
    parser.add_argument("--sampling-cap-action-power", type=float, default=1.0,
                        help="Cap mode action shaping: >1 starts near the cap while preserving variable usage")
    parser.add_argument("--reward-alpha", type=float, default=DEFAULT_CONFIG.reward_alpha)
    parser.add_argument("--reward-beta", type=float, default=DEFAULT_CONFIG.reward_beta)
    parser.add_argument("--reward-gamma", type=float, default=0.01)
    parser.add_argument("--reward-loss-weight", type=float, default=0.0,
                        help="Additional per-round validation RMSE penalty to reward faster convergence")
    parser.add_argument("--policy-reward-baseline", choices=("none", "uniform"), default="none",
                        help="Subtract a matched uniform-run reward during PPO training")
    parser.add_argument("--drift-epsilon", type=float, default=DEFAULT_CONFIG.drift_epsilon)
    parser.add_argument("--target-epsilon", type=float, default=DEFAULT_CONFIG.target_epsilon)
    parser.add_argument("--discount", type=float, default=DEFAULT_CONFIG.discount)
    parser.add_argument("--data-dir", type=Path, default=BASE/"data"/"processed_data")
    parser.add_argument("--partition", choices=("iid", "non_iid_label"),
                        default="non_iid_label")
    parser.add_argument("--output-dir", "--results-dir", type=Path, default=BASE/"results")
    parser.add_argument("--features", type=Path, help="selected_features.json for --mode fl; omit for all features")
    parser.add_argument("--episodes", type=int, default=DEFAULT_CONFIG.rl_episodes, help="RL training episodes")
    parser.add_argument("--max-features", type=int, default=32, help="Maximum individual features per RL candidate")
    parser.add_argument("--min-features", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=0.05, help="Allowed relative validation objective increase vs all features")
    parser.add_argument("--quality-weight", type=float, default=10.0, help="Penalty for exceeding error tolerance")
    parser.add_argument("--search-rounds", type=int, default=50)
    parser.add_argument("--search-repeats", type=int, default=1)
    parser.add_argument("--shortlist", type=int, default=5, help="Number of candidate subsets independently rechecked")
    parser.add_argument("--confirm-repeats", type=int, default=2)
    parser.add_argument("--final-repeats", type=int, default=1)
    parser.add_argument("--final-seeds", type=int, nargs="+",
                        help="Explicit final-evaluation seeds, overriding --final-repeats")
    parser.add_argument("--policy-checkpoint", type=Path,
                        help="Load a saved policy; add --eval-only to skip further training")
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate --policy-checkpoint without RL training; --episodes is ignored")
    parser.add_argument("--rounds", type=int, default=DEFAULT_CONFIG.fl_rounds,
                        help="FL rounds per RL trajectory")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.local_budget)
    parser.add_argument("--local-lr", type=float, default=DEFAULT_CONFIG.local_lr)
    parser.add_argument("--hidden", type=int, default=DEFAULT_CONFIG.predictor_hidden)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rollout-episodes", type=int, default=4, help="Complete subset episodes per PPO update")
    parser.add_argument("--policy-lr", type=float, default=DEFAULT_CONFIG.actor_lr)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--evaluate-test", action="store_true", help="Final retrained models only; never candidate search")
    parser.add_argument("--aggregation", choices=Aggregator.METHODS, default="mean")
    parser.add_argument("--byzantine", type=int, default=DEFAULT_CONFIG.byzantine_agents,
                        help="Number of Byzantine agents; IDs 0..f-1 are used")
    parser.add_argument("--actor-hidden", type=int, default=DEFAULT_CONFIG.actor_hidden)
    parser.add_argument("--critic-hidden", type=int, default=DEFAULT_CONFIG.critic_hidden)
    parser.add_argument("--actor-lr", type=float, default=DEFAULT_CONFIG.actor_lr)
    parser.add_argument("--critic-lr", type=float, default=DEFAULT_CONFIG.critic_lr)
    parser.add_argument("--target-tau", type=float, default=DEFAULT_CONFIG.target_tau)
    parser.add_argument("--replay-capacity", type=int, default=DEFAULT_CONFIG.replay_capacity)
    parser.add_argument("--replay-batch", type=int, default=DEFAULT_CONFIG.replay_batch)
    parser.add_argument("--replay-warmup", type=int, default=DEFAULT_CONFIG.replay_warmup)
    parser.add_argument("--rl-updates-per-episode", type=int,
                        default=DEFAULT_CONFIG.rl_updates_per_episode,
                        help="Actor/critic replay minibatch updates after each full FL trajectory")
    parser.add_argument("--gradient-clip", type=float, default=DEFAULT_CONFIG.gradient_clip)
    parser.add_argument("--exploration-noise", type=float, default=DEFAULT_CONFIG.exploration_noise)
    parser.add_argument("--shapley-repeats", type=int, default=DEFAULT_CONFIG.shapley_repeats)
    parser.add_argument("--shapley-aux-weight", type=float, default=DEFAULT_CONFIG.shapley_aux_weight)
    parser.add_argument("--shapley-rho", type=float, default=DEFAULT_CONFIG.shapley_rho)
    parser.add_argument("--shapley-tau", type=float, default=DEFAULT_CONFIG.shapley_tau)
    parser.add_argument("--contribution-epsilon", type=float, default=DEFAULT_CONFIG.contribution_epsilon)
    parser.add_argument("--history-lambda", type=float, default=DEFAULT_CONFIG.history_lambda)
    parser.add_argument("--reliability-current-weight", type=float,
                        default=DEFAULT_CONFIG.reliability_current_weight)
    parser.add_argument("--keep-fraction", type=float, default=DEFAULT_CONFIG.keep_fraction)
    parser.add_argument("--fldefense", nargs="?", const=True, type=_parse_bool,
                        default=DEFAULT_CONFIG.fldefense,
                        help="Enable reliability-based client filtering before FL aggregation")
    parser.add_argument("--evaluation-seeds", type=int, nargs="+",
                        default=list(range(DEFAULT_CONFIG.evaluation_seed_start,
                                           DEFAULT_CONFIG.evaluation_seed_start + DEFAULT_CONFIG.evaluation_seed_count)))
    parser.add_argument("--baseline-only", action="store_true",
                        help="Run only the natural-distribution baseline and save it to the reusable cache")
    parser.add_argument("--baseline-run", default=DEFAULT_CONFIG.baseline_run,
                        help="Use a completed baseline-only runN; pass 'auto' for automatic cache matching")
    parser.add_argument("--baseline-cache-dir", type=Path,
                        default=BASE/"data"/"baseline_cache",
                        help="Persistent cache directory for baseline curves")
    parser.add_argument("--refresh-baseline", action="store_true",
                        help="Recompute the baseline even when a matching cache entry exists")
    args = parser.parse_args(argv)
    if args.baseline_run == "auto":
        args.baseline_run = None
    elif args.baseline_run is not None and not re.fullmatch(r"run[1-9]\d*", args.baseline_run):
        parser.error("--baseline-run must be a runN directory name or 'auto'")
    if args.refresh_baseline:
        args.baseline_run = None
    if args.eval_only:
        args.episodes = 0
    positive = (args.max_features, args.min_features, args.search_rounds, args.search_repeats,
                args.shortlist, args.confirm_repeats, args.final_repeats, args.rounds, args.budget,
                args.batch_size, args.hidden, args.threads, args.rollout_episodes, args.ppo_epochs,
                args.rl_updates_per_episode)
    if (min(positive) < 1 or (not args.eval_only and args.episodes < 1)
            or args.seed < 0 or args.min_features > args.max_features):
        parser.error("Counts must be positive, seed nonnegative, and min-features <= max-features")
    if args.final_seeds is not None and (min(args.final_seeds) < 0 or
                                         len(set(args.final_seeds)) != len(args.final_seeds)):
        parser.error("Final seeds must be distinct and nonnegative")
    if args.policy_checkpoint is not None and (args.mode != "sampling" or
                                               args.sampling_method != "rl"):
        parser.error("A policy checkpoint requires RL sampling mode")
    if args.eval_only and args.policy_checkpoint is None:
        parser.error("--eval-only requires --policy-checkpoint")
    if (args.baseline_only or args.refresh_baseline) and args.mode != "sampling":
        parser.error("Baseline cache options require --mode sampling")
    if args.baseline_only and args.policy_checkpoint is not None:
        parser.error("--baseline-only cannot be combined with --policy-checkpoint")
    if not 0 <= args.beta <= 1 or args.tolerance < 0 or min(args.quality_weight, args.local_lr, args.policy_lr,
                                                             args.critic_lr, args.target_tau, args.shapley_tau) <= 0:
        parser.error("Invalid loss/reward/learning-rate parameters")
    if not 0 <= args.byzantine <= DEFAULT_CONFIG.agents:
        parser.error("Byzantine count must be between 0 and 4")
    if len(set(args.evaluation_seeds)) != len(args.evaluation_seeds) or min(args.evaluation_seeds) < 0:
        parser.error("Evaluation seeds must be distinct and nonnegative")
    if not 0 < args.keep_fraction <= 1 or not 0 <= args.history_lambda < 1:
        parser.error("Invalid screening history or keep fraction")
    if args.mode == "search" and args.features:
        parser.error("--features is only used by --mode fl")
    if args.mode == "sampling":
        if args.policy_reward_baseline != "none" and args.sampling_method != "rl":
            parser.error("A policy reward baseline requires --sampling-method rl")
        if args.features:
            parser.error("Sampling uses all preprocessed features; --features is a legacy --mode fl option")
        numbers = (args.uniform_fraction, args.reward_alpha, args.reward_beta, args.reward_gamma,
                   args.reward_loss_weight,
                   args.drift_epsilon, args.target_epsilon, args.discount, args.local_lr, args.policy_lr)
        if not all(np.isfinite(x) for x in numbers):
            parser.error("Sampling parameters must be finite")
        if args.min_samples < 0 or args.local_epochs != 1:
            parser.error("Sampling requires nonnegative minima and exactly one local epoch/update")
        if not 0 < args.uniform_fraction <= 1:
            parser.error("Uniform fraction must be in (0,1]")
        if args.sampling_budget_fraction is not None:
            parser.error("Sampling budget fractions are obsolete; batch-size is the fixed per-client budget")
        if args.sampling_cap_fraction is not None:
            parser.error("Sampling caps are obsolete; RL changes category probabilities only")
        if not np.isfinite(args.sampling_cap_action_power) or args.sampling_cap_action_power <= 0:
            parser.error("Sampling cap action power must be positive and finite")
        if args.sampling_cap_fraction is None and args.sampling_cap_action_power != 1:
            parser.error("Sampling cap action power requires a sampling cap")
        if min(args.reward_alpha, args.reward_beta, args.reward_gamma, args.reward_loss_weight) < 0 or args.reward_alpha == 0:
            parser.error("Reward alpha must be positive and penalties nonnegative")
        if min(args.drift_epsilon, args.target_epsilon) <= 0 or not 0 <= args.discount <= 1:
            parser.error("Positive epsilons and discount in [0,1] are required")
    return args


class Experiment:
    """Every actual FL run is logged once, including search and confirmation costs."""
    def __init__(self, data, config, aggregator, log):
        self.data, self.config, self.log = data, config, log
        self.aggregator = aggregator
        self.runs = []

    def train(self, features, phase, seed, rounds, search_episode=None):
        run_id = len(self.runs)+1
        metadata = {"fl_run": run_id, "phase": phase, "seed": seed, "search_episode": search_episode}
        def record(info):
            self.log.write(json.dumps({**metadata, **info}, allow_nan=False)+"\n")
        model, report = train_fl(self.data, features, replace(self.config, rounds=rounds), seed,
                                 self.aggregator, record)
        report.update(metadata)
        self.runs.append(report)
        self.log.flush()
        return model, report

    def evaluate(self, features, phase, seeds, rounds, search_episode=None):
        reports = [self.train(features, phase, seed, rounds, search_episode)[1] for seed in seeds]
        errors = [r["validation"]["objective"] for r in reports]
        return {"features": list(features), "feature_count": len(features),
                "objective": float(np.mean(errors)), "objective_std": float(np.std(errors)),
                "fl_run_ids": [r["fl_run"] for r in reports]}


def search(args, data, experiment, output):
    all_features = list(range(len(data.features)))
    candidates = data.searchable_features()
    if len(candidates) < args.min_features:
        raise ValueError("Too few nonconstant training features for requested minimum")
    seeds = [args.seed+1000+i for i in range(args.search_repeats)]
    reference = experiment.evaluate(all_features, "search_reference", seeds, args.search_rounds)
    print(f"Reference validation J={reference['objective']:.6f}; searchable features={len(candidates)}", flush=True)
    cache = {}
    current_episode = None

    def evaluate(features):
        key = tuple(sorted(features))
        hit = key in cache
        if not hit:
            cache[key] = experiment.evaluate(list(key), "search", seeds, args.search_rounds, current_episode)
            cache[key]["source"] = "rl_search"
        return {**cache[key], "cache_hit": hit}

    # Removing constants alone is an explicit simple baseline, not credited to RL.
    if len(candidates) < len(all_features):
        evaluate(candidates)
        cache[tuple(candidates)]["source"] = "constant_filter"
    env = FeatureSearchEnv(candidates, len(all_features), evaluate, reference["objective"],
                           args.max_features, args.min_features, args.tolerance, args.quality_weight)
    policy = ActorCritic(env.observation_size, len(candidates)+1)
    trainer = PPO(policy, args.policy_lr, args.ppo_epochs)
    history, rollouts, updates = [], [], []
    with (output/"search_history.jsonl").open("w", encoding="utf-8") as log:
        for current_episode in range(1, args.episodes+1):
            observation, trajectory, chosen_actions = env.reset(), [], []
            done = False
            while not done:
                mask = env.action_mask
                action, log_probability, value = policy.act(observation, mask)
                next_observation, reward, done, score = env.step(int(action))
                trajectory.append((observation, mask, action, log_probability, value, reward))
                chosen_actions.append(int(action))
                observation = next_observation
            row = {"episode": current_episode, "actions": chosen_actions, **score}
            history.append(row)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            rollouts.append(trajectory)
            if len(rollouts) == args.rollout_episodes or current_episode == args.episodes:
                updates.append({"episode": current_episode, **trainer.update(rollouts)})
                rollouts = []
            print(f"search {current_episode}/{args.episodes}: features={score['feature_count']}, "
                  f"J={score['objective']:.6f}, reward={reward:.4f}", flush=True)
    torch.save({"policy": policy.state_dict(), "candidate_indices": candidates,
                "candidate_names": [data.features[i] for i in candidates],
                "observation_size": env.observation_size, "stop_action": env.stop,
                "max_features": env.maximum}, output/"policy.pt")
    dump(output/"ppo_updates.json", updates)
    dump(output/"candidate_scores.json", {"reference": reference, "candidates": list(cache.values())})

    # Short proxy training can mis-rank subsets. Recheck a bounded shortlist with
    # the FINAL FL budget and new, matched seeds before fixing the feature set.
    limit = reference["objective"] * (1+args.tolerance)
    ranked = sorted(cache.values(), key=lambda c: (
        c["objective"] > limit, len(c["features"]) if c["objective"] <= limit else c["objective"], c["objective"]))
    confirm_seeds = [args.seed+100000+i for i in range(args.confirm_repeats)]
    baseline = experiment.evaluate(all_features, "confirm_reference", confirm_seeds, args.rounds)
    baseline["source"] = "all_features_fallback"
    checked = [baseline]
    for candidate in ranked[:args.shortlist]:
        score = experiment.evaluate(candidate["features"], "confirm", confirm_seeds, args.rounds)
        score["source"] = candidate["source"]
        checked.append(score)
    winner = choose_smallest(checked, baseline["objective"], args.tolerance)
    dump(output/"confirmation.json", {"reference_objective": baseline["objective"],
                                      "allowed_objective": baseline["objective"]*(1+args.tolerance),
                                      "candidates": checked, "winner": winner})
    print(f"Fixed subset: {len(winner['features'])}/{len(all_features)} features ({winner['source']})", flush=True)
    return winner["features"], {"source": winner["source"], "confirmation_objective": winner["objective"],
                               "reference_objective": baseline["objective"], "relative_tolerance": args.tolerance,
                               "searchable_features": len(candidates), "max_rl_features": env.maximum}, history


def load_features(path, data):
    document = json.loads(path.read_text(encoding="utf-8"))
    names = document["selected_features"]
    if not names or len(set(names)) != len(names) or any(n not in data.features for n in names):
        raise ValueError("Invalid selected feature names")
    # Check the full feature order/transform as well, when supplied by our runner.
    fingerprint = hashlib.sha256((data.folder/"preprocessing.json").read_bytes()).hexdigest()
    if document.get("preprocessing_sha256", fingerprint) != fingerprint:
        raise ValueError("Selected-feature file belongs to different preprocessing")
    return sorted(data.features.index(n) for n in names)


def run(args):
    if args.mode == "sampling":
        from sampling_runner import run_sampling
        return run_sampling(args)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = DataBundle(args.data_dir, args.partition)
    config = FLConfig(args.rounds, args.budget, args.batch_size, args.local_lr, args.hidden, args.beta)
    aggregator = Aggregator(args.aggregation)
    # Fail before expensive search when the requested aggregator is undefined.
    aggregator([torch.zeros(1) for _ in data.clients])
    output = create_run_directory(args.output_dir)
    fingerprint = hashlib.sha256((data.folder/"preprocessing.json").read_bytes()).hexdigest()
    dump(output/"config.json", {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                               "fl": asdict(config), "preprocessing_sha256": fingerprint,
                               "torch_version": str(torch.__version__)})
    dump(output/"preprocessing.json", data.schema)
    print(f"Results: {output.resolve()}", flush=True)
    start = perf_counter()
    with (output/"rounds.jsonl").open("w", encoding="utf-8") as log:
        experiment = Experiment(data, config, aggregator, log)
        history = []
        if args.mode == "search":
            features, selection, history = search(args, data, experiment, output)
        else:
            features = load_features(args.features, data) if args.features else list(range(len(data.features)))
            selection = {"source": "provided_subset" if args.features else "all_features"}
        # Freeze the selected names BEFORE any final training or test access.
        dump(output/"selected_features.json", {"selected_features": [data.features[i] for i in features],
                                               "indices": features, "count": len(features),
                                               "original_count": len(data.features),
                                               "preprocessing_sha256": fingerprint, **selection})
        for repeat in range(args.final_repeats):
            model, report = experiment.train(features, "final", args.seed+1000000+repeat, args.rounds)
            if args.evaluate_test:
                report["test"] = metrics(model, data.test(), config.beta, features)
            torch.save({"model": model.state_dict(), "hidden": config.hidden,
                        "selected_features": [data.features[i] for i in features],
                        "indices": features, "preprocessing": data.schema}, output/f"predictor_{repeat}.pt")
            print(f"final {repeat+1}: val_MAE={report['validation']['mae']:.6f}", flush=True)
    dump(output/"fl_runs.json", experiment.runs)
    report = {"mode": args.mode, "selection": selection, "selected_feature_count": len(features),
              "search_episodes": len(history), "actual_fl_runs": len(experiment.runs),
              "total_training_samples": sum(r["samples"] for r in experiment.runs),
              "training_evaluation_seconds": perf_counter()-start,
              "test_used": args.evaluate_test,
              "final_runs": [r for r in experiment.runs if r["phase"] == "final"],
              "note": "Search/confirmation use validation only. Final predictors are initialized from scratch."}
    dump(output/"summary.json", report)
    plot_start = perf_counter()
    save_plots(output)
    report.update(plot_seconds=perf_counter()-plot_start, total_seconds=perf_counter()-start)
    dump(output/"summary.json", report)
    print(f"Saved: {output.resolve()}")
    return output


if __name__ == "__main__":
    run(arguments())
