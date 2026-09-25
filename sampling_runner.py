"""Run shared-actor Shapley FL, ten-seed baselines and paired evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboardX import SummaryWriter

from aggregator import Aggregator
from config import DEFAULT_CONFIG
from dataset import DataBundle
from models import metrics
from results import create_run_directory, dump, save_baseline_loss, save_evaluation_comparison
from sampling import SamplingEnv
from sampling_policy import SamplingActorCritic, SamplingTrainer

POLICY_SNAPSHOT_INTERVAL_EPISODES = DEFAULT_CONFIG.policy_snapshot_interval_episodes


class _ThreadSummaryWriter:
    """Permission-safe TensorBoard writer for Windows environments blocking multiprocessing."""

    def __init__(self, logdir):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self._Event = Event
        self._Summary = Summary
        self._writer = EventFileWriter(str(logdir))

    def add_scalar(self, tag, scalar_value, global_step):
        summary = self._Summary(value=[self._Summary.Value(
            tag=str(tag), simple_value=float(scalar_value))])
        self._writer.add_event(self._Event(wall_time=time.time(), step=int(global_step), summary=summary))

    def close(self):
        self._writer.close()


def _make_summary_writer(logdir):
    try:
        return SummaryWriter(str(logdir))
    except (PermissionError, OSError):
        return _ThreadSummaryWriter(logdir)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _data_manifest(data, partition):
    paths = [data.folder / name for name in
             ("train.csv", "val.csv", "preprocessing.json", "split_report.json")]
    paths += sorted((data.folder / "clients" / partition).glob("client_*.csv"))
    return {str(path.relative_to(data.folder)): fingerprint(path)
            for path in paths if path.exists()}


def _baseline_cache_descriptor(data, args):
    source_dir = Path(__file__).resolve().parent
    # Automatic matching fingerprints sampling.py, including Shapley edits.
    # An explicitly selected baseline_run may bypass that one hash after the
    # remaining data, code and protocol checks pass.
    code_files = ("sampling.py", "models.py", "dataset.py", "aggregator.py")
    return {
        "cache_version": 1,
        "data_sha256": _data_manifest(data, args.partition),
        "code_sha256": {name: fingerprint(source_dir / name) for name in code_files},
        "torch_version": str(torch.__version__),
        "partition": args.partition,
        "target_column": data.target_column,
        "rounds": args.rounds,
        "batch_size": args.batch_size,
        "min_samples": args.min_samples,
        "local_lr": args.local_lr,
        "hidden": args.hidden,
        "reward_alpha": args.reward_alpha,
        "reward_beta": args.reward_beta,
        "drift_epsilon": args.drift_epsilon,
        "target_epsilon": args.target_epsilon,
        "aggregation": args.aggregation,
        "byzantine": args.byzantine,
        "byzantine_forced_action": list(DEFAULT_CONFIG.byzantine_forced_action),
        "evaluation_seeds": list(args.evaluation_seeds),
    }


def _baseline_cache_paths(args, descriptor):
    serialized = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    cache_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    cache_dir = args.baseline_cache_dir / cache_key
    return cache_key, cache_dir / "baseline_curves.csv", cache_dir / "baseline_config.json"


def _load_baseline_cache(curves_path, metadata_path, cache_key, descriptor):
    def read_matching(candidate_csv, candidate_json, exact):
        if not candidate_csv.is_file() or not candidate_json.is_file():
            return None
        try:
            metadata = json.loads(candidate_json.read_text(encoding="utf-8"))
            cached_descriptor = metadata.get("descriptor", {})
            if exact:
                matches = (metadata.get("cache_key") == cache_key and
                           cached_descriptor == descriptor)
            else:
                # Migrate entries made by the first cache format, which also
                # fingerprinted runner/config files unrelated to baseline output.
                current = dict(descriptor)
                previous = dict(cached_descriptor)
                current_codes = current.get("code_sha256", {})
                previous_codes = previous.get("code_sha256", {})
                previous["code_sha256"] = {
                    name: previous_codes.get(name) for name in current_codes
                }
                matches = previous == current
            if not matches:
                return None
            curves = pd.read_csv(candidate_csv)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None
        expected_rows = len(descriptor["evaluation_seeds"]) * descriptor["rounds"]
        if len(curves) != expected_rows or set(curves["phase"]) != {"baseline"}:
            return None
        if sorted(curves["seed"].unique().tolist()) != sorted(descriptor["evaluation_seeds"]):
            return None
        return curves.to_dict("records")

    cached = read_matching(curves_path, metadata_path, exact=True)
    if cached is not None:
        return cached
    cache_root = curves_path.parent.parent
    if cache_root.is_dir():
        for old_metadata in cache_root.glob("*/baseline_config.json"):
            old_curves = old_metadata.with_name("baseline_curves.csv")
            cached = read_matching(old_curves, old_metadata, exact=False)
            if cached is not None:
                return cached
    return None


def _load_configured_baseline_run(args, descriptor):
    """Reuse an explicit baseline-only run after checking its data and protocol."""
    run_dir = (args.output_dir / args.baseline_run).resolve()
    if run_dir.parent != args.output_dir.resolve():
        raise ValueError("Configured baseline run must be directly inside output_dir")
    curves_path = run_dir / "baseline_curves.csv"
    config_path = run_dir / "baseline_run_config.json"
    summary_path = run_dir / "summary.json"
    if not all(path.is_file() for path in (curves_path, config_path, summary_path)):
        raise FileNotFoundError(f"{args.baseline_run} is not a complete baseline-only run")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or summary.get("phase") != "baseline_only":
        raise ValueError(f"{args.baseline_run} is not a completed baseline-only run")
    saved = metadata.get("descriptor", {})
    mismatches = [key for key, value in descriptor.items()
                  if key != "code_sha256" and saved.get(key) != value]
    # Explicit selection permits Shapley-only edits in sampling.py. All other
    # source hashes, data hashes and baseline-relevant parameters must match.
    saved_code = saved.get("code_sha256", {})
    mismatches += [name for name, value in descriptor["code_sha256"].items()
                   if name != "sampling.py" and saved_code.get(name) != value]
    if mismatches:
        raise ValueError(f"{args.baseline_run} does not match the current baseline: {mismatches}")
    curves = pd.read_csv(curves_path)
    required = {"phase", "seed", "round", "reward", "rmse", "rmse_before",
                "mse", "mae", "training_mse"}
    if not required.issubset(curves.columns):
        raise ValueError(f"{args.baseline_run} is missing baseline curve columns")
    expected = {(seed, round_number) for seed in args.evaluation_seeds
                for round_number in range(1, args.rounds + 1)}
    observed = set(zip(curves["seed"], curves["round"]))
    measures = curves[["reward", "rmse", "rmse_before", "mse", "mae", "training_mse"]]
    if (len(curves) != len(expected) or observed != expected
            or set(curves["phase"]) != {"baseline"}
            or not np.isfinite(measures.to_numpy(dtype=np.float64)).all()):
        raise ValueError(f"{args.baseline_run} contains incomplete baseline curves")
    return curves.to_dict("records"), metadata, curves_path


def _save_baseline_cache(curves_path, metadata_path, cache_key, descriptor, records):
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(curves_path, index=False)
    dump(metadata_path, {"cache_key": cache_key, "descriptor": descriptor})


def _save_baseline_mean_std(path, records):
    curves = pd.DataFrame(records)
    summary = (curves.groupby("round", as_index=False)
               .agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                    mse_mean=("mse", "mean"), mse_std=("mse", "std"),
                    mae_mean=("mae", "mean"), mae_std=("mae", "std")))
    for column in summary.columns:
        if column.endswith("_std"):
            summary[column] = summary[column].fillna(0.0)
    summary.to_csv(path, index=False)


def _run_baseline_seeds(data, args, log=None):
    records = []
    for repeat, seed in enumerate(args.evaluation_seeds, start=1):
        metadata = {"phase": "baseline", "episode": 0, "repeat": repeat,
                    "method": "natural_distribution"}
        _, rows, _ = _run_episode(None, None, data, args, log, metadata, seed, training=False,
                                  use_screening=False, compute_shapley=False)
        records.extend(rows)
        print(f"[baseline] seed={seed} ({repeat}/{len(args.evaluation_seeds)}) "
              f"rounds={args.rounds} final_val_rmse={rows[-1]['rmse']:.6f}", flush=True)
    return records


def _category_contribution_values(shapley, baseline_loss, history_before, args):
    """Keep category contributions separate; the client loss sets their common scale."""
    contribution = np.asarray(shapley, dtype=np.float64)
    baseline_loss = np.asarray(baseline_loss, dtype=np.float64)
    history_before = np.asarray(history_before, dtype=np.float64)
    if (contribution.ndim != 2 or baseline_loss.shape != contribution.shape[:1]
            or history_before.shape != contribution.shape
            or not np.isfinite(contribution).all()
            or not np.isfinite(baseline_loss).all()
            or (baseline_loss < 0).any()):
        raise ValueError("Invalid category contribution inputs")
    normalized = contribution / (baseline_loss[:, None] + args.contribution_epsilon)
    reliability = (args.reliability_current_weight * normalized
                   + (1.0 - args.reliability_current_weight) * history_before)
    history_after = (args.history_lambda * history_before
                     + (1.0 - args.history_lambda) * normalized)
    return {"contribution": contribution, "normalized_contribution": normalized,
            "history_before": history_before, "history_after": history_after,
            "reliability": reliability}


class SamplingLog:
    """Write scalar rounds, client/category records, Shapley and TensorBoard."""

    def __init__(self, output, args):
        self.output = Path(output)
        self.args = args
        self.handles, self.writers = {}, {}
        self.total_samples = self.total_presentations = 0
        self.episode_totals = None
        self.training_category_history = None
        self.evaluation_category_history = {}
        self.evaluation_last_round = {}
        self.evaluation_categories = {}
        # (self.output / "sample_ids").mkdir()
        if not args.eval_only:
            (self.output / "checkpoints").mkdir()
        self.tensorboard = _make_summary_writer(self.output / "tensorboard")

    def _csv(self, name, row):
        encoded = {key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                   if isinstance(value, (dict, list)) else value for key, value in row.items()}
        if name not in self.writers:
            handle = (self.output / name).open("w", newline="", encoding="utf-8-sig")
            self.handles[name] = handle
            self.writers[name] = csv.DictWriter(handle, fieldnames=list(encoded))
            self.writers[name].writeheader()
        self.writers[name].writerow(encoded)
        self.handles[name].flush()

    def record(self, metadata, info, replay_size, seed=None):
        self.total_samples += info["samples"]
        self.total_presentations += info["presentations"]
        step = int(info["round"])
        scalar = {
            **metadata, "round": step, "t": info["t"],
            "reward": info["reward"], "r_perf": info["r_perf"], "r_drift": info["r_drift"],
            "weighted_perf": info["weighted_perf"], "weighted_drift": info["weighted_drift"],
            "rmse_before": info["rmse_before"], "rmse_after": info["rmse_after"],
            "samples": info["samples"], "presentations": info["presentations"],
            "kept_count": len(info["kept_clients"]),
            "fldefense": info["fldefense"],
            "byzantine_count": len(info["byzantine_clients"]),
            "round_seconds": info["round_seconds"],
            "replay_size": replay_size,
        }
        for name, report in (("training", info["training"]), ("validation", info["validation"])):
            for key in ("mse", "mae", "rmse", "macro_mae", "worst_group_mae", "objective"):
                scalar[f"{name}_{key}"] = report.get(key)
        self._csv("round_metrics.csv", scalar)
        self._csv("screening.csv", {
            **metadata, "round": step, "kept_clients": info["kept_clients"],
            "fldefense": info["fldefense"],
            "aggregation_weights": info["aggregation_weights"],
            "history_before": info["history_before"], "history_after": info["history_after"],
            "reliability": info["reliability"],
        })
        for client in info["clients"]:
            identity = {**metadata, "round": step, "t": info["t"], "client": client["client"]}
            # stem = "{phase}_e{episode}_r{repeat}_t{round}_k{client}".format(**identity)
            # sample_path = "sample_ids/" + stem + ".json"
            # dump(self.output / sample_path, {**identity, "sampling_seed": client["sampling_seed"],
            #                                   "sample_ids": client["sample_ids"]})
            self._csv("client_metrics.csv", {**identity,
                **{key: value for key, value in client.items() if key not in ("state", "next_state", "sample_ids")}})
            # Do not record sample_ids_file while the JSON export is disabled.
            self._csv("transitions.csv", {**identity, "state": client["state"],
                "next_state": client["next_state"], "action": client["action"],
                "actor_delta": client["actor_delta"], "reward": info["reward"],
                "shapley": info["shapley"][client["client"]], "selected": client["selected"]})
            for category in range(len(client["action"])):
                self._csv("shapley.csv", {**identity, "category": category,
                    "shapley": info["shapley"][client["client"]][category],
                    "contribution": info["contribution"][client["client"]],
                    "normalized_contribution": info["normalized_contribution"][client["client"]],
                    "reliability": info["reliability"][client["client"]]})
        for category in info["categories"]:
            self._csv("category_sampling.csv", {**metadata, "round": step, **category})

        phase = metadata["phase"]
        if phase not in ("policy_train", "rl_eval"):
            return
        actions = np.asarray([client["action"] for client in info["clients"]], dtype=np.float64)
        shapley = np.asarray(info["shapley"], dtype=np.float64)
        baseline_loss = np.asarray(
            [client["baseline_validation_loss"] for client in info["clients"]], dtype=np.float64)
        if phase == "rl_eval":
            if seed is None or step != self.evaluation_last_round.get(seed, 0) + 1:
                raise ValueError("Evaluation category history must advance within each seed")
            history = self.evaluation_category_history.setdefault(seed, np.zeros_like(shapley))
            values = _category_contribution_values(shapley, baseline_loss, history, self.args)
            for client in range(shapley.shape[0]):
                for category in range(shapley.shape[1]):
                    self._csv("evaluation_category_contributions.csv", {
                        "phase": phase, "seed": seed, "repeat": metadata["repeat"],
                        "round": step, "client": client, "category": category,
                        "shapley": float(shapley[client, category]),
                        "baseline_validation_loss": float(baseline_loss[client]),
                        **{key: float(value[client, category]) for key, value in values.items()},
                    })
            self.evaluation_categories.setdefault(step, []).append(
                {"action": actions.copy(), "shapley": shapley.copy(),
                 **{key: value.copy() for key, value in values.items()}})
            self.evaluation_category_history[seed] = values["history_after"].copy()
            self.evaluation_last_round[seed] = step
            return
        episode = int(metadata["episode"])
        if self.episode_totals is None:
            self.episode_totals = {
                "episode": episode, "steps": 0,
                "action_sum": np.zeros_like(actions),
                "shapley_sum": np.zeros_like(shapley),
                "baseline_loss_sum": np.zeros(shapley.shape[0], dtype=np.float64),
                "reward_total_sum": 0.0,
                "reward_performance_sum": 0.0,
                "reward_drift_penalty_sum": 0.0,
            }
        totals = self.episode_totals
        if (totals["episode"] != episode or actions.shape != totals["action_sum"].shape
                or shapley.shape != totals["shapley_sum"].shape):
            raise ValueError("Episode TensorBoard accumulator is inconsistent")
        totals["steps"] += 1
        totals["action_sum"] += actions
        totals["shapley_sum"] += shapley
        totals["baseline_loss_sum"] += baseline_loss
        totals["reward_total_sum"] += float(info["reward"])
        totals["reward_performance_sum"] += float(info["weighted_perf"])
        totals["reward_drift_penalty_sum"] += float(info["weighted_drift"])

    def record_episode_summary(self, metadata, records, updates):
        """Write one TensorBoard point per episode; keep round detail in CSV."""
        if metadata["phase"] != "policy_train" or not records:
            return
        episode = int(metadata["episode"])
        totals = self.episode_totals
        if totals is None or totals["episode"] != episode or totals["steps"] != len(records):
            raise ValueError("Missing or incomplete episode TensorBoard totals")

        def mean_available(key):
            values = [float(row[key]) for row in records if row[key] is not None]
            return float(np.mean(values)) if values else None

        def mean_update(key):
            values = [float(row[key]) for row in updates if row[key] is not None]
            return float(np.mean(values)) if values else None

        final = records[-1]
        summary = {
            **metadata,
            "rounds": len(records),
            "reward_sum": float(sum(row["reward"] for row in records)),
            "reward_mean": mean_available("reward"),
            "reward_performance_sum": totals["reward_performance_sum"],
            "reward_drift_penalty_sum": totals["reward_drift_penalty_sum"],
            "training_mse_final": final["training_mse"],
            "training_mse_mean": mean_available("training_mse"),
            "validation_rmse_initial": records[0]["rmse_before"],
            "validation_rmse_final": final["rmse"],
            "validation_rmse_best": float(min(row["rmse"] for row in records)),
            "validation_mse_final": final["mse"],
            "actor_loss_mean": mean_update("actor_loss"),
            "critic_loss_mean": mean_update("critic_loss"),
            "shapley_loss_mean": mean_update("shapley_loss"),
            "q_mean": mean_update("q_mean"),
            "optimizer_updates": len(updates),
        }
        self._csv("episode_metrics.csv", summary)
        self.tensorboard.add_scalar("training_reward/total", totals["reward_total_sum"], episode)
        self.tensorboard.add_scalar("training_reward/performance", totals["reward_performance_sum"], episode)
        self.tensorboard.add_scalar("training_reward/drift_penalty", totals["reward_drift_penalty_sum"], episode)
        action_mean = totals["action_sum"] / totals["steps"]
        shapley_mean = totals["shapley_sum"] / totals["steps"]
        baseline_loss_mean = totals["baseline_loss_sum"] / totals["steps"]
        if self.training_category_history is None:
            self.training_category_history = np.zeros_like(shapley_mean)
        values = _category_contribution_values(
            shapley_mean, baseline_loss_mean, self.training_category_history, self.args)
        for client in range(action_mean.shape[0]):
            for category in range(action_mean.shape[1]):
                self.tensorboard.add_scalar(
                    f"training_client_{client}/action/category_{category}",
                    action_mean[client, category], episode)
                self.tensorboard.add_scalar(
                    f"training_client_{client}/shapley/category_{category}",
                    shapley_mean[client, category], episode)
                self._csv("training_episode_category_contributions.csv", {
                    "phase": metadata["phase"], "episode": episode,
                    "client": client, "category": category,
                    "phi_mean": float(shapley_mean[client, category]),
                    "baseline_validation_loss_mean": float(baseline_loss_mean[client]),
                    **{key: float(value[client, category]) for key, value in values.items()},
                        })
                for key, value in values.items():
                    self.tensorboard.add_scalar(
                        f"training_client_{client}/{key}/category_{category}",
                        value[client, category], episode)
        self.training_category_history = values["history_after"].copy()
        for key, value in summary.items():
            if (value is None or key in ("episode", "rounds", "repeat", "method", "phase")
                    or key.startswith("reward_")):
                continue
            if (key.startswith("training_mse_") or key.startswith("validation_")
                    or key.endswith("_loss_mean")):
                tag = f"training_loss/{key}"
            else:
                tag = f"training_optimization/{key}"
            self.tensorboard.add_scalar(tag, value, episode)
        self.episode_totals = None

    def record_optimizer_update(self, metadata, update_index, stats):
        self._csv("episode_updates.csv", {**metadata, "update": update_index, **stats})

    def log_evaluation_summary(self, summary_path):
        """Log seed-aggregated loss curves in separate, collision-free namespaces."""
        summary = pd.read_csv(summary_path)
        for phase, group in (("baseline", "eval_baseline"), ("rl_eval", "eval_rl")):
            rows = summary.loc[summary.phase.eq(phase)].sort_values("round")
            for row in rows.itertuples(index=False):
                global_step = int(row.round)
                for metric in ("rmse", "mse", "mae"):
                    self.tensorboard.add_scalar(
                        f"{group}_loss/{metric}_mean",
                        getattr(row, f"{metric}_mean"), global_step)
                    self.tensorboard.add_scalar(
                        f"{group}_loss/{metric}_std",
                        getattr(row, f"{metric}_std"), global_step)

    def log_evaluation_categories(self, data, args):
        """Log per-round category statistics over the paired evaluation seeds."""
        baseline_action = np.asarray([
            np.bincount(client.groups.numpy(), minlength=data.clusters) / len(client.groups)
            for client in data.clients
        ], dtype=np.float64)
        for client in args.byzantine_clients:
            baseline_action[client] = args.byzantine_forced_action
        seed_count = len(args.evaluation_seeds)
        for step in range(1, args.rounds + 1):
            observations = self.evaluation_categories.get(step, [])
            if len(observations) != seed_count:
                raise ValueError(f"Expected {seed_count} RL evaluation category records at round {step}")
            rl_action = np.stack([row["action"] for row in observations])
            rl_shapley = np.stack([row["shapley"] for row in observations])
            if rl_action.shape[1:] != baseline_action.shape or rl_shapley.shape != rl_action.shape:
                raise ValueError("Evaluation category array shape is inconsistent")
            statistics = [
                ("baseline", "eval_baseline", "action", baseline_action, np.zeros_like(baseline_action)),
                ("rl_eval", "eval_rl", "action", rl_action.mean(axis=0),
                 rl_action.std(axis=0, ddof=1) if seed_count > 1 else np.zeros_like(baseline_action)),
                ("rl_eval", "eval_rl", "shapley", rl_shapley.mean(axis=0),
                 rl_shapley.std(axis=0, ddof=1) if seed_count > 1 else np.zeros_like(baseline_action)),
            ]
            for metric in ("contribution", "normalized_contribution", "history_before",
                           "history_after", "reliability"):
                values = np.stack([row[metric] for row in observations])
                statistics.append((
                    "rl_eval", "eval_rl", metric, values.mean(axis=0),
                    values.std(axis=0, ddof=1) if seed_count > 1
                    else np.zeros_like(baseline_action)))
            for phase, group, metric, means, stds in statistics:
                for client in range(means.shape[0]):
                    for category in range(means.shape[1]):
                        stem = f"{group}_client_{client}/{metric}/category_{category}"
                        self.tensorboard.add_scalar(f"{stem}_mean", means[client, category], step)
                        self.tensorboard.add_scalar(f"{stem}_std", stds[client, category], step)
                        self._csv("evaluation_category_mean_std.csv", {
                            "phase": phase, "round": step, "client": client,
                            "category": category, "metric": metric,
                            "mean": float(means[client, category]),
                            "std": float(stds[client, category]),
                        })

        self._plot_evaluation_category_metrics(summary_path=self.output / "evaluation_category_mean_std.csv",
                                               categories=data.clusters)

    def _plot_evaluation_category_metrics(self, summary_path, categories):
        summary = pd.read_csv(summary_path)
        colors = ("#2563eb", "#16a34a", "#d97706", "#a21caf")
        names = {"shapley": "Shapley", "contribution": "Contribution",
                 "history_after": "History after update", "reliability": "Reliability"}
        for metric, title in names.items():
            fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
            for client, ax in enumerate(axes.flat):
                for category in range(categories):
                    rows = summary.loc[(summary.phase == "rl_eval")
                                       & (summary.metric == metric)
                                       & (summary.client == client)
                                       & (summary.category == category)].sort_values("round")
                    if len(rows) != self.args.rounds:
                        raise ValueError(f"Incomplete {metric} evaluation curve")
                    x = rows["round"].to_numpy()
                    mean = rows["mean"].to_numpy()
                    std = rows["std"].to_numpy()
                    ax.plot(x, mean, color=colors[category], label=f"Category {category}", linewidth=1.7)
                    ax.fill_between(x, mean - std, mean + std, color=colors[category], alpha=.12)
                ax.set(title=f"Client {client}", xlabel="FL round", ylabel="Value")
                ax.grid(alpha=.2)
            fig.suptitle(f"Evaluation {title}: mean ± std across seeds", fontsize=15)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=4,
                       frameon=False)
            fig.tight_layout(rect=(0, 0, 1, .88))
            fig.savefig(self.output / f"eval_{metric}_categories.png", dpi=180)
            plt.close(fig)

    def close(self):
        self.tensorboard.close()
        seen = set()
        for handle in self.handles.values():
            if id(handle) not in seen:
                handle.close()
                seen.add(id(handle))


def _make_policy(data, args):
    state_size = 4 * data.clusters + 2
    return SamplingActorCritic(
        agents=len(data.clients), state_size=state_size, categories=data.clusters,
        actor_hidden=args.actor_hidden, critic_hidden=args.critic_hidden,
        target_tau=args.target_tau, forced_action=args.byzantine_forced_action)


def _save_policy(output, policy, data, args, metadata, filename="policy.pt"):
    torch.save({"actor": policy.actor.state_dict(), "critic": policy.critic.state_dict(),
                "target_actor": policy.target_actor.state_dict(),
                "target_critic": policy.target_critic.state_dict(),
                "features": data.features, "preprocessing": data.schema,
                "metadata": metadata}, output / filename)


def _run_episode(policy, trainer, data, args, log, metadata, seed, training,
                 use_screening, compute_shapley):
    env = SamplingEnv(data, args, seed,
                      use_screening=use_screening, compute_shapley=compute_shapley)
    records = []
    for _ in range(args.rounds):
        states = env.state
        if policy is None:
            actions = env.q_tensor.clone()
            for client in env.byzantine:
                actions[client] = torch.tensor(args.byzantine_forced_action)
            deltas = torch.zeros_like(actions)
        else:
            actions, deltas = policy.act(
                states, env.q_tensor, env.byzantine,
                deterministic=not training, noise_scale=args.exploration_noise if training else 0.0)
        next_state, reward, done, info = env.step(actions.numpy(), deltas.numpy())
        if trainer is not None:
            trainer.observe(states, actions, reward, next_state, done, info["shapley"])
        if log is not None:
            log.record(metadata, info, len(trainer.replay) if trainer is not None else 0,
                       seed=seed)
        if training:
            action_text = "\n".join(
                f"  c{client}=[" + ", ".join(f"{value:.2f}" for value in actions[client].tolist()) + "]"
                for client in range(len(info["clients"])))
            print(
                f"[RL train] episode={metadata['episode']}/{args.episodes} "
                f"step={info['round']}/{args.rounds} reward={reward:+.6f} "
                f"train_mse={info['training']['mse']:.6f} "
                f"val_rmse={info['rmse_before']:.6f}->{info['rmse_after']:.6f} "
                f"kept={info['kept_clients']} seconds={info['round_seconds']:.2f} "
                f"sampling:\n{action_text}", flush=True)
        records.append({"phase": metadata["phase"], "episode": metadata["episode"],
                        "repeat": metadata["repeat"], "seed": seed, "round": info["round"],
                        "reward": info["reward"], "rmse": info["rmse_after"],
                        "rmse_before": info["rmse_before"],
                        "mse": info["validation"]["mse"], "mae": info["validation"]["mae"],
                        "training_mse": info["training"]["mse"]})

    # Keep the actor fixed throughout this FL trajectory. Only after its last
    # transition is collected do the replay-based actor/critic updates run.
    updates = []
    if trainer is not None and len(trainer.replay) >= trainer.warmup:
        for update_index in range(1, args.rl_updates_per_episode + 1):
            stats = trainer.update()
            updates.append(stats)
            if log is not None:
                log.record_optimizer_update(metadata, update_index, stats)
    if training:
        actor_mean = np.mean([row["actor_loss"] for row in updates]) if updates else None
        critic_mean = np.mean([row["critic_loss"] for row in updates]) if updates else None
        print(f"[RL update] episode={metadata['episode']}/{args.episodes} "
              f"updates={len(updates)} replay_size={len(trainer.replay) if trainer is not None else 0} "
              f"actor_loss_mean={actor_mean if actor_mean is not None else 'n/a'} "
              f"critic_loss_mean={critic_mean if critic_mean is not None else 'n/a'}", flush=True)
    return env, records, updates


def run_sampling(args):
    start = perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = DataBundle(args.data_dir, args.partition)
    if len(data.clients) != DEFAULT_CONFIG.agents or data.clusters != DEFAULT_CONFIG.categories:
        raise ValueError("The configured experiment requires four agents and four categories")
    args.byzantine_clients = tuple(range(args.byzantine))
    args.byzantine_forced_action = DEFAULT_CONFIG.byzantine_forced_action
    aggregator = Aggregator(args.aggregation)
    aggregator([torch.zeros(1) for _ in data.clients])
    baseline_descriptor = _baseline_cache_descriptor(data, args)
    baseline_cache_key, baseline_cache_csv, baseline_cache_json = _baseline_cache_paths(
        args, baseline_descriptor)
    selected_baseline = args.baseline_run is not None
    if selected_baseline:
        baseline_records, selected_metadata, baseline_source_csv = _load_configured_baseline_run(
            args, baseline_descriptor)
        baseline_reference_key = selected_metadata["cache_key"]
        baseline_reference_cache = Path(selected_metadata["cache_path"])
        baseline_reference_descriptor = selected_metadata["descriptor"]
    else:
        baseline_records = None if args.refresh_baseline else _load_baseline_cache(
            baseline_cache_csv, baseline_cache_json, baseline_cache_key, baseline_descriptor)
        if baseline_records is not None and not baseline_cache_csv.is_file():
            _save_baseline_cache(baseline_cache_csv, baseline_cache_json,
                                 baseline_cache_key, baseline_descriptor, baseline_records)
        baseline_source_csv = baseline_cache_csv
        baseline_reference_key = baseline_cache_key
        baseline_reference_cache = baseline_cache_csv
        baseline_reference_descriptor = baseline_descriptor

    if args.baseline_only:
        output = create_run_directory(args.output_dir)
        print("Results: " + str(output.resolve()), flush=True)
        if baseline_records is None:
            print("Baseline cache miss; running natural-distribution baseline.", flush=True)
            baseline_records = _run_baseline_seeds(data, args)
            _save_baseline_cache(baseline_cache_csv, baseline_cache_json,
                                 baseline_cache_key, baseline_descriptor, baseline_records)
        elif selected_baseline:
            print(f"Using baseline from {args.baseline_run}.", flush=True)
        else:
            print("Using the matching cached baseline.", flush=True)
        pd.DataFrame(baseline_records).to_csv(output / "baseline_curves.csv", index=False)
        _save_baseline_mean_std(output / "baseline_mean_std.csv", baseline_records)
        save_baseline_loss(output)
        dump(output / "baseline_run_config.json", {
            "cache_key": baseline_reference_key,
            "cache_path": str(baseline_reference_cache.resolve()),
            "descriptor": baseline_reference_descriptor,
            "baseline_source_run": args.baseline_run,
            "baseline_source_path": str(baseline_source_csv.resolve()),
            "seed_count": len(args.evaluation_seeds),
            "rounds": args.rounds,
        })
        dump(output / "summary.json", {
            "status": "complete", "phase": "baseline_only",
            "seed_count": len(args.evaluation_seeds), "rounds": args.rounds,
            "baseline_cache_key": baseline_reference_key,
            "baseline_cache_path": str(baseline_reference_cache.resolve()),
            "baseline_source_run": args.baseline_run,
            "baseline_source_path": str(baseline_source_csv.resolve()),
            "artifacts": ["baseline_curves.csv", "baseline_mean_std.csv",
                          "baseline_loss.png", "baseline_loss.pdf"],
        })
        print("Baseline source: " + str(baseline_source_csv.resolve()), flush=True)
        print("Saved: " + str(output.resolve()), flush=True)
        return output

    policy = _make_policy(data, args)
    trainer = None
    if not args.eval_only:
        category_q = torch.tensor(np.asarray([
            np.bincount(client.groups.numpy(), minlength=data.clusters) / len(client.groups)
            for client in data.clients
        ]), dtype=torch.float32)
        trainer = SamplingTrainer(
            policy, category_q,
            args.byzantine_clients, args.actor_lr, args.critic_lr, args.discount,
            args.shapley_aux_weight, args.shapley_rho, args.shapley_tau,
            args.replay_capacity, args.replay_batch, args.replay_warmup, args.gradient_clip,
            args.seed)
    source_policy_metadata = None
    if args.policy_checkpoint:
        saved = torch.load(args.policy_checkpoint, map_location="cpu")
        source_policy_metadata = saved.get("metadata")
        policy.actor.load_state_dict(saved["actor"])
        policy.critic.load_state_dict(saved["critic"])
        policy.target_actor.load_state_dict(saved.get("target_actor", saved["actor"]))
        policy.target_critic.load_state_dict(saved.get("target_critic", saved["critic"]))

    output = create_run_directory(args.output_dir)
    print("Results: " + str(output.resolve()), flush=True)
    data_hashes = baseline_descriptor["data_sha256"]
    config = {
        "schema_version": 2,
        "workflow": "shared_actor_centralized_q_shapley",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "data_sha256": data_hashes,
        "baseline_cache_key": baseline_reference_key,
        "baseline_cache_path": str(baseline_reference_cache.resolve()),
        "baseline_cache_hit": baseline_records is not None and not selected_baseline,
        "baseline_source_run": args.baseline_run,
        "baseline_source_path": str(baseline_source_csv.resolve()),
        "features": data.features,
        "target_column": data.target_column,
        "agent_count": len(data.clients),
        "category_count": data.clusters,
        "shapley_utility_dataset": "global_validation",
        "trajectory_length_fl_rounds": args.rounds,
        "policy_update_schedule": "none" if args.eval_only else "episode_end",
        "replay_seed": None if args.eval_only else args.seed,
        "policy_snapshot_interval_episodes": (None if args.eval_only
                                              else POLICY_SNAPSHOT_INTERVAL_EPISODES),
        "rl_updates_per_episode": 0 if args.eval_only else args.rl_updates_per_episode,
        "fldefense": args.fldefense,
        "rl_keep_count": (int(np.ceil(args.keep_fraction * len(data.clients)))
                          if args.fldefense else len(data.clients)),
        "byzantine_clients": list(args.byzantine_clients),
        "byzantine_forced_action": list(args.byzantine_forced_action),
        "evaluation_seeds": args.evaluation_seeds,
        "evaluation_only": args.eval_only,
        "source_policy_checkpoint": (str(args.policy_checkpoint.resolve())
                                     if args.policy_checkpoint else None),
        "source_policy_metadata": source_policy_metadata,
    }
    dump(output / "run_config.json", config)
    dump(output / "preprocessing.json", data.schema)
    log = SamplingLog(output, args)
    reports, evaluation_records, training_records = [], [], []
    training_episodes = 0 if args.eval_only else args.episodes
    try:
        for episode in range(1, training_episodes + 1):
            metadata = {"phase": "policy_train", "episode": episode, "repeat": 0,
                        "method": args.sampling_method}
            active_trainer = trainer if args.sampling_method == "rl" else None
            _, records, updates = _run_episode(policy if args.sampling_method == "rl" else None,
                                               active_trainer, data, args, log, metadata,
                                               args.seed + episode - 1, training=args.sampling_method == "rl",
                                               use_screening=args.fldefense,
                                               compute_shapley=(args.sampling_method == "rl" or args.fldefense))
            log.record_episode_summary(metadata, records, updates)
            training_records.extend(records)
            _save_policy(output, policy, data, args, metadata)
            if (args.sampling_method == "rl" and
                    episode % POLICY_SNAPSHOT_INTERVAL_EPISODES == 0):
                _save_policy(output / "checkpoints", policy, data, args, metadata,
                             filename=f"policy_{episode}.pt")
            reports.append({**metadata, "rounds": args.rounds,
                            "reward_sum": float(sum(row["reward"] for row in records)),
                            "last_rmse": float(records[-1]["rmse"])})

        _save_policy(output, policy, data, args, {
            "phase": "eval_only" if args.eval_only else "policy_finished",
            "source_checkpoint": (str(args.policy_checkpoint.resolve())
                                  if args.eval_only else None),
        })
        if baseline_records is None:
            print("Baseline cache miss; computing baseline for this run.", flush=True)
            baseline_records = _run_baseline_seeds(data, args, log)
            _save_baseline_cache(baseline_cache_csv, baseline_cache_json,
                                 baseline_cache_key, baseline_descriptor, baseline_records)
        elif selected_baseline:
            print(f"Loaded baseline from {args.baseline_run}: " + str(baseline_source_csv.resolve()),
                  flush=True)
        else:
            print("Loaded baseline cache: " + str(baseline_cache_csv.resolve()), flush=True)
        evaluation_records.extend(baseline_records)
        for repeat, seed in enumerate(args.evaluation_seeds, start=1):
            metadata = {"phase": "rl_eval", "episode": 0, "repeat": repeat, "method": "frozen_shared_actor"}
            _, rows, _ = _run_episode(policy, None, data, args, log, metadata, seed, training=False,
                                      use_screening=args.fldefense,
                                      compute_shapley=True)
            evaluation_records.extend(rows)

        if not args.eval_only:
            pd.DataFrame(training_records).to_csv(output / "training_rewards.csv", index=False)
            dump(output / "episodes.json", reports)
        pd.DataFrame(evaluation_records).to_csv(output / "evaluation_curves.csv", index=False)
        artifacts = ["policy.pt", "round_metrics.csv", "client_metrics.csv",
                     "category_sampling.csv", "shapley.csv", "screening.csv", "tensorboard",
                     "evaluation_curves.csv", "evaluation_category_mean_std.csv",
                     "evaluation_category_contributions.csv", "eval_shapley_categories.png",
                     "eval_contribution_categories.png", "eval_history_after_categories.png",
                     "eval_reliability_categories.png", "evaluation_mean_std.csv",
                     "baseline_mean_std.csv", "rl_mean_std.csv", "loss_comparison.png"]
        if not args.eval_only:
            artifacts.extend(["checkpoints", "episodes.json", "episode_metrics.csv",
                              "episode_updates.csv", "training_rewards.csv",
                              "training_episode_category_contributions.csv",
                              "training_reward_curve.png", "training_reward_curve.csv",
                              "training_episode_rewards.csv"])
        dump(output / "summary.json", {
            "status": "complete", "phase": "eval_only" if args.eval_only else "train_and_eval",
            "policy_training_episodes": training_episodes,
            "source_policy_checkpoint": (str(args.policy_checkpoint.resolve())
                                         if args.policy_checkpoint else None),
            "source_policy_metadata": source_policy_metadata,
            "replay_seed": None if args.eval_only else args.seed,
            "policy_snapshot_interval_episodes": (None if args.eval_only
                                                  else POLICY_SNAPSHOT_INTERVAL_EPISODES),
            "trajectory_length_fl_rounds": args.rounds,
            "rl_updates_per_episode": 0 if args.eval_only else args.rl_updates_per_episode,
            "shapley_utility_dataset": "global_validation",
            "fldefense": args.fldefense,
            "rl_kept_clients_per_round": (int(np.ceil(args.keep_fraction * len(data.clients)))
                                           if args.fldefense else len(data.clients)),
            "baseline_seed_count": len(args.evaluation_seeds),
            "rl_evaluation_seed_count": len(args.evaluation_seeds),
            "baseline_source_run": args.baseline_run,
            "baseline_source_path": str(baseline_source_csv.resolve()),
            "total_seconds": perf_counter() - start,
            "byzantine_clients": list(args.byzantine_clients),
            "artifacts": artifacts,
        })
        save_evaluation_comparison(output)
        log.log_evaluation_summary(output / "evaluation_mean_std.csv")
        log.log_evaluation_categories(data, args)
    except Exception as error:
        dump(output / "failure.json", {"status": "failed", "error": str(error)})
        raise
    finally:
        log.close()
    print("Saved: " + str(output.resolve()), flush=True)
    return output
