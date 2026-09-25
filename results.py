"""All run artifacts and re-plottable metrics live in results/runN/."""
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def create_run_directory(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(match.group(1)) for path in root.iterdir()
               if (match := re.fullmatch(r"run(\d+)", path.name))]
    number = max(numbers, default=0)+1
    while True:
        path = root/f"run{number}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def flatten(record, prefix=""):
    result = {}
    items = enumerate(record) if isinstance(record, list) else record.items()
    for key, value in items:
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, (dict, list)):
            result.update(flatten(value, name))
        else:
            result[name] = value
    return result


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_plots(run_dir):
    run_dir = Path(run_dir)
    if (run_dir/"run_config.json").exists():
        return save_evaluation_comparison(run_dir)
    if (run_dir/"baseline_run_config.json").exists():
        return save_baseline_loss(run_dir)
    records = read_jsonl(run_dir/"rounds.jsonl")
    history = read_jsonl(run_dir/"search_history.jsonl")
    detailed = pd.DataFrame([flatten(r) for r in records])
    detailed["local_train_mse"] = [
        sum(c["local_mse"]*c["samples"] for c in r["clients"]) / sum(c["samples"] for c in r["clients"])
        for r in records]
    detailed.to_csv(run_dir/"round_metrics.csv", index=False)
    columns = ["fl_run", "phase", "search_episode", "seed", "round", "feature_count",
               "local_train_mse", "training_mse", "validation_mse"]
    detailed[columns].to_csv(run_dir/"loss_curves.csv", index=False)
    if history:
        history_table = pd.DataFrame([{k: json.dumps(v) if isinstance(v, list) else v for k, v in h.items()}
                                      for h in history])
        history_table.to_csv(run_dir/"search_history.csv", index=False)

    def finish(fig, name):
        for ax in fig.axes:
            if ax.get_label() != "<colorbar>":
                ax.grid(alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(run_dir/f"{name}.png", dpi=180)
        fig.savefig(run_dir/f"{name}.pdf")
        plt.close(fig)

    with plt.rc_context({"font.size": 10, "axes.titlesize": 12, "pdf.fonttype": 42}):
        if history:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
            episodes = [h["episode"] for h in history]
            axes[0].plot(episodes, [h["reward"] for h in history], "o-", markersize=3)
            axes[0].set(title="RL feature-search reward", xlabel="Search episode", ylabel="Terminal reward")
            axes[1].plot(episodes, [h["feature_count"] for h in history], "o-", markersize=3, color="#d97706")
            axes[1].set(title="Features per candidate", xlabel="Search episode", ylabel="Selected features")
            for ax in axes:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            finish(fig, "reward_curve")

        first_run = history[0]["fl_run_ids"][0] if history else int(detailed.loc[detailed.phase.eq("final"), "fl_run"].min())
        first = detailed.loc[detailed.fl_run.eq(first_run)]
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.plot(first["round"], first.local_train_mse, label="Local MSE (sample weighted)")
        ax.plot(first["round"], first.training_mse, label="Global training MSE")
        ax.plot(first["round"], first.validation_mse, label="Global validation MSE")
        title = "First search episode: candidate FL loss" if history else "First fixed-subset FL run"
        ax.set(title=title, xlabel="FL round", ylabel="MSE")
        ax.legend(frameon=False)
        finish(fig, "episode1_training_loss")

        # Cached subset evaluations share a run. Draw each distinct run once.
        if history:
            runs = {h["fl_run_ids"][0]: h["episode"] for h in reversed(history)}
        else:
            runs = {int(i): int(i) for i in detailed.loc[detailed.phase.eq("final"), "fl_run"].unique()}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        cmap = matplotlib.colors.ListedColormap(plt.get_cmap("viridis")(np.linspace(0.05, 0.85, 256)))
        norm = matplotlib.colors.Normalize(vmin=min(runs.values()), vmax=max(max(runs.values()), min(runs.values())+1))
        for run_id, episode in runs.items():
            rows = detailed.loc[detailed.fl_run.eq(run_id)]
            for ax, column in zip(axes, ("training_mse", "validation_mse")):
                ax.plot(rows["round"], rows[column], color=cmap(norm(episode)), linewidth=1.2,
                        label=f"Episode {episode}" if history else f"FL run {run_id}")
        for ax, title in zip(axes, ("Global training loss", "Global validation loss")):
            ax.set(title=title, xlabel="FL round", ylabel="MSE")
        fig.suptitle("Candidate-subset FL comparison" if history else "Fixed-subset FL comparison")
        if len(runs) <= 8:
            axes[-1].legend(frameon=False)
        else:
            fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="Search episode")
        finish(fig, "all_episodes_loss")

        final = detailed.loc[detailed.phase.eq("final")]
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for run_id, rows in final.groupby("fl_run"):
            ax.plot(rows["round"], rows.training_mse, label=f"Run {run_id}: training")
            ax.plot(rows["round"], rows.validation_mse, linestyle="--", label=f"Run {run_id}: validation")
        ax.set(title="Final fixed subset: retraining from scratch", xlabel="FL round", ylabel="MSE")
        ax.legend(frameon=False)
        finish(fig, "final_training_loss")


def save_sampling_plots(run_dir):
    """Compatibility wrapper for the current loss-only evaluation comparison."""
    return save_evaluation_comparison(run_dir)


def save_baseline_loss(run_dir):
    """Plot the cached or newly computed pure-FL baseline from its saved summary."""
    run_dir = Path(run_dir)
    summary = pd.read_csv(run_dir / "baseline_mean_std.csv").sort_values("round")
    required = {"round", "rmse_mean", "rmse_std", "mse_mean", "mse_std"}
    if summary.empty or not required.issubset(summary.columns) or summary["round"].duplicated().any():
        raise ValueError("baseline_mean_std.csv needs one row per FL round")
    if not np.isfinite(summary[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Baseline loss summary contains non-finite values")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    rounds = summary["round"].to_numpy()
    for ax, metric, title, ylabel in (
        (axes[0], "rmse", "Validation RMSE", "RMSE (eV/atom)"),
        (axes[1], "mse", "Validation MSE", "MSE ((eV/atom)$^2$)"),
    ):
        mean = summary[f"{metric}_mean"].to_numpy()
        std = summary[f"{metric}_std"].to_numpy()
        ax.plot(rounds, mean, color="#2563eb", linewidth=2, label="Mean")
        ax.fill_between(rounds, mean - std, mean + std, color="#2563eb",
                        alpha=.18, label="Mean ± 1 std")
        ax.set(title=title, xlabel="FL round", ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Pure FL baseline: validation loss")
    for extension in ("png", "pdf"):
        fig.savefig(run_dir / f"baseline_loss.{extension}", dpi=180)
    plt.close(fig)


def save_episode_rewards(run_dir, table):
    """Aggregate each shared reward once per round, excluding frozen evaluation."""
    training = table.loc[table.phase.eq("policy_train")].sort_values(["episode", "round"])
    if training.empty:
        return
    config = json.loads((Path(run_dir)/"run_config.json").read_text(encoding="utf-8"))
    discount = config["arguments"]["discount"]
    rows = []
    for episode, group in training.groupby("episode", sort=True):
        rewards = group.reward.to_numpy()
        rows.append({"episode": int(episode), "rounds": len(group),
            "reward_sum": float(rewards.sum()), "reward_mean": float(rewards.mean()),
            "policy_reward_sum": float(group.policy_reward.sum()) if "policy_reward" in group else float(rewards.sum()),
            "discounted_return": float(np.dot(discount ** np.arange(len(group)), rewards)),
            "performance_sum": float(group.weighted_perf.sum()),
            "drift_penalty_sum": float(group.weighted_drift.sum()),
            "usage_penalty_sum": float(group.weighted_usage.sum()),
            "initial_rmse": float(group.rmse_before.iloc[0]),
            "last_rmse": float(group.rmse_after.iloc[-1]),
            "best_post_round_rmse": float(group.rmse_after.min()),
            "mean_actual_utilization": float(group.u_actual.mean()),
            "policy_update": int(group.policy_update.iloc[0])})
    episodes = pd.DataFrame(rows)
    # Trailing average uses only current/past episodes; early points use available data.
    episodes["reward_trailing_mean_5"] = episodes.reward_sum.rolling(5, min_periods=1).mean()
    episodes.to_csv(Path(run_dir)/"episode_rewards.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    axes[0].plot(episodes.episode, episodes.reward_sum, "o-", color="#94a3b8", markersize=3,
                 linewidth=1, label="Environment reward sum")
    axes[0].plot(episodes.episode, episodes.reward_trailing_mean_5, color="#2563eb",
                 linewidth=2, label="Trailing mean (up to 5 episodes)")
    axes[0].axhline(0, color="#64748b", linewidth=.8, linestyle=":")
    if "baseline_reward" in training and training.baseline_reward.notna().any():
        axes[0].plot(episodes.episode, episodes.policy_reward_sum, color="#d97706",
                     linewidth=1.2, label="PPO reward relative to uniform")
    axes[0].set(title="Reward across policy-training episodes", ylabel="Undiscounted sum of round rewards")
    for column, label, color in (("performance_sum", "Performance", "#16a34a"),
                                ("drift_penalty_sum", "Drift penalty", "#dc2626"),
                                ("usage_penalty_sum", "Data usage penalty", "#d97706")):
        axes[1].plot(episodes.episode, episodes[column], color=color, label=label)
    axes[1].set(title="Weighted reward components", ylabel="Sum over FL rounds")
    for ax in axes:
        ax.set_xlabel("Policy-training episode")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(Path(run_dir)/("episode_reward_curve." + extension), dpi=180)
    plt.close(fig)


def save_evaluation_comparison(run_dir):
    """Save mean/std CSVs and plots for paired ten-seed baseline/RL evaluation."""
    run_dir = Path(run_dir)
    curves = pd.read_csv(run_dir / "evaluation_curves.csv")
    if curves.empty or set(curves.phase) != {"baseline", "rl_eval"}:
        raise ValueError("evaluation_curves.csv must contain baseline and rl_eval records")
    summary = (curves.groupby(["phase", "round"], as_index=False)
               .agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                    mse_mean=("mse", "mean"), mse_std=("mse", "std"),
                    mae_mean=("mae", "mean"), mae_std=("mae", "std")))
    for column in summary.columns:
        if column.endswith("_std"):
            summary[column] = summary[column].fillna(0.0)
    summary.to_csv(run_dir / "evaluation_mean_std.csv", index=False)
    for phase, filename in (("baseline", "baseline_mean_std.csv"), ("rl_eval", "rl_mean_std.csv")):
        summary.loc[summary.phase.eq(phase)].to_csv(run_dir / filename, index=False)

    def plot_metric(metric, title, ylabel, filename):
        fig, ax = plt.subplots(figsize=(8.4, 5.0), layout="constrained")
        for phase, label, color in (("baseline", "Natural-distribution baseline", "#64748b"),
                                    ("rl_eval", "Frozen shared Actor", "#2563eb")):
            rows = summary.loc[summary.phase.eq(phase)].sort_values("round")
            mean = rows[f"{metric}_mean"].to_numpy()
            std = rows[f"{metric}_std"].to_numpy()
            rounds = rows["round"].to_numpy()
            ax.plot(rounds, mean, color=color, linewidth=2, label=label)
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=.18)
        ax.set(title=title, xlabel="FL round", ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        for extension in ("png", "pdf"):
            fig.savefig(run_dir / f"{filename}.{extension}", dpi=180)
        plt.close(fig)

    plot_metric("rmse", "Ten-seed validation RMSE: baseline vs RL", "RMSE (eV/atom)", "loss_comparison")

    training = Path(run_dir / "training_rewards.csv")
    if training.exists():
        train = pd.read_csv(training)
        reward = (train.groupby(["episode", "round"], as_index=False)
                  .agg(reward=("reward", "mean")))
        reward.to_csv(run_dir / "training_reward_curve.csv", index=False)
        episode_reward = (train.groupby("episode", as_index=False)
                          .agg(reward_sum=("reward", "sum"),
                               reward_mean=("reward", "mean"),
                               reward_std=("reward", "std")))
        episode_reward["reward_std"] = episode_reward["reward_std"].fillna(0.0)
        episode_reward["reward_mean_trailing_10"] = episode_reward["reward_mean"].rolling(
            10, min_periods=1).mean()
        episode_reward.to_csv(run_dir / "training_episode_rewards.csv", index=False)
        fig, ax = plt.subplots(figsize=(8.4, 5.0), layout="constrained")
        ax.plot(episode_reward["episode"], episode_reward["reward_mean"],
                color="#94a3b8", linewidth=1, label="Episode mean reward")
        ax.fill_between(episode_reward["episode"],
                        episode_reward["reward_mean"] - episode_reward["reward_std"],
                        episode_reward["reward_mean"] + episode_reward["reward_std"],
                        color="#94a3b8", alpha=.2, label="Within-episode ±1 std")
        ax.plot(episode_reward["episode"], episode_reward["reward_mean_trailing_10"],
                color="#2563eb", linewidth=2, label="Trailing mean (10 episodes)")
        ax.set(title="RL training reward by episode", xlabel="RL episode",
               ylabel="Mean reward per FL step")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        for extension in ("png", "pdf"):
            fig.savefig(run_dir / f"training_reward_curve.{extension}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild sampling or legacy feature-search/FL plots from runN")
    parser.add_argument("run_dir", type=Path)
    save_plots(parser.parse_args().run_dir)
