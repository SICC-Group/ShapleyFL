"""Run four exclusive-category FL baselines against a natural baseline.

User-facing categories 1/2/3/4 map to zero-based data categories 0/1/2/3.
Every client samples all 128 local examples from the selected category in
each FL round. The natural baseline is computed by default or loaded from a run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import DEFAULT_CONFIG
from dataset import DataBundle
from main import arguments
from results import create_run_directory, dump
from sampling import SamplingEnv, fixed_batch_sampling_plan
from sampling_runner import _baseline_cache_descriptor, _load_configured_baseline_run, _run_baseline_seeds


BASE = Path(__file__).resolve().parent
COLORS = ("#2563eb", "#16a34a", "#d97706", "#a21caf")


def _plot(summary: pd.DataFrame, output: Path, categories: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    phases = [("natural_baseline", "Natural baseline", "#64748b", "--")]
    phases += [(f"only_category_{category + 1}", f"Only category {category + 1}",
                COLORS[category], "-") for category in range(categories)]
    for ax, metric in zip(axes, ("rmse", "mse")):
        for phase, label, color, linestyle in phases:
            rows = summary.loc[summary.phase.eq(phase)].sort_values("round")
            rounds = rows["round"].to_numpy()
            mean = rows[f"{metric}_mean"].to_numpy()
            std = rows[f"{metric}_std"].to_numpy()
            ax.plot(rounds, mean, label=label, color=color, linestyle=linestyle, linewidth=2)
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.12)
        unit = "eV/atom" if metric == "rmse" else "(eV/atom)^2"
        ax.set(title=f"Validation {metric.upper()}", xlabel="FL round",
               ylabel=f"{metric.upper()} ({unit})")
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Ten-seed single-category FL baselines: mean ± std")
    fig.savefig(output / "single_category_baseline_loss.png", dpi=180)
    fig.savefig(output / "single_category_baseline_loss.pdf")
    plt.close(fig)


def run(reference_run: str, rounds: int, output_dir: Path) -> Path:
    argv = ["--mode", "sampling", "--sampling-method", "rl",
            "--rounds", str(rounds), "--output-dir", str(output_dir)]
    if reference_run is not None:
        argv.extend(["--baseline-run", reference_run])
    args = arguments(argv)
    args.byzantine_clients = tuple(range(args.byzantine))
    args.byzantine_forced_action = DEFAULT_CONFIG.byzantine_forced_action
    if args.byzantine or args.fldefense:
        raise ValueError("Single-category baseline requires no forced client actions or screening")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = DataBundle(args.data_dir, args.partition)
    if len(data.clients) != 4 or data.clusters != 4:
        raise ValueError("Expected four clients and four categories")
    if reference_run is None:
        reference_records = _run_baseline_seeds(data, args)
        reference_path = None
    else:
        descriptor = _baseline_cache_descriptor(data, args)
        reference_records, _, reference_path = _load_configured_baseline_run(args, descriptor)
    seeds = list(map(int, args.evaluation_seeds))

    # The ordinary minimum of one sample per category would violate exclusivity.
    args.min_samples = 0
    actions = {category: np.tile(np.eye(data.clusters)[category], (len(data.clients), 1))
               for category in range(data.clusters)}
    plans = []
    for category in range(data.clusters):
        for client_id, client in enumerate(data.clients):
            counts = np.bincount(client.groups.numpy(), minlength=data.clusters)
            _, quota, _ = fixed_batch_sampling_plan(
                counts, actions[category][client_id], args.batch_size, args.min_samples)
            expected = np.zeros(data.clusters, dtype=np.int64)
            expected[category] = args.batch_size
            if not np.array_equal(quota, expected):
                raise ValueError(f"Client {client_id} cannot sample only category {category + 1}")
            plans.append({"scenario": f"only_category_{category + 1}",
                          "user_category": category + 1, "code_category": category,
                          "client": client_id, "available_local_count": int(counts[category]),
                          "sample_count_per_round": int(quota[category])})

    output = create_run_directory(args.output_dir)
    print("Results: " + str(output.resolve()), flush=True)
    pd.DataFrame(plans).to_csv(output / "sampling_plan.csv", index=False)
    pd.DataFrame(reference_records).to_csv(output / "natural_baseline_curves.csv", index=False)

    curves = []
    final_categories = []
    try:
        for category in range(data.clusters):
            phase = f"only_category_{category + 1}"
            expected = np.zeros((len(data.clients), data.clusters), dtype=np.int64)
            expected[:, category] = args.batch_size
            for repeat, seed in enumerate(seeds, start=1):
                env = SamplingEnv(
                    data, args, seed, use_screening=False, compute_shapley=False)
                for _ in range(args.rounds):
                    _, _, _, info = env.step(actions[category])
                    observed = np.asarray([row["sample_counts"] for row in info["clients"]])
                    if not np.array_equal(observed, expected):
                        raise RuntimeError(f"Nonexclusive allocation in {phase}, seed {seed}")
                    validation = info["validation"]
                    curves.append({"phase": phase, "seed": seed, "round": info["round"],
                                   "rmse": validation["rmse"], "mse": validation["mse"],
                                   "mae": validation["mae"]})
                for val_category in range(data.clusters):
                    key = str(val_category)
                    group_mse = float(env.validation["group_mse"][key])
                    final_categories.append({
                        "phase": phase, "seed": seed,
                        "validation_category": val_category + 1,
                        "code_category": val_category,
                        "validation_count": int(env.validation["group_count"][key]),
                        "mse": group_mse, "rmse": float(np.sqrt(group_mse))})
                print(f"[{phase}] seed={seed} ({repeat}/{len(seeds)}) "
                      f"final_val_rmse={curves[-1]['rmse']:.6f}", flush=True)

        exclusive = pd.DataFrame(curves)
        exclusive.to_csv(output / "single_category_curves.csv", index=False)
        pd.DataFrame(final_categories).to_csv(
            output / "final_validation_categories.csv", index=False)
        natural = pd.DataFrame(reference_records)[
            ["phase", "seed", "round", "rmse", "mse", "mae"]].copy()
        natural["phase"] = "natural_baseline"
        combined = pd.concat([natural, exclusive], ignore_index=True)
        combined.to_csv(output / "comparison_curves.csv", index=False)
        summary = combined.groupby(["phase", "round"], as_index=False).agg(
            rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
            mse_mean=("mse", "mean"), mse_std=("mse", "std"),
            mae_mean=("mae", "mean"), mae_std=("mae", "std"))
        summary.to_csv(output / "comparison_mean_std.csv", index=False)
        paired = combined.loc[combined["round"].eq(args.rounds)].pivot(
            index="seed", columns="phase", values="rmse").reset_index()
        paired.to_csv(output / "paired_final_rmse.csv", index=False)
        _plot(summary, output, data.clusters)
        final = summary.loc[summary["round"].eq(args.rounds)]
        dump(output / "summary.json", {
            "status": "complete", "experiment": "four_exclusive_category_fl_baselines",
            "reference_run": reference_run, "reference_path": (str(reference_path.resolve()) if reference_path else None),
            "seeds": seeds, "rounds": args.rounds, "batch_size": args.batch_size,
            "min_samples": args.min_samples, "clients": len(data.clients),
            "category_mapping": {str(i + 1): i for i in range(data.clusters)},
            "final_round_rmse": {
                row.phase: {"mean": float(row.rmse_mean), "std": float(row.rmse_std)}
                for row in final.itertuples(index=False)},
            "artifacts": ["sampling_plan.csv", "single_category_curves.csv",
                          "final_validation_categories.csv", "natural_baseline_curves.csv",
                          "comparison_curves.csv", "comparison_mean_std.csv",
                          "paired_final_rmse.csv", "single_category_baseline_loss.png",
                          "single_category_baseline_loss.pdf"],
        })
    except Exception as error:
        dump(output / "failure.json", {"status": "failed", "error": str(error)})
        raise
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", default=None)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--output-dir", type=Path, default=BASE / "results")
    options = parser.parse_args()
    print("Saved: " + str(run(options.baseline_run, options.rounds,
                               options.output_dir).resolve()), flush=True)
