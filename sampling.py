"""One RL step is one complete FL round with exact category Shapley values."""
from __future__ import annotations

import copy
import math
from time import perf_counter

import numpy as np
import torch

from models import Predictor, metrics, set_vector, vector


def fixed_batch_sampling_plan(counts, raw_probability, batch_size, minimum=0):
    """Allocate exactly one fixed local budget across available categories."""
    counts = np.asarray(counts, dtype=np.int64)
    probabilities = np.asarray(raw_probability, dtype=np.float64)
    if (probabilities.shape != counts.shape or (counts < 0).any() or batch_size < 1 or
            minimum < 0 or batch_size > counts.sum() or not np.isfinite(probabilities).all() or
            (probabilities < 0).any()):
        raise ValueError("Invalid fixed-batch sampling arguments")
    present = counts > 0
    if not present.any() or probabilities[present].sum() <= 0:
        raise ValueError("At least one present category needs positive probability")
    probabilities = np.where(present, probabilities, 0.0)
    probabilities /= probabilities.sum()
    floor = np.where(present, np.minimum(counts, minimum), 0)
    if floor.sum() > batch_size:
        raise ValueError("Batch size is smaller than the required category minima")
    remaining = int(batch_size - floor.sum())
    capacity = counts - floor
    weights = probabilities * capacity
    if weights.sum() <= 0:
        weights = capacity.astype(float)
    allocation = remaining * weights / weights.sum()
    quota = floor + np.floor(allocation).astype(np.int64)
    gap = int(batch_size - quota.sum())
    for category in np.argsort(-(allocation - np.floor(allocation)), kind="stable"):
        if gap == 0:
            break
        if quota[category] < counts[category]:
            quota[category] += 1
            gap -= 1
    if gap or int(quota.sum()) != batch_size or (quota > counts).any():
        raise RuntimeError("Could not allocate the fixed local batch")
    lower = np.divide(floor, batch_size, out=np.zeros_like(probabilities), where=batch_size > 0)
    return probabilities, quota, lower


def reward_components(before, after, target_scale, drifts, alpha, beta):
    """Paper reward: global RMSE improvement minus mean client drift."""
    performance = (before - after) / max(target_scale, 1e-12)
    drift = float(np.mean(drifts)) if drifts else 0.0
    result = {
        "r_perf": float(performance),
        "r_drift": drift,
        "weighted_perf": float(alpha * performance),
        "weighted_drift": float(-beta * drift),
    }
    result["reward"] = result["weighted_perf"] + result["weighted_drift"]
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError("Nonfinite reward component")
    return result


class SamplingEnv:
    """Environment for four clients and four label categories."""

    def __init__(self, data, args, seed,
                 use_screening=False, compute_shapley=False):
        self.data, self.args, self.seed = data, args, seed
        self.use_screening = use_screening
        self.compute_shapley = compute_shapley or use_screening
        self.byzantine = tuple(sorted(getattr(args, "byzantine_clients", ())))
        self.counts = np.array([
            np.bincount(client.groups.numpy(), minlength=data.clusters)
            for client in data.clients
        ], dtype=np.int64)
        if self.counts.shape != (4, 4):
            raise ValueError("The current experiment requires exactly four agents and four categories")
        if (self.counts.sum(axis=1) == 0).any():
            raise ValueError("Empty clients cannot participate")
        self.q = self.counts / self.counts.sum(axis=1, keepdims=True)
        self.q_tensor = torch.tensor(self.q, dtype=torch.float32)
        self.reference = self.counts.sum(axis=0) / self.counts.sum()
        self.scale = max(float(data.train.y.numpy().astype(np.float64).std(ddof=0)), args.target_epsilon)
        if args.batch_size > self.counts.sum(axis=1).min():
            raise ValueError("batch_size cannot exceed the smallest client's local dataset")
        self.mask = torch.tensor(self.counts > 0, dtype=torch.bool)
        self.step_index = 0
        self.previous_action = self.q.copy()
        self.previous_drift = np.zeros(len(data.clients), dtype=np.float64)
        self.previous_shapley = np.zeros_like(self.q, dtype=np.float64)
        self.history = np.zeros(len(data.clients), dtype=np.float64)
        self.cumulative_samples = 0
        self.cumulative_presentations = 0
        self.seen = [set() for _ in data.clients]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = Predictor(len(data.features), args.hidden)
        self.validation = metrics(self.model, data.val)
        self.client_losses = self._client_category_losses()
        self.started = perf_counter()

    def _client_category_losses(self):
        losses = []
        self.model.eval()
        with torch.no_grad():
            for client in self.data.clients:
                error = (self.model(client.x).flatten() - client.y).square()
                losses.append([
                    float(error[client.groups == category].mean())
                    if bool((client.groups == category).any()) else 0.0
                    for category in range(self.data.clusters)
                ])
        return np.asarray(losses, dtype=np.float64)

    @property
    def state_size(self):
        return 4 * self.data.clusters + 2

    @property
    def state(self):
        progress = self.step_index / max(self.args.rounds, 1)
        states = np.concatenate([
            self.q,
            self.client_losses,
            self.previous_drift[:, None],
            self.previous_action,
            self.previous_shapley,
            np.full((len(self.data.clients), 1), progress),
        ], axis=1)
        result = torch.tensor(states, dtype=torch.float32)
        if result.shape != (4, self.state_size) or not torch.isfinite(result).all():
            raise FloatingPointError("Invalid environment state")
        return result

    def _coalition_probability(self, client_id, delta, coalition):
        if client_id in self.byzantine:
            return np.asarray(self.args.byzantine_forced_action, dtype=np.float64)
        masked = np.where(np.asarray(coalition, dtype=bool), delta, 0.0)
        logits = np.log(np.maximum(self.q[client_id], 1e-8)) + masked
        logits -= logits.max()
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum()

    def _local_update(self, client_id, probabilities, weights, seed_tag):
        client = self.data.clients[client_id]
        p, quota, lower = fixed_batch_sampling_plan(
            self.counts[client_id], probabilities, self.args.batch_size, self.args.min_samples)
        rng = np.random.default_rng([self.seed, self.step_index, client_id, seed_tag])
        indices = []
        for category, amount in enumerate(quota):
            available = np.flatnonzero(client.groups.numpy() == category)
            if amount:
                indices.extend(rng.choice(available, int(amount), replace=False).tolist())
        indices = np.asarray(indices, dtype=np.int64)
        local = copy.deepcopy(self.model)
        set_vector(local, weights)
        local.train()
        optimizer = torch.optim.Adam(local.parameters(), lr=self.args.local_lr)
        batch = rng.permutation(indices)
        y = client.y[batch]
        loss = (local(client.x[batch]).flatten() - y).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite local training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update = vector(local) - weights
        if not torch.isfinite(update).all():
            raise FloatingPointError("Nonfinite local update")
        local.eval()
        # Shapley values score each candidate local model on the held-out global
        # validation set. Keep baseline-only diagnostics on their original data.
        evaluation_data = self.data.val if self.compute_shapley else client
        with torch.no_grad():
            validation_loss = float(
                (local(evaluation_data.x).flatten() - evaluation_data.y).square().mean())
        reference_loss = (self.validation["mse"] if self.compute_shapley
                          else self._current_client_loss(client_id))
        sample_ids = client.frame.iloc[indices].sample_id.tolist()
        return {
            "update": update,
            "utility": float(reference_loss - validation_loss),
            "validation_loss": validation_loss,
            "local_mse": float(loss.detach()),
            "probability": p,
            "quota": quota,
            "minimum_ratio": lower,
            "indices": indices,
            "sample_ids": sample_ids,
        }

    def _current_client_loss(self, client_id):
        client = self.data.clients[client_id]
        with torch.no_grad():
            return float((self.model(client.x).flatten() - client.y).square().mean())

    @staticmethod
    def _shapley(values, categories):
        result = np.zeros(categories, dtype=np.float64)
        denominator = math.factorial(categories)
        for category in range(categories):
            for mask in range(1 << categories):
                if mask & (1 << category):
                    continue
                size = int(bin(mask).count("1"))
                coefficient = math.factorial(size) * math.factorial(categories - size - 1) / denominator
                result[category] += coefficient * (
                    values[mask | (1 << category)] - values[mask])
        return result

    def _evaluate_client(self, client_id, delta, weights):
        categories = self.data.clusters
        repetitions = max(1, int(getattr(self.args, "shapley_repeats", 1)))
        repeated_values, repeated_records = [], []
        for repeat in range(repetitions):
            values, records = {}, {}
            for mask in range(1 << categories):
                coalition = [(mask & (1 << category)) != 0 for category in range(categories)]
                probability = self._coalition_probability(client_id, delta, coalition)
                records[mask] = self._local_update(
                    client_id, probability, weights, 100 + repeat * (1 << categories) + mask)
                values[mask] = records[mask]["utility"]
            repeated_values.append(values)
            repeated_records.append(records)
        values = {mask: float(np.mean([row[mask] for row in repeated_values]))
                  for mask in range(1 << categories)}
        records = {}
        for mask in range(1 << categories):
            source = repeated_records[0][mask]
            records[mask] = {**source,
                "update": torch.stack([row[mask]["update"] for row in repeated_records]).mean(0),
                "utility": values[mask],
                "validation_loss": float(np.mean([row[mask]["validation_loss"] for row in repeated_records])),
                "local_mse": float(np.mean([row[mask]["local_mse"] for row in repeated_records]))}
        shapley = self._shapley(values, categories)
        return records[(1 << categories) - 1], shapley, values, records

    def step(self, actions, actor_deltas=None):
        if self.step_index >= self.args.rounds:
            raise RuntimeError("Episode already complete")
        tick = perf_counter()
        state = self.state
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != self.counts.shape:
            raise ValueError("Expected one category probability vector per client")
        if actor_deltas is None:
            actor_deltas = np.zeros_like(actions)
        actor_deltas = np.asarray(actor_deltas, dtype=np.float64)
        weights = vector(self.model)
        updates, clients, category_rows = [], [], []
        shapley_values, baseline_losses = [], []
        for client_id in range(len(self.data.clients)):
            if self.compute_shapley:
                full, shapley, coalition_values, coalition_records = self._evaluate_client(
                    client_id, actor_deltas[client_id], weights)
            else:
                full = self._local_update(client_id, actions[client_id], weights, 115)
                shapley = np.zeros(self.data.clusters, dtype=np.float64)
                coalition_values = {0: full["utility"]}
                coalition_records = {0: full}
                full["probability"] = np.asarray(actions[client_id], dtype=np.float64)
            updates.append(full["update"])
            shapley_values.append(shapley)
            baseline_losses.append(coalition_records[0]["validation_loss"])
            self.seen[client_id].update(full["sample_ids"])
            clients.append({
                "client": client_id,
                "state": state[client_id].tolist(),
                "raw_action": actions[client_id].tolist(),
                "action": full["probability"].tolist(),
                "actor_delta": actor_deltas[client_id].tolist(),
                "action_mask": self.mask[client_id].tolist(),
                "sample_counts": full["quota"].tolist(),
                "sampling_seed": [self.seed, self.step_index, client_id, 115],
                "sample_ids": full["sample_ids"],
                "samples": int(full["quota"].sum()),
                "presentations": int(full["quota"].sum()),
                "optimization_steps": 1,
                "local_mse": full["local_mse"],
                "local_validation_loss": full["validation_loss"],
                "baseline_validation_loss": coalition_records[0]["validation_loss"],
                "local_update_norm": float(full["update"].norm()),
                "distribution_l2_before": float(np.square(self.q[client_id] - self.reference).sum()),
                "distribution_l2_after": float(np.square(full["probability"] - self.reference).sum()),
                "unique_samples_seen": len(self.seen[client_id]),
                "coverage": len(self.seen[client_id]) / len(self.data.clients[client_id].y),
            })
            for category in range(self.data.clusters):
                category_rows.append({
                    "client": client_id,
                    "category": category,
                    "original_count": int(self.counts[client_id, category]),
                    "action": float(full["probability"][category]),
                    "sample_count": int(full["quota"][category]),
                    "sample_proportion": float(full["quota"][category] / full["quota"].sum()),
                    "shapley": float(shapley[category]),
                    "controllable": bool(self.mask[client_id, category]),
                })

        shapley_values = np.asarray(shapley_values, dtype=np.float64)
        baseline_losses = np.asarray(baseline_losses, dtype=np.float64)
        contribution = shapley_values.sum(axis=1)
        normalized = contribution / (baseline_losses + self.args.contribution_epsilon)
        history_before = self.history.copy()
        reliability = (self.args.reliability_current_weight * normalized +
                       (1.0 - self.args.reliability_current_weight) * history_before)
        keep_count = int(math.ceil(self.args.keep_fraction * len(updates)))
        order = sorted(range(len(updates)), key=lambda i: (-reliability[i], i))
        kept = order[:keep_count] if self.use_screening else list(range(len(updates)))
        sample_sizes = np.asarray([clients[i]["samples"] for i in kept], dtype=np.float64)
        aggregation_weights = sample_sizes / sample_sizes.sum()
        global_delta = sum(float(weight) * updates[i] for weight, i in zip(aggregation_weights, kept))
        set_vector(self.model, weights + global_delta)
        global_update = vector(self.model) - weights
        drifts = []
        for client_id, update in enumerate(updates):
            drift = float((update - global_update).norm()) / (float(global_update.norm()) + self.args.drift_epsilon)
            drifts.append(drift)
            clients[client_id].update(
                drift=drift,
                normalized_contribution=float(normalized[client_id]),
                contribution=float(contribution[client_id]),
                history_before=float(history_before[client_id]),
                reliability=float(reliability[client_id]),
                selected=bool(client_id in kept),
                byzantine=bool(client_id in self.byzantine),
            )
        self.history = (self.args.history_lambda * self.history +
                        (1.0 - self.args.history_lambda) * normalized)
        before_rmse = float(self.validation["rmse"])
        self.validation = metrics(self.model, self.data.val)
        self.client_losses = self._client_category_losses()
        reward = reward_components(before_rmse, self.validation["rmse"], self.scale, drifts,
                                   self.args.reward_alpha, self.args.reward_beta)
        self.previous_action = np.asarray([c["action"] for c in clients], dtype=np.float64)
        self.previous_shapley = shapley_values.copy()
        self.previous_drift = np.asarray(drifts, dtype=np.float64)
        self.step_index += 1
        self.cumulative_samples += int(sum(c["samples"] for c in clients))
        self.cumulative_presentations += int(sum(c["presentations"] for c in clients))
        next_state = self.state
        for client in clients:
            client["next_state"] = next_state[client["client"]].tolist()
        for row in category_rows:
            row["selected"] = bool(row["client"] in kept)
            row["validation_mse_after"] = self.validation["group_mse"][str(row["category"])]
            row["validation_count"] = self.validation["group_count"][str(row["category"])]
        info = {
            "round": self.step_index,
            "t": self.step_index - 1,
            "fldefense": self.use_screening,
            **reward,
            "rmse_before": before_rmse,
            "rmse_after": self.validation["rmse"],
            "target_scale": self.scale,
            "training": metrics(self.model, self.data.train),
            "validation": self.validation,
            "clients": clients,
            "categories": category_rows,
            "shapley": shapley_values.tolist(),
            "contribution": contribution.tolist(),
            "normalized_contribution": normalized.tolist(),
            "history_before": history_before.tolist(),
            "history_after": self.history.tolist(),
            "reliability": reliability.tolist(),
            "kept_clients": kept,
            "byzantine_clients": list(self.byzantine),
            "aggregation_weights": {str(k): float(w) for k, w in zip(kept, aggregation_weights)},
            "samples": int(sum(c["samples"] for c in clients)),
            "presentations": int(sum(c["presentations"] for c in clients)),
            "u_actual": float(sum(c["samples"] for c in clients) / self.counts.sum()),
            "global_update_norm": float(global_update.norm()),
            "round_seconds": perf_counter() - tick,
            "episode_seconds": perf_counter() - self.started,
            "simulated_model_bytes": 2 * len(clients) * vector(self.model).numel() * 4,
        }
        return next_state, reward["reward"], self.step_index == self.args.rounds, info
