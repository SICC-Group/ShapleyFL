"""Train a fresh, reduced-input MLP with a FIXED feature subset throughout FL."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from client import Client
from models import Predictor, metrics, set_vector, vector


@dataclass
class FLConfig:
    rounds: int = 30
    budget: int = 256
    batch_size: int = 128
    local_lr: float = 0.002
    hidden: int = 32
    beta: float = 0.5


def train_fl(data, features, config, seed, aggregator, on_round=None):
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError("A nonempty, duplicate-free feature subset is required")
    if any(i < 0 or i >= len(data.features) for i in features):
        raise ValueError("Feature index outside the data schema")
    if min(config.rounds, config.budget, config.batch_size, config.hidden) < 1:
        raise ValueError("FL rounds, budget, batch size and width must be positive")
    if config.local_lr <= 0 or not 0 <= config.beta <= 1:
        raise ValueError("Invalid learning rate or beta")
    start = perf_counter()
    # Preserve the actor RNG even when a subset is served from a score cache.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Predictor(len(features), config.hidden)
    clients = [Client(c, features) for c in data.clients]
    parameter_count = vector(model).numel()
    for step in range(config.rounds):
        tick = perf_counter()
        weights, updates, details = vector(model), [], []
        for i, client in enumerate(clients):
            rng = np.random.default_rng([seed, step, i])
            update, detail = client.train(model, weights, rng, config)
            updates.append(update)
            details.append(detail)
        training_seconds = perf_counter()-tick
        set_vector(model, weights + aggregator(updates))
        validation = metrics(model, data.val, config.beta, features)
        training = metrics(model, data.train, config.beta, features)
        info = {"round": step+1, "feature_count": len(features), "training": training,
                "validation": validation, "clients": details,
                "samples": sum(d["samples"] for d in details),
                "local_train_seconds": training_seconds, "round_seconds": perf_counter()-tick,
                "simulated_model_bytes": 2 * len(clients) * parameter_count * 4}
        if on_round:
            on_round(info)
    return model, {"seed": seed, "features": features, "feature_count": len(features),
                   "parameter_count": parameter_count, "training": training, "validation": validation,
                   "rounds": config.rounds, "samples": config.rounds * config.batch_size * len(clients),
                   "seconds": perf_counter()-start}
