"""Uniform row sampling with a fixed feature subset shared by every client."""
from copy import deepcopy

import numpy as np
import torch

from models import set_vector, vector


class Client:
    def __init__(self, data, features):
        self.data = data
        self.x = data.x[:, features]

    def train(self, model, weights, rng, config):
        n = len(self.data.y)
        # Traditional FL: one uniformly sampled local batch and one update.
        if config.batch_size > n:
            raise ValueError("batch_size cannot exceed a client's local dataset")
        indices = rng.choice(n, config.batch_size, replace=False)
        local = deepcopy(model)
        set_vector(local, weights)
        local.train()
        optimizer = torch.optim.Adam(local.parameters(), lr=config.local_lr)
        y = self.data.y[indices]
        prediction = local(self.x[indices]).flatten()
        loss = (prediction-y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        update = vector(local) - weights
        if not torch.isfinite(update).all():
            raise FloatingPointError("Nonfinite local update")
        return update, {"samples": len(indices), "duplicate_samples": 0,
                        "optimization_steps": 1, "local_mse": float(loss.detach())}
