"""Mean aggregation of finite model deltas."""
import torch


class Aggregator:
    METHODS = ("mean",)

    def __init__(self, method="mean"):
        if method not in self.METHODS:
            raise ValueError("Invalid aggregation method")

    def __call__(self, updates):
        x = torch.stack(list(updates))
        if x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("Expected finite flat model updates")
        return x.mean(0)
