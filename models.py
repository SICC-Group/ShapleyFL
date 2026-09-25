"""Small supervised predictor; parameters are exchanged as flat updates."""
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


class Predictor(nn.Sequential):
    def __init__(self, features, hidden=32):
        super().__init__(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def vector(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vector(model, weights):
    with torch.no_grad():
        vector_to_parameters(weights.detach().clone(), model.parameters())


@torch.no_grad()
def metrics(model, data, beta=0.5, features=None):
    model.eval()
    x = data.x if features is None else data.x[:, features]
    prediction = model(x).flatten()
    error = prediction - data.y
    if not torch.isfinite(error).all():
        raise FloatingPointError("Nonfinite predictions; inspect local learning rate")
    groups = {str(int(k)): float(error[data.groups == k].abs().mean())
              for k in data.groups.unique(sorted=True)}
    group_mse = {str(int(k)): float(error[data.groups == k].square().mean())
                 for k in data.groups.unique(sorted=True)}
    mae = float(error.abs().mean())
    group_mae = sum(groups.values()) / len(groups)
    denominator = float(((data.y - data.y.mean()) ** 2).sum())
    return {"mse": float(error.square().mean()), "mae": mae, "rmse": float(error.square().mean().sqrt()),
            "r2": 1 - float(error.square().sum()) / denominator if denominator > 0 else None,
            "group_mae": groups, "macro_mae": group_mae, "worst_group_mae": max(groups.values()),
            "group_mse": group_mse, "group_rmse": {k: v**0.5 for k, v in group_mse.items()},
            "group_count": {str(int(k)): int((data.groups == k).sum()) for k in data.groups.unique(sorted=True)},
            "objective": (1 - beta) * mae + beta * group_mae}
