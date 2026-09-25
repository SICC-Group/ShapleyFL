"""Sequential feature-set construction. Only the terminal subset is evaluated."""
import numpy as np
import torch


def subset_reward(error, reference, count, total, tolerance, quality_weight):
    violation = max(0.0, error / max(reference, 1e-12) - (1+tolerance))
    return -count / total - quality_weight * violation


def choose_smallest(candidates, reference, tolerance):
    """The all-feature reference guarantees a feasible fallback."""
    feasible = [c for c in candidates if c["objective"] <= reference * (1+tolerance) + 1e-12]
    if not feasible:
        raise ValueError("No feasible candidate; include the reference candidate")
    return min(feasible, key=lambda c: (len(c["features"]), c["objective"], tuple(c["features"])))


class FeatureSearchEnv:
    def __init__(self, candidates, total_features, evaluator, reference_error,
                 max_features=32, min_features=1, tolerance=0.05, quality_weight=10.0):
        self.candidates = list(candidates)
        self.total = total_features
        self.evaluate = evaluator
        self.reference = reference_error
        self.maximum = min(max_features, len(candidates))
        self.minimum = min_features
        self.tolerance, self.quality_weight = tolerance, quality_weight
        if not 1 <= self.minimum <= self.maximum or reference_error < 0:
            raise ValueError("Invalid feature limits or reference error")
        if not np.isfinite(reference_error) or tolerance < 0 or quality_weight <= 0:
            raise ValueError("Invalid reward parameters")
        self.stop = len(candidates)
        self.observation_size = len(candidates) + 1

    def reset(self):
        self.selected = np.zeros(len(self.candidates), dtype=bool)
        self.done = False
        return self.observation()

    def observation(self):
        return torch.tensor(np.r_[self.selected.astype(float), self.selected.sum()/self.maximum], dtype=torch.float32)

    @property
    def action_mask(self):
        return torch.tensor(np.r_[~self.selected, self.selected.sum() >= self.minimum])

    def step(self, action):
        if self.done or not 0 <= action <= self.stop or not self.action_mask[action]:
            raise ValueError("Invalid feature action, duplicate feature, or completed episode")
        if action != self.stop:
            self.selected[action] = True
        self.done = action == self.stop or self.selected.sum() == self.maximum
        reward, info = 0.0, None
        if self.done:
            features = sorted(self.candidates[i] for i in np.flatnonzero(self.selected))
            score = self.evaluate(features)
            reward = subset_reward(score["objective"], self.reference, len(features), self.total,
                                   self.tolerance, self.quality_weight)
            info = {**score, "reward": reward,
                    "feasible": score["objective"] <= self.reference*(1+self.tolerance)}
        return self.observation(), reward, self.done, info
