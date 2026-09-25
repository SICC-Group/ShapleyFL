"""One categorical feature/STOP actor, a critic, and PPO over multiple episodes."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, observations, actions, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(observations, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, actions)
        self.critic = nn.Linear(hidden, 1)
        # Without this initialization, STOP among ~100 actions is rarely explored.
        with torch.no_grad():
            self.actor.bias[-1] = math.log(max(1, (actions-1)/9))

    def forward(self, observations, masks):
        encoded = self.encoder(observations)
        logits = self.actor(encoded).masked_fill(~masks, -1e9)
        return Categorical(logits=logits), self.critic(encoded).squeeze(-1)

    @torch.no_grad()
    def act(self, observation, mask):
        distribution, value = self(observation.unsqueeze(0), mask.unsqueeze(0))
        action = distribution.sample()
        return action[0], distribution.log_prob(action)[0], value[0]


def returns(rewards):
    # Undiscounted complete-episode returns; no bootstrap across subset resets.
    return torch.flip(torch.cumsum(torch.flip(rewards, [0]), dim=0), [0])


class PPO:
    def __init__(self, policy, lr=3e-4, epochs=4, minibatch=64, clip=0.2, entropy=0.01):
        self.policy, self.epochs, self.minibatch = policy, epochs, minibatch
        self.clip, self.entropy = clip, entropy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    def update(self, episodes):
        # Batch complete subset episodes so reward magnitude differences survive
        # advantage normalization; do not normalize each sparse-reward episode.
        transitions, targets = [], []
        for trajectory in episodes:
            transitions.extend(trajectory)
            targets.append(returns(torch.tensor([t[-1] for t in trajectory], dtype=torch.float32)))
        observations, masks, actions, log_probs, values, _ = zip(*transitions)
        observations, masks, actions = map(torch.stack, (observations, masks, actions))
        old_log_probs, values = torch.stack(log_probs), torch.stack(values)
        target = torch.cat(targets)
        advantage = target-values
        advantage = (advantage-advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
        losses = []
        for _ in range(self.epochs):
            for batch in torch.randperm(len(transitions)).split(self.minibatch):
                distribution, prediction = self.policy(observations[batch], masks[batch])
                ratio = (distribution.log_prob(actions[batch])-old_log_probs[batch]).exp()
                surrogate = torch.minimum(ratio*advantage[batch], ratio.clamp(1-self.clip, 1+self.clip)*advantage[batch])
                actor_loss = -surrogate.mean()
                critic_loss = (prediction-target[batch]).square().mean()
                entropy = distribution.entropy().mean()
                loss = actor_loss + 0.5*critic_loss - self.entropy*entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                losses.append([float(actor_loss.detach()), float(critic_loss.detach()), float(entropy.detach())])
        return dict(zip(("actor_loss", "critic_loss", "entropy"), np.mean(losses, axis=0).tolist()))
