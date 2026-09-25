"""Shared deterministic actor, centralized Q critic and replay updates."""
from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SharedActor(nn.Module):
    """Map one client's state to category offsets ``delta``."""

    def __init__(self, state_size: int, categories: int, hidden: int = 64):
        super().__init__()
        self.categories = categories
        self.encoder = nn.Sequential(
            nn.Linear(state_size, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.output = nn.Linear(hidden, categories)

    def forward(self, states):
        return self.output(self.encoder(states))


class CentralizedQCritic(nn.Module):
    """Evaluate the joint state/action of all clients."""

    def __init__(self, agents: int, state_size: int, categories: int, hidden: int = 128):
        super().__init__()
        self.agents = agents
        self.state_size = state_size
        self.categories = categories
        input_size = agents * (state_size + categories)
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, states, actions):
        if states.ndim != 3 or actions.ndim != 3:
            raise ValueError("Centralized critic expects [batch, agents, features] tensors")
        x = torch.cat((states, actions), dim=-1).flatten(start_dim=1)
        return self.network(x).squeeze(-1)


class SamplingActorCritic(nn.Module):
    """Container for online/target shared actors and centralized critics."""

    def __init__(self, agents: int, state_size: int, categories: int,
                 actor_hidden: int = 64, critic_hidden: int = 128,
                 target_tau: float = 0.01, forced_action=(0.0, 0.0, 0.0, 1.0)):
        super().__init__()
        if categories != 4 or tuple(forced_action) != (0.0, 0.0, 0.0, 1.0):
            raise ValueError("The current experiment requires four categories and forced action [0,0,0,1]")
        self.agents, self.state_size, self.categories = agents, state_size, categories
        self.target_tau = target_tau
        self.forced_action = torch.tensor(forced_action, dtype=torch.float32)
        self.actor = SharedActor(state_size, categories, actor_hidden)
        self.target_actor = SharedActor(state_size, categories, actor_hidden)
        self.critic = CentralizedQCritic(agents, state_size, categories, critic_hidden)
        self.target_critic = CentralizedQCritic(agents, state_size, categories, critic_hidden)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        for parameter in self.target_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)

    def action_from_delta(self, delta, q, byzantine=None):
        """Convert offsets to valid probabilities and force Byzantine actions."""
        squeezed = delta.ndim == 2
        if squeezed:
            delta = delta.unsqueeze(0)
            q = q.unsqueeze(0)
        q = q.to(delta.device, dtype=delta.dtype).clamp_min(1e-8)
        probabilities = torch.softmax(torch.log(q) + delta, dim=-1)
        if byzantine:
            forced = self.forced_action.to(delta.device, dtype=delta.dtype)
            mask = torch.zeros(probabilities.shape[:-1], dtype=torch.bool, device=delta.device)
            mask[:, list(byzantine)] = True
            probabilities = torch.where(mask.unsqueeze(-1), forced.view(1, 1, -1), probabilities)
        return probabilities.squeeze(0) if squeezed else probabilities

    @torch.no_grad()
    def act(self, states, q, byzantine=None, deterministic=False, noise_scale=0.0):
        states = states.float()
        delta = self.actor(states)
        if not deterministic and noise_scale > 0:
            delta = delta + torch.randn_like(delta) * noise_scale
        actions = self.action_from_delta(delta, q, byzantine)
        return actions, delta

    @torch.no_grad()
    def target_actions(self, next_states, q, byzantine=None):
        delta = self.target_actor(next_states.float())
        return self.action_from_delta(delta, q, byzantine)

    @torch.no_grad()
    def soft_update(self):
        tau = self.target_tau
        for target, source in zip(self.target_actor.parameters(), self.actor.parameters()):
            target.mul_(1.0 - tau).add_(source, alpha=tau)
        for target, source in zip(self.target_critic.parameters(), self.critic.parameters()):
            target.mul_(1.0 - tau).add_(source, alpha=tau)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self.items = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, transition):
        self.items.append(transition)

    def sample(self, size: int):
        return self.rng.sample(self.items, size)

    def __len__(self):
        return len(self.items)


class SamplingTrainer:
    """Replay minibatch update, called only after a complete FL episode."""

    def __init__(self, policy: SamplingActorCritic, q, byzantine, lr_actor, lr_critic,
                 discount, shapley_aux_weight, shapley_rho, shapley_tau,
                 replay_capacity, replay_batch, replay_warmup, gradient_clip, replay_seed):
        self.policy = policy
        self.q = q.float()
        self.byzantine = tuple(sorted(byzantine))
        self.discount = discount
        self.shapley_aux_weight = shapley_aux_weight
        self.shapley_rho = shapley_rho
        self.shapley_tau = shapley_tau
        self.batch_size = replay_batch
        self.warmup = replay_warmup
        self.gradient_clip = gradient_clip
        self.replay = ReplayBuffer(replay_capacity, replay_seed)
        self.actor_optimizer = torch.optim.Adam(policy.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(policy.critic.parameters(), lr=lr_critic)

    def observe(self, states, actions, reward, next_states, done, shapley):
        self.replay.add((
            states.detach().cpu(), actions.detach().cpu(), float(reward),
            next_states.detach().cpu(), float(done),
            torch.as_tensor(shapley, dtype=torch.float32),
        ))

    def _batch(self):
        records = self.replay.sample(min(self.batch_size, len(self.replay)))
        states, actions, rewards, next_states, dones, shapley = zip(*records)
        return (torch.stack(states), torch.stack(actions),
                torch.tensor(rewards, dtype=torch.float32), torch.stack(next_states),
                torch.tensor(dones, dtype=torch.float32), torch.stack(shapley))

    def update(self):
        if len(self.replay) < self.warmup:
            return {"critic_loss": None, "actor_loss": None, "shapley_loss": None,
                    "q_mean": None, "replay_size": len(self.replay)}
        states, actions, rewards, next_states, dones, shapley = self._batch()
        q = self.q
        with torch.no_grad():
            next_actions = self.policy.target_actions(next_states, q, self.byzantine)
            target_q = self.policy.target_critic(next_states, next_actions)
            target = rewards + self.discount * (1.0 - dones) * target_q

        current_q = self.policy.critic(states, actions)
        critic_loss = F.mse_loss(current_q, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.gradient_clip)
        self.critic_optimizer.step()

        current_delta = self.policy.actor(states)
        actor_actions = self.policy.action_from_delta(current_delta, q, self.byzantine)
        actor_loss = -self.policy.critic(states, actor_actions).mean()
        standardized = (shapley - shapley.mean(dim=-1, keepdim=True)) / (
            shapley.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-8))
        scale = 1.0 + self.shapley_rho * torch.tanh(standardized / self.shapley_tau)
        shapley_target = scale * current_delta.detach()
        shapley_loss = F.smooth_l1_loss(current_delta, shapley_target)
        total_actor_loss = actor_loss + self.shapley_aux_weight * shapley_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        total_actor_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.gradient_clip)
        self.actor_optimizer.step()
        self.policy.soft_update()
        return {"critic_loss": float(critic_loss.detach()),
                "actor_loss": float(actor_loss.detach()),
                "shapley_loss": float(shapley_loss.detach()),
                "q_mean": float(current_q.detach().mean()),
                "replay_size": len(self.replay)}
