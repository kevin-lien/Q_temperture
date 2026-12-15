"""EXP_B1 student-only twin critics. All mutable CUDA graph inputs stay in place."""
from copy import deepcopy

import torch
from torch.nn import functional as F


class IndependentCritic:
    def __init__(self, assisted, mix):
        # Paired initialization without advancing the RNG of the original agent.
        self.online = deepcopy(assisted)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.mix = mix
        device = next(assisted.parameters()).device
        self.alpha = torch.zeros((), device=device)
        self.loss_value = torch.zeros_like(self.alpha)
        self.gap = torch.zeros_like(self.alpha)
        self.updates = torch.zeros((), device=device, dtype=torch.long)

    @torch.no_grad()
    def bootstrap(self, next_obs, next_act, reward, discount):
        return reward + discount * self.target.min_q(next_obs, next_act)

    def loss(self, obs, act, target):
        q1, q2 = self.online(obs, act)
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.loss_value.copy_(loss.detach())
        self.updates.add_(1)
        return loss

    def actor_q(self, obs, act, assisted_q):
        student_q = self.online.q1(obs, act)
        self.gap.copy_((assisted_q.detach() - student_q.detach()).mean())
        return (1 - self.alpha) * assisted_q + self.alpha * student_q

    def probe(self, success):
        before = self.alpha.item()
        if self.mix:
            self.alpha.mul_(0.8).add_(0.2 * success)
        return {"b1/alpha": before, "b1/next_alpha": self.alpha.item(),
                "b1/gap": self.gap.item(), "b1/loss": self.loss_value.item(),
                "b1/updates": self.updates.item()}
