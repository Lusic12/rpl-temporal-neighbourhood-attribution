"""The training recipe of the group's earlier DirectionalGate runs.

Ported from ``gat_ids/src/utils`` (``losses.py``, ``engine.py``) and the loop in
``scripts/benchmark_directional_performance.py`` of the earlier repository:
class-balanced focal loss with label smoothing and a capped weight ratio,
warm-up followed by cosine decay, and an exponential moving average of the
weights that is the model evaluated and saved.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ORIGINAL = dict(batch_size=32, lr=2e-3, weight_decay=5e-4, warmup_epochs=6, min_lr_ratio=0.05,
                ema_decay=0.995, focal_gamma=1.0, cb_beta=0.9999, label_smoothing=0.05, weight_cap=3.0)


def class_balanced_weights(counts: torch.Tensor, beta: float, cap: float) -> torch.Tensor:
    counts = counts.clamp_min(1.0).double()
    effective = (1.0 - torch.pow(torch.tensor(beta, dtype=torch.double), counts)) / (1.0 - beta)
    w = 1.0 / effective
    if cap and cap > 0:
        w = torch.clamp(w, min=w.min(), max=w.min() * float(cap))
    return (w / w.mean()).float()


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, counts: torch.Tensor, beta: float, gamma: float, label_smoothing: float, cap: float, decoupled: bool = False):
        super().__init__()
        self.register_buffer("weight", class_balanced_weights(counts, beta, cap))
        self.gamma, self.ls = gamma, float(label_smoothing)
        self.decoupled = decoupled

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        if self.ls > 0:
            soft = torch.full_like(logp, self.ls / (logits.size(1) - 1))
            soft.scatter_(1, target.unsqueeze(1), 1.0 - self.ls)
            ce = -(soft * logp).sum(dim=1) * self.weight[target]
        else:
            ce = F.nll_loss(logp, target, weight=self.weight, reduction="none")
        if self.decoupled:
            # ce currently includes w_y; remove it for modulation, keep weighting outside.
            base_ce = ce / self.weight[target]
            pt = torch.exp(-base_ce.clamp(max=20))
        else:
            pt = torch.exp(-ce.clamp(max=20))
        return (((1 - pt) ** self.gamma) * ce).mean()


def warmup_cosine(epoch: int, epochs: int, warmup: int, minimum: float) -> float:
    """Learning-rate factor for a zero-based epoch."""
    if epoch < warmup:
        return (epoch + 1) / max(warmup, 1)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(epochs - warmup, 1)))


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()
