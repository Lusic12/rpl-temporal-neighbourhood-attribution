"""LocalDeviationNet: classify a node from how it deviates, not from where it sits.

Two references make a node's behaviour comparable across networks:

* its own past. Each history step is paired with its deviation from the
  running mean of the node's earlier observations, and a causal recurrent
  encoder (a Mamba-style selective state-space scan, or a GRU) summarises it.
* its one-hop neighbours. A message carries the difference between the two
  endpoints, so whatever a neighbourhood shares cancels. Messages are pooled
  per relation by attention and, in a second channel, by a degree-scaled mean
  that keeps the neighbour count that a softmax discards.

RPL builds a node's state only from its neighbours' messages, so the protocol's
invariants are constraints on edges; attention over all nodes would add pairs
that share no constraint. Every component can be switched off for ablation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OBSERVED = 0  # edge_type of an observed relation; 1 is the self loop


def segment_softmax(score: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
    top = torch.full((n_groups,), float("-inf"), dtype=score.dtype, device=score.device)
    top = top.scatter_reduce(0, group, score, reduce="amax", include_self=True)
    weight = torch.exp(score - top[group])
    total = torch.zeros(n_groups, dtype=score.dtype, device=score.device).index_add_(0, group, weight)
    return weight / total[group].clamp_min(1e-12)


def deviation_tokens(x_seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the masked sequence and its deviation from the causal running mean.

    The mean at step t uses the valid steps before t only; a node's first
    observation has no reference and gets a zero deviation.
    """
    m = mask.unsqueeze(-1).to(x_seq.dtype)
    x = x_seq * m
    before_sum = torch.cumsum(x, dim=1) - x
    before_count = torch.cumsum(m, dim=1) - m
    deviation = (x - before_sum / before_count.clamp_min(1.0)) * (before_count > 0) * m
    return x, deviation


class SelectiveScan(nn.Module):
    """Causal recurrent encoder over left-padded sequences."""

    def __init__(self, in_dim: int, hidden: int, kind: str, *, clean_select=False, time_aware_dt=False):
        super().__init__()
        self.kind = kind
        self.clean_select, self.time_aware_dt = clean_select, time_aware_dt
        self.in_proj = nn.Linear(in_dim, hidden)
        if kind == "ssm":  # input-dependent decay, as in selective state-space models
            self.select = nn.Linear(hidden, (2 if clean_select else 3) * hidden)
            self.log_rate = nn.Parameter(torch.zeros(hidden))
        elif kind == "gru":
            self.cell = nn.GRUCell(hidden, hidden)
        else:
            raise ValueError("temporal must be 'ssm', 'gru' or 'none'")
        self.norm = nn.LayerNorm(hidden)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, dt_seq=None) -> torch.Tensor:
        u = F.silu(self.in_proj(tokens))
        state = torch.zeros_like(u[:, 0])
        for t in range(u.size(1)):
            if self.kind == "ssm":
                write, step = self.select(u[:, t]).chunk(2 if self.clean_select else 3, dim=-1)[:2]
                step_size = F.softplus(step)
                if self.time_aware_dt:
                    if dt_seq is None:
                        raise ValueError("time-aware recurrence requires dt_seq in recorded window-index units")
                    step_size = step_size * dt_seq[:, t].unsqueeze(-1)
                decay = torch.exp(-step_size * torch.exp(self.log_rate))
                proposed = decay * state + (1.0 - decay) * torch.tanh(write) * u[:, t]
            else:
                proposed = self.cell(u[:, t], state)
            state = torch.where(mask[:, t].unsqueeze(-1), proposed, state)
        return self.norm(state + u[:, -1])


class LocalDeviationNet(nn.Module):
    """
    temporal      "ssm" | "gru" | "none" (current window only)
    relational    "deviation" (messages see h_u - h_v and x_u - x_v) | "concat"
                  (messages see [h_u, h_v] and [x_u, x_v]) | "none" (no neighbours)
    use_absolute  feed raw feature values next to the temporal deviations
    use_deviation feed the temporal deviations next to the raw values; switching
                  it off leaves an absolute-input model with the same encoder
    count_channel add the degree-scaled mean next to the attention mean
    """

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 48, *, temporal: str = "ssm",
                 relational: str = "deviation", use_absolute: bool = True,
                 use_deviation: bool = True, count_channel: bool = True, dropout: float = 0.3,
                 clean_select=False, mask_isolated=False, residual_mode="gated",
                 time_aware_dt=False, nbr_current_only=False):
        super().__init__()
        if relational not in ("deviation", "concat", "none"):
            raise ValueError("relational must be 'deviation', 'concat' or 'none'")
        self.temporal, self.relational = temporal, relational
        if residual_mode not in ("gated", "add", "concat"):
            raise ValueError("Invalid residual_mode")
        self.mask_isolated, self.residual_mode = mask_isolated, residual_mode
        self.time_aware_dt, self.nbr_current_only = time_aware_dt, nbr_current_only
        if not (use_absolute or use_deviation):
            raise ValueError("keep at least one of the absolute values and the deviations")
        self.use_absolute, self.use_deviation, self.count_channel = use_absolute, use_deviation, count_channel
        token_dim = in_dim * (int(use_absolute) + int(use_deviation))
        if temporal == "none":
            self.encoder = nn.Sequential(nn.Linear(token_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden))
        else:
            self.encoder = SelectiveScan(token_dim, hidden, temporal, clean_select=clean_select, time_aware_dt=time_aware_dt)
        if relational != "none":
            pair_dim = hidden + in_dim if relational == "deviation" else 2 * (hidden + in_dim)
            self.relation = nn.Embedding(2, hidden)  # 0: along the observed direction, 1: against it
            self.message = nn.Sequential(nn.Linear(pair_dim + hidden, hidden), nn.ELU(),
                                         nn.Linear(hidden, hidden), nn.ELU())
            self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
            self.merge = nn.Linear(2 * hidden * (2 if count_channel else 1), hidden)
            self.gate = nn.Linear(2 * hidden, 1)
            if residual_mode == "concat":
                self.fusion = nn.Linear(2 * hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(2 * hidden, num_classes))

    def encode(self, x_seq: torch.Tensor, seq_mask: torch.Tensor, dt_seq=None) -> torch.Tensor:
        x, deviation = deviation_tokens(x_seq, seq_mask)
        tokens = torch.cat([t for t, on in ((x, self.use_absolute), (deviation, self.use_deviation)) if on], dim=-1)
        if self.temporal == "none":
            return self.encoder(tokens[:, -1])
        return self.encoder(tokens, seq_mask, dt_seq)

    def neighbours(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor,
                   edge_type: torch.Tensor, source_h=None) -> torch.Tensor:
        keep = edge_type == OBSERVED
        a, b = edge_index[0, keep], edge_index[1, keep]
        src, dst = torch.cat([a, b]), torch.cat([b, a])  # every relation is read from both ends
        rel = torch.cat([torch.zeros_like(a), torch.ones_like(a)])
        n, hidden = h.size(0), h.size(1)
        if src.numel() == 0:
            return torch.zeros_like(h)
        if self.relational == "deviation":
            pair = torch.cat([(source_h if source_h is not None else h)[src] - h[dst], x[src] - x[dst]], dim=-1)
        else:
            pair = torch.cat([(source_h if source_h is not None else h)[src], h[dst], x[src], x[dst]], dim=-1)
        value = self.message(torch.cat([pair, self.relation(rel)], dim=-1))
        group = dst * 2 + rel
        alpha = segment_softmax(self.score(torch.cat([value, h[dst]], dim=-1)).squeeze(-1), group, 2 * n)
        pooled = torch.zeros(2 * n, hidden, dtype=h.dtype, device=h.device)
        channels = [pooled.index_add(0, group, alpha.unsqueeze(-1) * value).view(n, 2 * hidden)]
        if self.count_channel:
            degree = torch.zeros(2 * n, dtype=h.dtype, device=h.device).index_add_(0, group, torch.ones_like(alpha))
            mean = pooled.index_add(0, group, value) / degree.clamp_min(1.0).unsqueeze(-1)
            channels.append((torch.log1p(degree).unsqueeze(-1) * mean).view(n, 2 * hidden))
        context = F.elu(self.merge(torch.cat(channels, dim=-1)))
        if self.mask_isolated:
            has_nbr = torch.zeros(n, device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype)) > 0
            context = context * has_nbr.unsqueeze(-1)
        if self.residual_mode == "add":
            return context
        if self.residual_mode == "concat":
            return self.fusion(torch.cat([h, context], dim=-1)) - h
        return torch.sigmoid(self.gate(torch.cat([h, context], dim=-1))) * context

    def forward(self, x, edge_index, edge_attr=None, edge_type=None, x_seq=None, seq_mask=None, dt_seq=None, **_):
        if x_seq is None:
            x_seq = x.unsqueeze(1)
        if seq_mask is None:
            seq_mask = torch.ones(x_seq.shape[:2], dtype=torch.bool, device=x.device)
        h = self.encode(x_seq, seq_mask, dt_seq)
        if self.relational != "none":
            if edge_type is None:
                edge_type = (edge_index[0] == edge_index[1]).long()
            current_h = self.encode(x_seq[:, -1:], seq_mask[:, -1:],
                                    torch.ones_like(seq_mask[:, -1:], dtype=x_seq.dtype)) if self.nbr_current_only else None
            h = h + self.neighbours(h, x_seq[:, -1], edge_index, edge_type, source_h=current_h)
        return self.head(self.drop(h))
