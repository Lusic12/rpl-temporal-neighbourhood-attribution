"""DirectionalGate, the group's earlier model, kept as a baseline.

Copied without functional change from ``gat_ids/src/models`` of the
GAT-IDS-in-RPL-based-IoT repository (``temporal_rpl_directional.py``, with the
pieces it imports from ``temporal_rpl_local.py`` and ``edge_gat.py``), so the
checkpoints trained there load here. ``rpl_shift.check_directional_gate``
verifies that on the server.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DyT(nn.Module):
    """Dynamic Tanh: gamma * tanh(alpha * x) + beta."""
    def __init__(self, num_features: int, alpha_init: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        return self.gamma * torch.tanh(self.alpha * x) + self.beta


def _segment_softmax(logits: torch.Tensor, group: torch.Tensor, n_groups: int):
    maximum = torch.full((n_groups,), float("-inf"), device=logits.device,
                         dtype=logits.dtype)
    maximum.scatter_reduce_(0, group, logits, reduce="amax", include_self=True)
    exp = torch.exp(logits - maximum[group])
    denom = torch.zeros(n_groups, device=logits.device, dtype=logits.dtype)
    denom.index_add_(0, group, exp)
    return exp / denom[group].clamp_min(1e-12)


class CausalSelectiveSSM(nn.Module):
    """Small selective state-space scan used when mamba_ssm is unavailable."""
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.select = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.log_a = nn.Parameter(torch.zeros(hidden_dim))
        self.skip = nn.Parameter(torch.ones(hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x_seq: [nodes, time, features]; mask distinguishes left padding from
        # an actual all-zero measurement.
        u = F.silu(self.in_proj(x_seq))
        state = torch.zeros_like(u[:, 0])
        out = torch.zeros_like(u[:, 0])
        a = torch.exp(self.log_a).unsqueeze(0)
        for t in range(u.size(1)):
            b, c, dt, gate = self.select(u[:, t]).chunk(4, dim=-1)
            decay = torch.exp(-F.softplus(dt) * a)
            proposed = decay * state + (1.0 - decay) * (torch.tanh(b) * u[:, t])
            valid = mask[:, t].unsqueeze(-1)
            state = torch.where(valid, proposed, state)
            emitted = torch.sigmoid(gate) * (torch.tanh(c) * state + self.skip * u[:, t])
            out = torch.where(valid, emitted, out)
        return self.drop(self.norm(out))


CHILD_TO_PARENT = 0
PARENT_TO_CHILD = 1
SELF = 2
NUM_RELATIONS = 3


class DirectionalGatedAttention(nn.Module):
    """One-hop edge attention with an interaction-dependent edge-use gate."""

    def __init__(self, hidden_dim, edge_dim, relation_dim, dropout, use_dyt):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_encoder = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim + relation_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, hidden_dim), nn.ELU())
        self.score = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 1))
        self.edge_gate = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 1))
        self.value = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = DyT(hidden_dim) if use_dyt else nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _make_message_directions(edge_index, edge_attr, edge_type):
        """Add reverse *messages* only for observed child->parent edges."""
        forward = edge_type == CHILD_TO_PARENT
        rev_index = edge_index[:, forward].flip(0)
        rev_attr = edge_attr[forward]
        rev_type = torch.full((int(forward.sum()),), PARENT_TO_CHILD,
                              dtype=edge_type.dtype, device=edge_type.device)
        # Self loops remain self loops; no synthetic traffic edge is introduced.
        mapped_type = torch.where(edge_type == 1,
                                  torch.full_like(edge_type, SELF), edge_type)
        return (torch.cat([edge_index, rev_index], dim=1),
                torch.cat([edge_attr, rev_attr], dim=0),
                torch.cat([mapped_type, rev_type], dim=0))

    def forward(self, h, edge_index, edge_attr, edge_type, relation_emb):
        edge_index, edge_attr, edge_type = self._make_message_directions(
            edge_index, edge_attr, edge_type)
        src, dst = edge_index
        n = h.size(0)
        typ = edge_type.clamp(0, NUM_RELATIONS - 1).long()
        relation = self.edge_encoder(torch.cat(
            [h[dst], h[src], edge_attr, relation_emb(typ)], dim=-1))
        pair = torch.cat([h[dst], h[src], relation], dim=-1)
        score = self.score(pair).squeeze(-1)
        use = torch.sigmoid(self.edge_gate(pair)).squeeze(-1)
        group = dst * NUM_RELATIONS + typ
        alpha = _segment_softmax(score, group, n * NUM_RELATIONS)
        value = self.value(torch.cat([h[src], edge_attr], dim=-1))
        messages = torch.zeros(n * NUM_RELATIONS, self.hidden_dim,
                               device=h.device, dtype=h.dtype)
        messages.index_add_(0, group, alpha[:, None] * use[:, None] * value)
        messages = messages.view(n, NUM_RELATIONS, self.hidden_dim)
        available = torch.zeros(n * NUM_RELATIONS, dtype=torch.bool, device=h.device)
        available[group.unique()] = True
        # Relation mixing is still node-conditioned, while edge_use is pairwise.
        role_logits = torch.zeros(n * NUM_RELATIONS, device=h.device)
        role_logits = role_logits.view(n, NUM_RELATIONS)
        role_logits[available.view(n, NUM_RELATIONS)] = 0.0
        role_weights = torch.softmax(role_logits.masked_fill(
            ~available.view(n, NUM_RELATIONS), -1e4), dim=-1).unsqueeze(-1)
        aggregate = (role_weights * messages).sum(dim=1)
        return self.drop(self.norm(h + self.out(aggregate))), aggregate


class TemporalRPLDirectionalGate(nn.Module):
    """Temporal branch plus bidirectional gated local graph residual."""

    uses_edge_type = True
    needs_temporal_sequence = True

    def __init__(self, in_dim, edge_dim, num_classes, hidden_dim=48,
                 relation_dim=12, out_dim=32, dropout=.3, clf_hidden=128,
                 use_dyt=True, verbose=True):
        super().__init__()
        self.temporal = CausalSelectiveSSM(in_dim, hidden_dim, dropout)
        self.current = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ELU())
        self.fuse = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ELU())
        self.relation_emb = nn.Embedding(NUM_RELATIONS, relation_dim)
        self.local = DirectionalGatedAttention(hidden_dim, edge_dim, relation_dim,
                                               dropout, use_dyt)
        self.base_out = nn.Sequential(nn.Linear(hidden_dim, out_dim), nn.ELU())
        self.delta_out = nn.Sequential(nn.Linear(hidden_dim, out_dim), nn.ELU())
        self.base_cls = nn.Sequential(nn.Linear(out_dim, clf_hidden), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(clf_hidden, num_classes))
        self.delta_cls = nn.Sequential(nn.Linear(out_dim, clf_hidden), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(clf_hidden, num_classes))
        self.graph_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, 1))
        if verbose:
            print(f"  Temporal-RPL-Directional-Gate: {self.count_parameters():,} parameters")

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, edge_index, edge_attr, edge_type=None, x_seq=None,
                seq_mask=None, return_feat=False, **_):
        if x_seq is None:
            x_seq = x.unsqueeze(1)
        if seq_mask is None:
            seq_mask = torch.ones(x_seq.shape[:2], dtype=torch.bool, device=x.device)
        if edge_type is None:
            edge_type = torch.full((edge_index.size(1),), SELF,
                                   dtype=torch.long, device=x.device)
        h = self.fuse(torch.cat([self.temporal(x_seq, seq_mask), self.current(x)], -1))
        h_graph, _ = self.local(h, edge_index, edge_attr, edge_type, self.relation_emb)
        delta_h = h_graph - h
        base_z = self.base_out(h)
        delta_z = self.delta_out(delta_h)
        base_logits = self.base_cls(base_z)
        delta_logits = self.delta_cls(delta_z)
        gamma = torch.sigmoid(self.graph_gate(torch.cat([h, delta_h], dim=-1)))
        logits = base_logits + gamma * delta_logits
        if return_feat:
            return logits, base_z + gamma * delta_z
        return logits
