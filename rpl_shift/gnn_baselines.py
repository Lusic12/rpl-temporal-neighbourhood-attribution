"""Standard graph baselines for node classification, in plain PyTorch.

GCN, GAT, GATv2 and GraphSAGE as used in graph-based intrusion detection.
Each reads the current window of the nodes and two rounds of message passing
over the observed relations, treated as undirected, plus self loops. Numeric
edge descriptors are masked in the protocol, so the edge-feature variants of
these models (for example E-GraphSAGE) reduce to the plain ones here.

``gcn_res`` and ``gat_res`` add a linear skip connection around every layer,
so a node keeps its own representation next to the neighbourhood average.
They test whether the low scores of GCN and GAT on dense graphs come from
diluting a node's own evidence (Proposition 4 of the paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import segment_softmax

GNN_ARCHS = ("gcn", "gat", "gatv2", "sage", "gcn_res", "gat_res")


def undirected(edge_index: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Observed relations in both directions plus exactly one self loop per node."""
    src, dst = edge_index
    keep = src != dst
    loops = torch.arange(n, device=edge_index.device)
    return torch.cat([src[keep], dst[keep], loops]), torch.cat([dst[keep], src[keep], loops])


class GCNLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, src, dst):
        n = h.size(0)
        deg = torch.zeros(n, device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
        norm = deg[src].rsqrt() * deg[dst].rsqrt()
        z = self.lin(h)
        return torch.zeros_like(z).index_add_(0, dst, norm.unsqueeze(-1) * z[src])


class SAGELayer(nn.Module):
    """Mean aggregation over neighbours, concatenated with the node itself."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)

    def forward(self, h, src, dst):
        nb = src != dst
        s, d = src[nb], dst[nb]
        total = torch.zeros_like(h).index_add_(0, d, h[s])
        count = torch.zeros(h.size(0), device=h.device).index_add_(0, d, torch.ones_like(d, dtype=h.dtype))
        return self.lin(torch.cat([h, total / count.clamp_min(1).unsqueeze(-1)], dim=-1))


class AttentionLayer(nn.Module):
    """GAT (static attention) or GATv2 (dynamic attention), multi-head."""

    def __init__(self, d_in: int, d_out: int, heads: int, v2: bool, concat: bool, dropout: float):
        super().__init__()
        self.heads, self.d, self.v2, self.concat = heads, d_out, v2, concat
        if v2:
            self.w_src = nn.Linear(d_in, heads * d_out)
            self.w_dst = nn.Linear(d_in, heads * d_out)
        else:
            self.w = nn.Linear(d_in, heads * d_out, bias=False)
            self.a_src = nn.Parameter(torch.empty(heads, d_out))
            self.a_dst = nn.Parameter(torch.empty(heads, d_out))
            nn.init.xavier_uniform_(self.a_src)
            nn.init.xavier_uniform_(self.a_dst)
        self.a = nn.Parameter(torch.empty(heads, d_out))
        nn.init.xavier_uniform_(self.a)
        self.bias = nn.Parameter(torch.zeros(heads * d_out if concat else d_out))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst):
        n, H, D = h.size(0), self.heads, self.d
        if self.v2:  # a^T LeakyReLU(W_s h_j + W_d h_i): the ranking depends on both ends
            xs, xd = self.w_src(h).view(n, H, D), self.w_dst(h).view(n, H, D)
            score = (F.leaky_relu(xs[src] + xd[dst], 0.2) * self.a).sum(-1)
            value = xs[src]
        else:  # LeakyReLU(a_s^T W h_j + a_d^T W h_i)
            x = self.w(h).view(n, H, D)
            score = F.leaky_relu((x[src] * self.a_src).sum(-1) + (x[dst] * self.a_dst).sum(-1), 0.2)
            value = x[src]
        alpha = torch.stack([segment_softmax(score[:, k], dst, n) for k in range(H)], dim=1)
        out = torch.zeros(n, H, D, device=h.device, dtype=h.dtype)
        out.index_add_(0, dst, self.drop(alpha).unsqueeze(-1) * value)
        out = out.reshape(n, H * D) if self.concat else out.mean(1)
        return out + self.bias


class GNNBaseline(nn.Module):
    def __init__(self, arch: str, in_dim: int, num_classes: int, hidden: int = 64, heads: int = 4,
                 dropout: float = 0.3, num_layers: int = 2):
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError("num_layers must be 1 or 2")
        if arch not in GNN_ARCHS:
            raise ValueError(f"arch must be one of {GNN_ARCHS}")
        self.residual = arch.endswith("_res")
        arch = arch.removesuffix("_res")
        if arch in ("gat", "gatv2"):
            v2 = arch == "gatv2"
            self.layers = nn.ModuleList([AttentionLayer(in_dim, hidden, heads, v2, True, dropout),
                                         AttentionLayer(hidden * heads, hidden, 1, v2, False, dropout)])
        else:
            cls = GCNLayer if arch == "gcn" else SAGELayer
            self.layers = nn.ModuleList([cls(in_dim, hidden), cls(hidden, hidden)])
        if self.residual:
            dims = [in_dim, hidden * heads, hidden] if arch in ("gat", "gatv2") else [in_dim, hidden, hidden]
            self.skips = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(2)])
        if num_layers == 1:
            self.layers = nn.ModuleList([self.layers[0]])
            if arch in ("gat", "gatv2"):
                # A one-layer attention encoder must emit hidden channels for the classifier.
                self.layers[0] = AttentionLayer(in_dim, hidden, 1, arch == "gatv2", False, dropout)
            if self.residual:
                self.skips = nn.ModuleList([nn.Linear(in_dim, hidden, bias=False)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, num_classes))

    def forward(self, x, edge_index, *_, **__):
        src, dst = undirected(edge_index, x.size(0))
        h = x
        for i, layer in enumerate(self.layers):
            out = layer(h, src, dst)
            if self.residual:
                out = out + self.skips[i](h)
            h = self.drop(F.elu(out))
        return self.head(h)


class GraphSAGEGRU(nn.Module):
    """Encode each node's causal history, then apply two GraphSAGE layers."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.cell = nn.GRUCell(in_dim, hidden)
        self.layers = nn.ModuleList([SAGELayer(hidden, hidden), SAGELayer(hidden, hidden)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, num_classes))

    def forward(self, x, edge_index, edge_attr=None, edge_type=None, x_seq=None,
                seq_mask=None, **_):
        if x_seq is None:
            x_seq = x.unsqueeze(1)
            seq_mask = torch.ones(x_seq.shape[:2], dtype=torch.bool, device=x.device)
        h = x_seq.new_zeros(x_seq.size(0), self.cell.hidden_size)
        for t in range(x_seq.size(1)):
            updated = self.cell(x_seq[:, t], h)
            h = torch.where(seq_mask[:, t].unsqueeze(-1), updated, h)
        src, dst = undirected(edge_index, x.size(0))
        for layer in self.layers:
            h = self.drop(F.elu(layer(h, src, dst)))
        return self.head(h)


class LaggedGraphSAGE(GNNBaseline):
    """Same two GraphSAGE layers, with causal own-node lag concatenation."""

    def __init__(self, in_dim, num_classes, history=8, dropout=0.3, num_layers=2):
        super().__init__("sage", in_dim * history, num_classes, dropout=dropout, num_layers=num_layers)
        self.history = history

    def forward(self, x, edge_index, edge_attr=None, x_seq=None, seq_mask=None, **kwargs):
        if x_seq is None or x_seq.size(1) != self.history:
            raise ValueError("LaggedGraphSAGE requires the configured causal history")
        # Padding is zero in the same transformed input space used by tree lags.
        own = (x_seq * seq_mask.unsqueeze(-1)).flip(1).reshape(x.size(0), -1)
        return super().forward(own, edge_index)

class LaggedGATv2(GNNBaseline):
    """GATv2 over current edges and each endpoint's masked causal lags.

    This is a lag-concatenation baseline, not recurrence or a history of
    past adjacency matrices. One/two layers expose one/two-hop context.
    """
    def __init__(self, in_dim, num_classes, history=8, dropout=0.3, num_layers=1):
        super().__init__("gatv2", in_dim * history, num_classes, dropout=dropout, num_layers=num_layers)
        self.history = history

    def forward(self, x, edge_index, edge_attr=None, x_seq=None, seq_mask=None, **kwargs):
        if x_seq is None or seq_mask is None or x_seq.size(1) != self.history:
            raise ValueError("LaggedGATv2 requires matching masked causal history")
        own = (x_seq * seq_mask.unsqueeze(-1)).flip(1).reshape(x.size(0), -1)
        return super().forward(own, edge_index)
