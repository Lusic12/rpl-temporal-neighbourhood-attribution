"""Neural baselines that never look at neighbours."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Current window of the node only."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, x, *_, **__):
        return self.net(x)


class GRU(nn.Module):
    """Causal history of the node; left padding is skipped through the mask."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.cell = nn.GRUCell(in_dim, hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, num_classes))

    def forward(self, x, edge_index=None, edge_attr=None, edge_type=None, x_seq=None, seq_mask=None, **_):
        if x_seq is None:
            x_seq = x.unsqueeze(1)
            seq_mask = torch.ones(x_seq.shape[:2], dtype=torch.bool, device=x.device)
        state = x_seq.new_zeros(x_seq.size(0), self.cell.hidden_size)
        for t in range(x_seq.size(1)):
            state = torch.where(seq_mask[:, t].unsqueeze(-1), self.cell(x_seq[:, t], state), state)
        return self.head(state)
