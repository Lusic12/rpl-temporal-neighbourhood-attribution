"""Controls that change the information a model receives, not the model.

``rewire`` replaces the observed relations of every window graph by a random
graph with the same degrees, so a gain that survives rewiring cannot be
credited to who is actually connected to whom. In dense windows few swaps are
possible, so ``permute`` adds a stronger control: the same edge structure on
randomly relabelled nodes, which keeps the degree distribution of the window
but not which node holds which degree. ``neighbour_summary`` gives a
tree neighbourhood features without learned message passing. A cross-family
score difference can also reflect history access, summary compression, receptive
field and training choices; it does not isolate message passing.
"""
from __future__ import annotations

import torch

from iotj_data.loader import Graph

OBSERVED, SELF_LOOP = 0, 1


def rewire_edges(edge_index: torch.Tensor, edge_type: torch.Tensor, n: int,
                 gen: torch.Generator, swaps_per_edge: int = 10) -> torch.Tensor:
    """Degree-preserving rewiring by repeated swaps {a,b}, {c,d} => {a,d}, {c,b}.

    Relations stored in one direction and relations stored in both directions
    are swapped separately: a one-way a->b only with another one-way c->d
    (giving a->d, c->b), a two-way pair only with another two-way pair. Every
    node therefore keeps its in-degree, its out-degree and its number of
    two-way relations. A swap is refused if it would create a self loop or a
    pair that already exists, so the result stays a simple graph. Self loops
    are kept as they are.
    """
    keep = edge_type == OBSERVED
    directed = [tuple(e) for e in edge_index[:, keep].t().tolist()]
    stored = set(directed)
    one_way = [e for e in directed if (e[1], e[0]) not in stored]
    two_way = sorted({tuple(sorted(e)) for e in directed if (e[1], e[0]) in stored})
    present = {frozenset(e) for e in directed}
    for edges in (one_way, two_way):
        m = len(edges)
        if m < 2:
            continue
        for i, j in torch.randint(0, m, (swaps_per_edge * m, 2), generator=gen).tolist():
            (a, b), (c, d) = edges[i], edges[j]
            new1, new2 = frozenset((a, d)), frozenset((c, b))
            if i == j or a == d or c == b or new1 == new2 or new1 in present or new2 in present:
                continue
            present -= {frozenset((a, b)), frozenset((c, d))}
            present |= {new1, new2}
            edges[i], edges[j] = (a, d), (c, b)
    rewired = one_way + [e for a, b in two_way for e in ((a, b), (b, a))]
    loops = edge_index[:, ~keep]
    new = torch.tensor(rewired, dtype=edge_index.dtype).reshape(-1, 2).t()
    return torch.cat([new, loops], dim=1)


def _edge_type_for(edge_index: torch.Tensor) -> torch.Tensor:
    return (edge_index[0] == edge_index[1]).long()


def permute_edges(edge_index: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    """Move the edge structure onto a random relabelling of the nodes."""
    perm = torch.randperm(n, generator=gen).to(edge_index.device)
    return perm[edge_index]


def changed_fraction(before: list[Graph], after: list[Graph]) -> float:
    """Share of observed relations (as unordered pairs) that no longer exist."""
    total = gone = 0
    for g, h in zip(before, after):
        a = {frozenset(p) for p in g.edge_index[:, g.edge_type == OBSERVED].t().tolist()}
        b = {frozenset(p) for p in h.edge_index[:, h.edge_type == OBSERVED].t().tolist()}
        total, gone = total + len(a), gone + len(a - b)
    return gone / total if total else 0.0


def rewire(graphs: list[Graph], seed: int, how: str = "rewired") -> list[Graph]:
    """Replace each graph's relations once, with a generator seeded by the graph's
    pool index. ``how`` is "rewired" (same degrees) or "permuted" (same structure
    on relabelled nodes).

    The same window gets the same random graph in every run and every epoch,
    so the control is a fixed alternative topology, not noise added per batch.
    """
    if how not in ("rewired", "permuted"):
        raise ValueError("how must be 'rewired' or 'permuted'")
    out = []
    for g in graphs:
        gen = torch.Generator().manual_seed(seed * 1_000_003 + g.pool_index)
        fields = {k: getattr(g, k) for k in Graph.__slots__}
        if how == "rewired":
            fields["edge_index"] = rewire_edges(g.edge_index, g.edge_type, g.num_nodes, gen)
        else:
            fields["edge_index"] = permute_edges(g.edge_index, g.num_nodes, gen)
        fields["edge_type"] = _edge_type_for(fields["edge_index"])
        out.append(Graph(**fields))
    return out


def neighbour_summary(g: Graph, deduplicate: bool = False) -> torch.Tensor:
    """Per node: mean and max of the current window over its one-hop neighbours,
    its own value minus that mean, and its number of neighbours.

    Relations are read in both directions, as in the graph models; a node
    without neighbours gets zeros and degree 0.
    """
    keep = g.edge_type == OBSERVED
    a, b = g.edge_index[0, keep], g.edge_index[1, keep]
    src, dst = torch.cat([a, b]), torch.cat([b, a])
    if deduplicate and src.numel():
        pairs = torch.unique(torch.stack([src, dst]), dim=1)
        src, dst = pairs
    x, n = g.x, g.num_nodes
    degree = torch.zeros(n).index_add_(0, dst, torch.ones(dst.numel()))
    total = torch.zeros_like(x).index_add_(0, dst, x[src])
    mean = total / degree.clamp_min(1.0).unsqueeze(-1)
    top = torch.full_like(x, float("-inf")).scatter_reduce(0, dst.unsqueeze(-1).expand(-1, x.size(1)), x[src],
                                                           reduce="amax", include_self=True)
    top = torch.where(degree.unsqueeze(-1) > 0, top, torch.zeros_like(top))
    diff = torch.where(degree.unsqueeze(-1) > 0, x - mean, torch.zeros_like(x))
    return torch.cat([mean, top, diff, degree.unsqueeze(-1)], dim=1)
