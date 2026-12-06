"""Three-level data loading for the node-level RPL IDS study.

    from iotj_data import Pool, make_split, make_loaders

    pool = Pool.load("data/pools/radar.pt")
    split = make_split(pool, level=3, fold=4)          # test on layout 105
    train, val, test = make_loaders(split, batch_size=128)
    for batch in train:
        logits = model(batch.x, batch.edge_index, batch.edge_attr,
                       edge_type=batch.edge_type, x_seq=batch.x_seq,
                       seq_mask=batch.seq_mask)

Levels: 1 random windows, 2 chronological, 3 unseen group. ``python -m
iotj_data.report data/pools/*.pt`` prints every split of every pool.
Pools can be reconstructed from released raw data with ``build_pools.py``.
"""
from .loader import (Graph, GraphBatch, SplitData, collate, late_slice, make_loaders,
                     make_split, to_pyg)
from .pool import Pool
from .splits import LevelUnavailable

__all__ = ["Pool", "Graph", "GraphBatch", "SplitData", "LevelUnavailable", "make_split",
           "make_loaders", "collate", "to_pyg", "late_slice"]
