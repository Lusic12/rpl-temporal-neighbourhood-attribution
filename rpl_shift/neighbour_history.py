"""Two distinct causal neighbourhood histories; never call them information-identical."""
from collections import defaultdict,deque
import torch
from .controls import neighbour_summary


def current_edge_history(g, lags, deduplicate=False):
    """Summarise individual histories of the CURRENT neighbours, as seen by LDN.

    Histories are own-observation sequences, not time-aligned physical snapshots.
    Padding is excluded from neighbour means/max/counts. Target differences are
    zero if that target-history position is missing; masks can be appended.
    """
    keep=g.edge_type==0
    a,b=g.edge_index[:,keep]
    src,dst=torch.cat([a,b]),torch.cat([b,a])
    if deduplicate and src.numel():src,dst=torch.unique(torch.stack([src,dst]),dim=1)
    x=g.x_seq[:,-lags:];mask=g.seq_mask[:,-lags:]
    n,L,d=x.shape
    count=x.new_zeros(n,L).index_add_(0,dst,mask[src].to(x.dtype))
    total=x.new_zeros(n,L,d).index_add_(0,dst,x[src]*mask[src].unsqueeze(-1))
    mean=total/count.clamp_min(1).unsqueeze(-1)
    values=x[src].masked_fill(~mask[src].unsqueeze(-1),-torch.inf)
    top=torch.full_like(x,-torch.inf).scatter_reduce_(0,dst[:,None,None].expand(-1,L,d),values,reduce='amax',include_self=True)
    top=torch.where(count.unsqueeze(-1)>0,top,torch.zeros_like(top))
    difference=torch.where((mask & (count>0)).unsqueeze(-1),x-mean,torch.zeros_like(x))
    return torch.cat([mean,top,difference,count.unsqueeze(-1)],dim=-1).flip(1).reshape(n,-1)


def attach_summary_history(split,lags,deduplicate=False,summary_mode='full'):
    """Past summaries on PAST graphs of the target node. This differs from above."""
    graphs=split.train+split.val+split.test+[g for gs in split.extra.values() for g in gs]
    assert len({g.pool_index for g in graphs})==len(graphs)
    cache=defaultdict(lambda:deque(maxlen=lags))
    for g in sorted(graphs,key=lambda g:(g.run,g.window)):
        summary=neighbour_summary(g,deduplicate=deduplicate)
        if summary_mode=='degree':summary=summary[:,-1:]
        elif summary_mode=='statistics':summary=summary[:,:-1]
        rows=[]
        for i,node in enumerate(g.node_ids.tolist()):
            key=(g.run,node);cache[key].append(summary[i])
            values=list(cache[key]);pad=[torch.zeros_like(summary[i])]*(lags-len(values))
            rows.append(torch.stack(pad+values).flip(0).reshape(-1))
        g.nbr_seq=torch.stack(rows)
