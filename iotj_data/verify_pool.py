"""Compare raw-built and archived pools by target/edge identities, not row order."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from .pool import Pool
from .build_pools import sha

def compare(a,b,atol=1e-5,rtol=1e-6):
 assert a.class_names==b.class_names and a.feature_names==b.feature_names
 ga={(a.run_of(i),int(a.window[i])):i for i in range(a.num_graphs)}
 gb={(b.run_of(i),int(b.window[i])):i for i in range(b.num_graphs)}
 assert len(ga)==a.num_graphs and len(gb)==b.num_graphs
 total=Counter();errors=np.zeros(len(a.feature_names));examples=[]
 for key in sorted(ga.keys()&gb.keys()):
  ia,ib=ga[key],gb[key];na,nb=[slice(*map(int,p.node_ptr[i:i+2])) for p,i in [(a,ia),(b,ib)]]
  ida,idb=a.node_ids[na].tolist(),b.node_ids[nb].tolist();ra={n:j for j,n in enumerate(ida)};rb={n:j for j,n in enumerate(idb)}
  total['missing_targets']+=len(ra.keys()-rb.keys());total['additional_targets']+=len(rb.keys()-ra.keys());total['group_mismatch_graphs']+=a.group_of(ia)!=b.group_of(ib)
  common=sorted(ra.keys()&rb.keys());xa=a.x[na].numpy()[[ra[n] for n in common]];xb=b.x[nb].numpy()[[rb[n] for n in common]]
  if len(common):
   diff=np.abs(xa.astype(float)-xb.astype(float));errors=np.maximum(errors,diff.max(0));total['feature_values_over_tolerance']+=int((diff>(atol+rtol*np.abs(xa))).sum())
   total['label_mismatches']+=int((a.y[na].numpy()[[ra[n] for n in common]]!=b.y[nb].numpy()[[rb[n] for n in common]]).sum())
  total['matched_targets']+=len(common)
  def edges(p,i,ids):
   e=slice(*map(int,p.edge_ptr[i:i+2]));return Counter((ids[u],ids[v],t) for (u,v),t in zip(p.edge_index[:,e].T.tolist(),p.edge_type[e].tolist()))
  ea,eb=edges(a,ia,ida),edges(b,ib,idb)
  missing,extra=sum((ea-eb).values()),sum((eb-ea).values());total['missing_edges']+=missing;total['additional_edges']+=extra
  if (missing or extra or set(ida)!=set(idb)) and len(examples)<15:examples.append(dict(run=key[0],window=key[1],missing_edges=missing,additional_edges=extra,node_symmetric_difference=len(set(ida)^set(idb))))
 report=dict(tolerance=dict(atol=atol,rtol=rtol,reference='first/archive pool values'),reference_graphs=a.num_graphs,built_graphs=b.num_graphs,missing_graphs=len(ga.keys()-gb.keys()),additional_graphs=len(gb.keys()-ga.keys()),counts=dict(total),maximum_feature_absolute_errors=dict(zip(a.feature_names,errors.tolist())),examples=examples)
 report['pass']=not (report['missing_graphs'] or report['additional_graphs'] or any(total[k] for k in ['missing_targets','additional_targets','group_mismatch_graphs','label_mismatches','feature_values_over_tolerance','missing_edges','additional_edges']))
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--built',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--atol',type=float,default=1e-5);p.add_argument('--rtol',type=float,default=1e-6);a=p.parse_args()
 r=compare(Pool.load(a.reference),Pool.load(a.built),a.atol,a.rtol);r.update(reference_sha256=sha(a.reference),built_sha256=sha(a.built));a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
 if not r['pass']:raise SystemExit(1)
if __name__=='__main__':main()
