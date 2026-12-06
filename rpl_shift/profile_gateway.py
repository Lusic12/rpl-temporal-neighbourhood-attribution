"""Isolated one-thread checkpoint inference profile on actual held-out graphs.

Timing excludes pool loading/scaler fitting. For trees it includes construction
of the tabular features. RSS is measured in a separate pass to avoid a sampler
thread perturbing the timed pass. No ARM extrapolation is made.
"""
import argparse,json,os,platform,resource,time
from pathlib import Path
import numpy as np
import psutil
import torch
from .eval_frozen import load_run
from .baselines import table

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--pool-root',type=Path,default=Path('data/pools'));ap.add_argument('--windows',type=int,default=500);ap.add_argument('--warmup',type=int,default=20);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 started=time.perf_counter();metrics,args,pool,split,model,neural=load_run(a.run,a.pool_root,'cpu');load_seconds=time.perf_counter()-started
 if not neural:
  if args.model=='lightgbm':model.reset_parameter({'num_threads':1})
  else:model.set_params(n_jobs=1,device='cpu')
 def call(g):
  if neural:
   kw=dict(x_seq=g.x_seq,seq_mask=g.seq_mask,edge_type=g.edge_type)
   if getattr(model,'time_aware_dt',False):kw['dt_seq']=g.dt_seq
   return model(g.x,g.edge_index,**kw)
  x,_=table([g],args.lags,args.neighbours,args.summary_mode,args.dedup_edges,args.neighbour_history,args.history_mask)
  return model.predict(x,num_threads=1) if args.model=='lightgbm' else model.predict_proba(x)
 groups={name:[g for g in split.test if g.group==name] for name in sorted({g.group for g in split.test})}
 process=psutil.Process();records=[]
 for group,graphs in groups.items():
  # Evenly spaced fixed windows, chronological order retained; no label-based selection.
  selected=[graphs[i] for i in np.linspace(0,len(graphs)-1,min(a.windows,len(graphs)),dtype=int)]
  with torch.inference_mode():
   for i in range(a.warmup):call(selected[i%len(selected)])
   baseline=process.memory_info().rss;durations=[]
   for g in selected:
    begin=time.perf_counter_ns();call(g);durations.append((time.perf_counter_ns()-begin)/1e6)
   # Distinct memory pass, native allocations included; sampled RSS can miss transient peaks.
   rss=[process.memory_info().rss]
   for g in selected:call(g);rss.append(process.memory_info().rss)
   flops=None;coverage='not counted (tree traversal)'
   if neural:
    try:
     from torch.utils.flop_counter import FlopCounterMode
     with FlopCounterMode(display=False) as mode:call(selected[0])
     flops=int(mode.get_total_flops());coverage='PyTorch supported operations only; scatter, softmax, exponentials and activations may be uncounted. Not an exact total.'
    except Exception as error:coverage=f'unsupported: {type(error).__name__}: {error}'
  g=selected[0];history=args.history if neural else args.lags;d=len(pool.feature_names)
  # Only RADAR physical 5-second interval is established by the microsecond timestamp conversion here.
  physical_window_seconds=5. if 'radar' in pool.dataset else None
  records.append(dict(group=group,windows=len(selected),warmup=a.warmup,node_count=dict(min=min(g.num_nodes for g in selected),max=max(g.num_nodes for g in selected),mean=float(np.mean([g.num_nodes for g in selected]))),
   observed_edge_count=dict(min=min(int((g.edge_type==0).sum()) for g in selected),max=max(int((g.edge_type==0).sum()) for g in selected)),
   latency_median_ms=float(np.median(durations)),latency_p95_ms=float(np.quantile(durations,.95)),latency_samples_ms=durations,
   inference_rss_baseline_bytes=baseline,inference_sampled_peak_rss_bytes=max(rss),inference_sampled_peak_rss_delta_bytes=max(0,max(rss)-baseline),
   history_float32_feature_buffer_bytes_by_selected_graph=[g.num_nodes*history*d*4 for g in selected],
   first_graph_supported_flops=flops,first_graph_supported_mac_equivalent=flops/2 if flops is not None else None,operation_count_coverage=coverage,
   physical_window_seconds=physical_window_seconds,budget_utilization_pct=float(np.quantile(durations,.95))/(physical_window_seconds*1000)*100 if physical_window_seconds else None))
 checkpoint=next(p for p in [a.run/'best.pt',a.run/'model.ubj',a.run/'model.txt'] if p.exists())
 report=dict(run=str(a.run),hardware=dict(platform=platform.platform(),processor=platform.processor(),cpu_model=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].lstrip('\t :') if Path('/proc/cpuinfo').exists() else None),
  protocol=dict(threads=1,torch_threads=torch.get_num_threads(),tree_threads=1,timing_scope='single window inference; tree feature construction included; pool loading/scaler/history preparation excluded',sample_selection='evenly spaced held-out windows, no labels used',memory_limitation='Process high-water includes loading/scaling; inference sampled RSS may miss transient peaks; no tracemalloc native-memory claim',streaming='Actual sliding-window implementation, not a stateful streaming recurrence'),
  checkpoint_bytes=checkpoint.stat().st_size,declared_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad) if neural else None,
  all_parameters=sum(p.numel() for p in model.parameters()) if neural else None,parameter_fp32_bytes=sum(p.numel()*p.element_size() for p in model.parameters()) if neural else None,
  load_preprocess_seconds=load_seconds,process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,train_seconds_recorded=metrics.get('training_seconds',metrics.get('seconds')),train_time_scope='v1 seconds includes some evaluation; not an isolated fit timer' if 'training_seconds' not in metrics else 'fit loop',records=records)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(out=str(a.out),complete=True)),flush=True)
if __name__=='__main__':main()
