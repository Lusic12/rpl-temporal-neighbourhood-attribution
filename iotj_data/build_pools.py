"""Raw-only builders. No legacy cache/model/pool is read by this module.

Rules are reconstructed from released CSVs and numerical audits, not an
independent reimplementation of the original unpublished preprocessing.
Conditional RADAR identifier mappings must be supplied explicitly.
"""
from __future__ import annotations
import argparse,hashlib,ipaddress,json,re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .pool import Pool
from .raw_rules import beh,radar,uos
RADAR_EXTRA_RUNS={'Wormhole/107.csv','Wormhole/108.csv','Legitimate/111.csv','Legitimate/112.csv','Legitimate/113.csv','Legitimate/115.csv'}
RADAR_CLASSES=['Normal', 'blackhole', 'clone_id', 'continuous_sinkhole', 'delayed_reply', 'dis', 'hello_flood', 'local_repair', 'rank', 'replay', 'selective_forward', 'sinkhole', 'sybil', 'version', 'wormhole', 'worst_parent']
PINS={'beh':'99a21dda43aa66392951f3add11c8ff695254f806f4ec5185758f6f706e8c458','radar':'8e409f63b81c380fde8382576db04d6abbe336e8f94000cc1bb7db6f5891f897','uos':'44460eb53931174909b82feb1d6d37b38cb0ef3514a84eb6907d0342ef064d63'}
BEH_FEATURES=['rpl_ver','rpl_rank','dis_sent','dio_sent','dao_sent']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def record(run,window,group,ids,x,y,pairs,**kw):
 ids=list(map(int,ids));lookup={n:i for i,n in enumerate(ids)}
 assert len(lookup)==len(ids)
 pairs=[(lookup[int(u)],lookup[int(v)]) for u,v in pairs if int(u)!=int(v) and int(u) in lookup and int(v) in lookup]
 # Edge order is immaterial; multiplicity is preserved unless raw rule deduplicates.
 e=torch.tensor(pairs+[(i,i) for i in range(len(ids))],dtype=torch.long).T.contiguous()
 return dict(run=run,window=int(window),group=str(group),node_ids=torch.tensor(ids),
             x=torch.as_tensor(np.asarray(x),dtype=torch.float32),y=torch.as_tensor(np.asarray(y),dtype=torch.long),
             edge_index=e,edge_type=torch.tensor([0]*len(pairs)+[1]*len(ids)),**kw)

def build_beh(source,log_root,report):
 mapping=beh.audit(source,log_root)
 if not mapping['one_to_one'] or mapping['ambiguous_logs']:raise ValueError('Incomplete/ambiguous raw log mapping')
 rows,_=beh.recover_runs(source);groups={m['run']:m['topology'] for m in mapping['matches']}
 graphs=[]
 for j,frame in enumerate(rows):
  run=f'sim{j:03d}'
  for w,f in frame.groupby('time_sec',sort=True):
   f=f.sort_values('node_id');ids=f.node_id.astype(int).tolist()
   graphs.append(record(run,w,groups[run],ids,np.log1p(f[BEH_FEATURES].to_numpy(float)),f.label.to_numpy(int),zip(f.node_id,f.parent_id)))
 report['source_mapping']=mapping
 report['source_mapping']['source_repository_commit']='52d92963ec1d24fdb5fcee2007f75281ceb10b6c (archive pinned by download URL)'
 report['source_log_sha256']={p.relative_to(log_root).as_posix():sha(p) for p in sorted(log_root.rglob('*.testlog'))}
 return Pool.from_graphs('rpl_ids_beh',graphs,class_names=['Normal','VNA','DRA','DISA','SFA'],feature_names=BEH_FEATURES,edge_dim=10,
       level3={'mode':'group','n_folds':6,'shuffle':False,'name':'unseen source topology','unit':'source simulation topology'},provenance=report)

def layout(run):
 t=run.lower()
 if 'small' in t:return 'small_single_dodag'
 return 'medium_dual_dodag' if 'dualdodag' in t else 'medium_single_dodag'

def load_uos(path):
 return uos.prepare(path)

def interface_id(value):
 try:return f'iid:{int(ipaddress.IPv6Address(value)) & ((1<<64)-1):016x}'
 except ipaddress.AddressValueError:raise ValueError(f'Unparseable IPv6 address: {value}')

def build_uos(source,report,node_level):
 graphs=[];inventory=[]
 for p in sorted(source.rglob('*.csv')):
  run=p.relative_to(source).as_posix();entry=dict(run=run,sha256=sha(p));inventory.append(entry)
  try:f=load_uos(p)
  except pd.errors.EmptyDataError:entry.update(status='excluded',reason='empty file');continue
  if 'label' not in f:
   if 'normal' not in run.lower():entry.update(status='excluded',reason='attack capture lacks labels');continue
   f['label']=0;entry['label_fallback']='Normal path only'
  # Published labels use attack vs Normal; no predicted labels or cached mapping.
  # prepare() retains the release's string-label rule, including Normal fallback.
  if node_level=='interface_id':
   for col in ['Source','Destination']:
    keep=uos.is_unicast(f[col]);f.loc[keep,col]=f.loc[keep,col].map(interface_id)
  nodes,pairs=uos.build_tables(f)
  for w,g in nodes.groupby('win',sort=True):
   g=g.sort_values('node_id')
   if len(g)<2:continue
   e=pairs[pairs.win==w]
   graphs.append(record(run,w,layout(run),g.node_id,g[uos.FEATURES].to_numpy(),g.label.to_numpy(),zip(e.source_id,e.destination_id),stratum=run.split('/')[0]))
  entry.update(status='included',rows=len(f),raw_windows=int(nodes.win.nunique()))
 report.update(inventory=inventory,node_level=node_level,interface_id_limitation='Interface suffix equivalence is a sensitivity assumption, not verified physical-device identity')
 return Pool.from_graphs('uos' if node_level=='address' else 'uos_interface_id',graphs,class_names=['Normal','Sinkhole'],feature_names=uos.FEATURES,edge_dim=10,
   level3={'mode':'run','n_folds':3,'val_fraction':.15,'min_runs_for_val':4,'val_from':'runs','name':'unseen layout','unit':'documented UOS layout'},provenance=report)

def build_radar(source,report,mode,manifest,only_runs=None):
 graphs=[];inventory=[];conditional={}
 if mode=='legacy_manifest':
  if manifest is None:raise ValueError('Conditional mapping requires explicit manifest')
  for row in pd.read_csv(manifest).to_dict('records'):conditional.setdefault(row['trace'],{})[row['raw_truncated_token']]=int(row['pool_node_id'])
  report['conditional_mapping_manifest_sha256']=sha(manifest)
 radar.EXCLUDE_MALFORMED_ROWS=mode=='exclude'
 labels=RADAR_CLASSES
 onset_families={'blackhole','selective_forward','version','worst_parent'}
 for p in sorted(source.glob('*/Packet_Trace_1500s/*.csv')):
  scenario=p.parent.parent.name;run=f'{scenario}/{p.name}';group=p.stem
  # Only published 80 primary and six declared auxiliary identities (two Wormhole and four Legitimate) enter this protocol.
  included=group in {'101','102','103','104','105'} or run in RADAR_EXTRA_RUNS
  inventory.append(dict(run=run,sha256=sha(p),included=included,reason=None if included else 'outside declared 80-primary + 6-extra protocol'))
  if not included or (only_runs is not None and run not in only_runs):continue
  radar.UNKNOWN_ID_MAP=conditional.get(run,{})
  data=radar.build(p,250000);meta=radar.scenario_meta(p.parent/'attacks_start_time.txt',p.stem)
  cls=scenario.lower();cls={'legitimate':'Normal','helloflood':'hello_flood','sniffing_and_replay':'replay'}.get(cls,cls)
  if cls not in labels:raise ValueError(f'Unexpected scenario {cls!r}; class order={labels!r}')
  ai=labels.index(cls)
  bywin={}
  for w,node in data['nodes']:bywin.setdefault(w,[]).append(node)
  byedge={}
  for w,u,v in data['edges']:byedge.setdefault(w,[]).append((u,v))
  for w,ids in sorted(bywin.items()):
   ids=sorted(ids);x=[];y=[]
   for node in ids:
    key=(w,node);row=data['sent'].loc[key] if key in data['sent'].index else None
    x.append([row.rank_mean,row.rank_min,row.version_mean,row.dio,row.dao,row.dis,row.sent,row.recv] if row is not None else [0,0,0,0,0,0,0,float(data['recv'].get(key,0))])
    if cls in onset_families:
     if not meta:raise ValueError(f'Missing onset metadata: {run}')
     attack=node in meta['nodes'] and data['mean_times'][w]>=meta['start']
    else:attack=key in data['packet_any']
    y.append(ai if attack else 0)
   graphs.append(record(run,w,group,ids,x,y,byedge.get(w,[]),extra=group not in {'101','102','103','104','105'}))
  print(json.dumps(dict(built=run,graphs=len(bywin),unknown=data['unknown_tokens'])),flush=True)
 report.update(inventory=inventory,truncated_policy=mode,labels='metadata-attacker onset for four named families; packet-touch for other families; labels preserved as benchmark targets, not verified attack behaviour')
 return Pool.from_graphs('radar',graphs,class_names=labels,feature_names=radar.FEATURES,edge_dim=10,
      level3={'mode':'group','n_folds':5,'shuffle':False,'name':'unseen trace ID','unit':'trace/layout identifier'},provenance=report)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dataset',choices=PINS,required=True);ap.add_argument('--source',type=Path,required=True)
 ap.add_argument('--source-archive',type=Path);ap.add_argument('--beh-log-root',type=Path);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--node-level',choices=['address','interface_id'],default='address');ap.add_argument('--radar-truncated',choices=['exclude','legacy_manifest'],default='exclude');ap.add_argument('--radar-manifest',type=Path)
 a=ap.parse_args();pinfile=a.source if a.dataset=='beh' else a.source_archive
 if pinfile is None:ap.error('--source-archive is required for archive checksum verification')
 digest=sha(pinfile)
 if digest!=PINS[a.dataset]:raise ValueError(f'Published source checksum mismatch: {pinfile}')
 report=dict(builder='raw-only revision v2',source_path=str(a.source),source_sha256=digest,source_files_note='Extracted-file hashes are recorded; archive-member parity is audited separately',legacy_cache_dependency=False)
 if a.dataset=='beh':
  if a.beh_log_root is None:ap.error('--beh-log-root required to recover source topologies')
  pool=build_beh(a.source,a.beh_log_root,report)
 elif a.dataset=='uos':pool=build_uos(a.source,report,a.node_level)
 else:pool=build_radar(a.source,report,a.radar_truncated,a.radar_manifest)
 a.out.parent.mkdir(parents=True,exist_ok=True);pool.save(a.out)
 a.out.with_suffix('.build.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(out=str(a.out),sha256=sha(a.out),graphs=pool.num_graphs,targets=pool.num_nodes)),flush=True)
if __name__=='__main__':main()
