"""Checkpoint sensitivity with no fitting and source-validation-only calibration."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score,confusion_matrix
from iotj_data import Pool,make_split,make_loaders
from . import train,baselines
from .controls import rewire,changed_fraction
from .evaluation import drop_features,evaluate
from .neighbour_history import attach_summary_history

from .calibration import probability_metrics,transform

def calibration(run):
 m=json.loads((run/'metrics.json').read_text());v=np.load(run/'predictions_val.npz');t=np.load(run/'predictions_test.npz')
 names=t['class_names'].tolist();normal=[n.lower() for n in names].index('normal')
 # Test labels never enter temperature or FAR threshold fitting.
 yv,pv,yt,pt=v['y'],v['prob'],t['y'],t['prob']
 fit=minimize_scalar(lambda u:probability_metrics(yv,transform(pv,np.exp(u)))['nll'],bounds=(-4,4),method='bounded')
 temp=float(np.exp(fit.x));out=dict(run=str(run),temperature=temp,temperature_fit='source validation NLL only; bounded log-temperature [-4,4]',fit_success=bool(fit.success),log_temperature_bounds=[-4,4],test_target_ids_sha256=hashlib.sha256('\n'.join(t['target_ids'].tolist()).encode()).hexdigest(),calibration={})
 target_far=m['settings'].get('target_far',.05)
 for label,T in [('uncalibrated',1.),('temperature',temp)]:
  pval,ptest=(pv,pt) if label=='uncalibrated' else (transform(pv,T),transform(pt,T))
  normal_scores=1-pval[yv==normal,normal]
  threshold=m['alarm_threshold_from_validation'] if label=='uncalibrated' else (float(np.quantile(normal_scores,1-target_far)) if len(normal_scores) else None)
  # Preserve original float32 subtraction/tie decisions for the baseline alarm.
  alarm=(1-ptest[:,normal])>=threshold if threshold is not None else None;attack=yt!=normal
  out['calibration'][label]=dict(temperature=T,threshold=threshold,val=probability_metrics(yv,pval),test=probability_metrics(yt,ptest),
   test_far=float(alarm[~attack].mean()) if alarm is not None and (~attack).any() else None,test_attack_recall=float(alarm[attack].mean()) if alarm is not None and attack.any() else None,
   test_macro_f1=float(f1_score(yt,ptest.argmax(1),labels=np.arange(len(names)),average='macro',zero_division=0)))
 out['confusion_matrix']=confusion_matrix(yt,pt.argmax(1),labels=np.arange(len(names))).tolist();out['class_names']=names
 out['predicted_class_counts']=np.bincount(pt.argmax(1),minlength=len(names)).tolist()
 out['multisource_oof_pooling']=dict(status='not performed',reason='Existing other-fold fits may include this test topology. Requires auxiliary fits with the target test group excluded at all fitting/calibration stages.')
 return out

def load_run(run,pool_root,device='cpu'):
 metrics=json.loads((run/'metrics.json').read_text());settings=metrics['settings'];neural=(run/'best.pt').exists()
 poolpath=pool_root/Path(settings['pool']).name
 pool=Pool.load(poolpath);drop_features(pool,settings.get('drop_feature',[]))
 parser=train.parser() if neural else baselines.parser();args=parser.parse_args(['--pool',str(poolpath),'--mode',settings['mode']])
 for key,value in settings.items():
  if hasattr(args,key):setattr(args,key,value)
 args.pool=str(poolpath);args.device=device
 no_nbr=(args.arch in ['mlp','gru'] or (args.arch=='local_deviation' and args.relational=='none')) if neural else not args.neighbours
 split=make_split(pool,mode=args.mode,fold=args.fold,seed=args.split_seed,history=args.history if neural else args.lags,
       edge_scope='self_only' if no_nbr else (args.edge_scope if neural else 'factual_1hop'),
       val_group_override=args.val_group,source_matched_temporal=args.source_matched_temporal)
 if split.fingerprint()!=metrics['split_fingerprint']:raise ValueError('Split fingerprint differs from saved run')
 if settings.get('edges','true')!='true':raise ValueError('Frozen controls must start from an observed-edge fit')
 if neural:
  model=train.build_model(args,len(pool.feature_names),len(pool.class_names),pool.edge_dim)
  model.load_state_dict(torch.load(run/'best.pt',weights_only=True,map_location='cpu'));model=model.to(device).eval()
 else:
  if args.model=='lightgbm':
   import lightgbm as lgb
   model=lgb.Booster(model_file=str(run/'model.txt'))
  else:
   import xgboost as xgb
   model=xgb.XGBClassifier(n_jobs=1);model.load_model(run/'model.ubj');model.set_params(device='cpu',n_jobs=1)
  if args.lag_neighbours:args.neighbour_history='summary_history'
  if args.neighbour_history=='summary_history':attach_summary_history(split,args.lags,args.dedup_edges,args.summary_mode)
 return metrics,args,pool,split,model,neural

def infer(graphs,model,args,neural,device):
 if neural:return train.predict(model,graphs,torch.device(device))
 x,y=baselines.table(graphs,args.lags,args.neighbours,args.summary_mode,args.dedup_edges,args.neighbour_history,args.history_mask)
 p=model.predict(x) if args.model=='lightgbm' else model.predict_proba(x)
 return torch.from_numpy(y),torch.from_numpy(np.asarray(p,dtype=np.float32))

def frozen(run,pool_root,device):
 metrics,args,pool,split,model,neural=load_run(run,pool_root,device)
 normal=[n.lower() for n in pool.class_names].index('normal');threshold=metrics['alarm_threshold_from_validation']
 out=dict(run=str(run),checkpoint_sha256=hashlib.sha256(next(p for p in [run/'best.pt',run/'model.ubj',run/'model.txt'] if p.exists()).read_bytes()).hexdigest(),device=device,train_val_unchanged=True,controls={})
 observed=None
 for condition in ['true','rewired','permuted']:
  graphs=split.test if condition=='true' else rewire(split.test,args.split_seed,condition)
  y,p=infer(graphs,model,args,neural,device)
  if condition=='true':
   saved=np.load(run/'predictions_test.npz');ids=np.asarray([f'{g.run}|{g.window}|{n}' for g in graphs for n in g.node_ids.tolist()])
   if not np.array_equal(saved['target_ids'],ids) or not np.array_equal(saved['y'],y.numpy()):raise ValueError('Saved target identity/label mismatch')
   error=float(np.max(np.abs(saved['prob']-p.numpy())))
   if not np.allclose(saved['prob'],p.numpy(),atol=2e-5,rtol=2e-5):raise ValueError(f'Observed prediction parity failed ({error})')
   out['observed_probability_max_error']=error
  scored=evaluate(graphs,y,p,pool.class_names,normal,threshold);scored.update(probability_metrics(y.numpy(),p.numpy()))
  scored['changed_fraction']=0 if condition=='true' else changed_fraction(split.test,graphs)
  out['controls'][condition]=scored
 out['delta_macro_f1']={k:out['controls'][k]['macro_f1']-out['controls']['true']['macro_f1'] for k in ['rewired','permuted']}
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--pool-root',type=Path,default=Path('data/pools'));ap.add_argument('--device',default='cpu');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--calibration-only',action='store_true');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(a.threads)
 out=calibration(a.run) if a.calibration_only else frozen(a.run,a.pool_root,a.device)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(out=str(a.out),complete=True)),flush=True)
if __name__=='__main__':main()
