"""Probability calibration metrics; no fitted state or test-dependent choices."""
import numpy as np
def probability_metrics(y,p,bins=15):
 y=np.asarray(y);p=np.asarray(p,dtype=float);p=np.maximum(p,1e-12);p/=p.sum(1,keepdims=True)
 conf=p.max(1);correct=p.argmax(1)==y;ece=0
 for i in range(bins):
  m=(conf>=i/bins)&(conf<((i+1)/bins)) if i<bins-1 else (conf>=i/bins)&(conf<=1)
  if m.any():ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
 return dict(nll=float(-np.log(p[np.arange(len(y)),y]).mean()),brier_multiclass=float(((p-np.eye(p.shape[1])[y])**2).sum(1).mean()),ece=float(ece),ece_bins=bins)

def transform(p,temperature):
 logp=np.log(np.maximum(p,1e-12))/temperature;logp-=logp.max(1,keepdims=True);out=np.exp(logp);return out/out.sum(1,keepdims=True)

