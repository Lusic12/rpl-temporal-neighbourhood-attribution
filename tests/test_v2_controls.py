import copy,importlib.util,os,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from iotj_data import make_split
from iotj_data.loader import Graph,build_history
from rpl_shift.model import LocalDeviationNet
from rpl_shift.recipe import ClassBalancedFocalLoss
from rpl_shift.gnn_baselines import LaggedGraphSAGE
from rpl_shift.controls import neighbour_summary
from rpl_shift.neighbour_history import current_edge_history,attach_summary_history
from rpl_shift.baselines import parser as tree_parser,build,table
from tests.test_iotj_data import synthetic_pool

def legacy(name,file):
 spec=importlib.util.spec_from_file_location(name,Path(os.environ['RPL_V1_ROOT'])/file)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class V2Controls(unittest.TestCase):
 @unittest.skipUnless(os.environ.get('RPL_V1_ROOT'), 'optional legacy source tree is unavailable')
 def test_default_model_matches_v1_parameter_values_and_output(self):
  old=legacy('_legacy_ldn','rpl_shift/model.py')
  torch.manual_seed(177);a=old.LocalDeviationNet(4,3,dropout=0).eval()
  torch.manual_seed(177);b=LocalDeviationNet(4,3,dropout=0).eval()
  self.assertEqual(list(a.state_dict()),list(b.state_dict()))
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
  g=make_split(synthetic_pool(),mode='temporal',history=8).test[0]
  kwargs=dict(x_seq=g.x_seq,seq_mask=g.seq_mask,edge_type=g.edge_type)
  torch.testing.assert_close(a(g.x,g.edge_index,**kwargs),b(g.x,g.edge_index,**kwargs),rtol=0,atol=0)

 def test_clean_select_can_load_sliced_v1_and_preserve_outputs(self):
  torch.manual_seed(20);a=LocalDeviationNet(4,3,dropout=0).eval()
  b=LocalDeviationNet(4,3,dropout=0,clean_select=True).eval()
  state=copy.deepcopy(a.state_dict())
  for k in ['encoder.select.weight','encoder.select.bias']:state[k]=state[k][:96]
  b.load_state_dict(state)
  self.assertEqual(sum(p.numel() for p in a.parameters())-sum(p.numel() for p in b.parameters()),2352)
  g=make_split(synthetic_pool(),mode='temporal',history=8).test[0]
  kwargs=dict(x_seq=g.x_seq,seq_mask=g.seq_mask,edge_type=g.edge_type)
  torch.testing.assert_close(a(g.x,g.edge_index,**kwargs),b(g.x,g.edge_index,**kwargs),rtol=0,atol=0)

 def test_isolated_context_invariant_to_unrelated_graph_edge_with_mask(self):
  m=LocalDeviationNet(4,3,mask_isolated=True,dropout=0).eval()
  with torch.no_grad():m.merge.bias.fill_(1)
  x=torch.randn(3,4);h=torch.randn(3,48)
  e0=torch.arange(3).repeat(2,1);t0=torch.ones(3,dtype=torch.long)
  e1=torch.cat([e0,torch.tensor([[1],[2]])],1);t1=torch.cat([t0,torch.zeros(1,dtype=torch.long)])
  a=m.neighbours(h,x,e0,t0);b=m.neighbours(h,x,e1,t1)
  torch.testing.assert_close(a[0],b[0],rtol=0,atol=0);self.assertTrue((b[0]==0).all())

 def test_gap_sequence_mask_and_first_valid_gap(self):
  x=torch.tensor([[1.],[2.],[3.]])
  seq,mask,dt=build_history(x,torch.tensor([7,7,7]),torch.zeros(3,dtype=torch.long),torch.tensor([0,3,9]),torch.zeros(3,dtype=torch.long),2,return_dt=True)
  torch.testing.assert_close(dt,torch.tensor([[0.,1.],[1.,3.],[1.,6.]]))
  self.assertTrue(torch.equal(seq[:,-1],x));self.assertTrue((dt[~mask]==0).all())

 def test_one_hop_sage_cannot_see_two_hops(self):
  model=LaggedGraphSAGE(1,2,history=1,num_layers=1,dropout=0).eval()
  for p in model.parameters():torch.nn.init.constant_(p,0.1)
  edges=torch.tensor([[0,1],[1,2]]);x=torch.ones(3,1);mask=torch.ones(3,1,dtype=torch.bool)
  a=model(x,edges,x_seq=x[:,None],seq_mask=mask)
  changed=x.clone();changed[2]=100
  b=model(changed,edges,x_seq=changed[:,None],seq_mask=mask)
  torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)

 def test_current_neighbour_history_is_not_past_graph_summary_history(self):
  split=make_split(synthetic_pool(n_windows=20),mode='temporal',history=4)
  attach_summary_history(split,4)
  g=split.test[-1]
  self.assertEqual(current_edge_history(g,4).shape[0],g.num_nodes)
  # Current slice must equal legacy current summary even if old neighbours changed.
  hist=current_edge_history(g,4).reshape(g.num_nodes,4,-1)
  torch.testing.assert_close(hist[:,0],neighbour_summary(g))
  g.x_seq[:,0]=1000;g.seq_mask[:,0]=False
  summary=current_edge_history(g,4).reshape(g.num_nodes,4,-1)
  self.assertTrue((summary[:,-1]==0).all())

 def test_dedup_reciprocal_count(self):
  g=Graph(x=torch.tensor([[1.],[4.]]),edge_index=torch.tensor([[0,1,0,1],[1,0,0,1]]),edge_type=torch.tensor([0,0,1,1]))
  a=neighbour_summary(g);b=neighbour_summary(g,deduplicate=True)
  torch.testing.assert_close(a[:,:-1],b[:,:-1]);torch.testing.assert_close(a[:,-1],2*b[:,-1])

 def test_validation_override_rejects_test_group_and_matches_targets(self):
  p=synthetic_pool(n_windows=20);a=make_split(p,mode='topology',fold=0)
  test=next(iter({g.group for g in a.test}));source=next(iter({g.group for g in a.train}))
  with self.assertRaises(ValueError):make_split(p,mode='topology',fold=0,val_group_override=test)
  b=make_split(p,mode='topology',fold=0,val_group_override=source)
  self.assertEqual([(g.run,g.window) for g in a.test],[(g.run,g.window) for g in b.test])
  self.assertEqual({g.group for g in b.val},{source})

 def test_source_matched_continuation_matches_late_targets_without_label_access(self):
  from iotj_data import late_slice
  p=synthetic_pool(n_windows=20);a=make_split(p,mode='topology',fold=0)
  b=make_split(p,mode='topology',fold=0,source_matched_temporal=True)
  self.assertEqual([(g.run,g.window) for g in late_slice(a.test,p)],[(g.run,g.window) for g in b.test])
  self.assertGreater(len(b.train),len(a.train))
  self.assertTrue({g.group for g in a.train}.issubset({g.group for g in b.train}))

 def test_decoupled_loss_matches_direct_formula_and_finite_gradient(self):
  c=torch.tensor([100.,10.,5.]);loss=ClassBalancedFocalLoss(c,.99,1.,.05,3,decoupled=True)
  z=torch.randn(6,3,requires_grad=True);y=torch.tensor([0,1,2,0,1,2]);logp=z.log_softmax(1)
  q=torch.full_like(z,.025);q.scatter_(1,y[:,None],.95);ce=-(q*logp).sum(1)
  expected=(loss.weight[y]*(1-(-ce.clamp(max=20)).exp())*ce).mean()
  actual=loss(z,y);torch.testing.assert_close(actual,expected);actual.backward();self.assertTrue(torch.isfinite(z.grad).all())

 @unittest.skipUnless(importlib.util.find_spec('xgboost'), 'optional XGBoost dependency is unavailable')
 def test_tree_macro_f1_stops_at_max_validation_f1(self):
  a=tree_parser().parse_args(['--pool','unused','--mode','topology','--device','cpu','--trees','25','--patience','3','--eval-metric','macro_f1'])
  rng=np.random.RandomState(3);x=rng.randn(180,3).astype(np.float32);y=((x[:,0]+rng.randn(180)*.4)>0).astype(int)
  model=build('xgboost',2,a);model.fit(x[:120],y[:120],eval_set=[(x[120:],y[120:])],verbose=False)
  history=model.evals_result()['validation_0']['macro_f1_metric']
  self.assertEqual(model.best_iteration,int(np.argmax(history)))

if __name__=='__main__':unittest.main()
