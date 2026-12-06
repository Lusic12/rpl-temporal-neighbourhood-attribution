import copy,tempfile,unittest
from pathlib import Path
import numpy as np
from iotj_data.build_pools import load_uos,interface_id,build_radar,RADAR_CLASSES
from iotj_data.raw_rules.uos import build_tables
from iotj_data.verify_pool import compare
from rpl_shift.calibration import probability_metrics,transform
from tests.test_iotj_data import synthetic_pool
class RawControls(unittest.TestCase):
 def test_raw_uos_string_labels_and_packet_weighted_merge(self):
  data='Time,Source,Destination,Info,Rank,Length,label\n0,fe80::1,aaaa::2,DODAG Information Object,100,20,Normal\n1,aaaa::1,fe80::2,DODAG Information Object,400,30,Attack\n2,aaaa::1,fe80::2,DODAG Information Object,400,40,Normal\n'
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'capture.csv';p.write_text(data);f=load_uos(p)
  self.assertEqual(f.attack.tolist(),[0,1,0]);self.assertEqual(f.dio.tolist(),[1,1,1])
  for col in ['Source','Destination']:f[col]=f[col].map(interface_id)
  nodes,edges=build_tables(f);source=nodes[nodes.address==interface_id('fe80::1')].iloc[0]
  self.assertEqual(source.rank_mean,300);self.assertEqual(source.label,1);self.assertEqual(source.packet_sent_count,3)
  self.assertEqual(len(edges),1)
 def test_radar_auxiliary_inventory_keeps_declared_legitimate_files(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);folder=root/'Legitimate/Packet_Trace_1500s';folder.mkdir(parents=True)
   data='PHY_LAYER_START_TIME(US),SOURCE_ID,DESTINATION_ID,TRANSMITTER_ID,RECEIVER_ID,RPL_RANK,RPL_VERSION,CONTROL_PACKET_TYPE/APP_NAME,PCKT_LABEL\n0,SENSOR-1,SENSOR-2,SENSOR-1,SENSOR-2,100,2,DIO,0\n'
   for name in ['111.csv','114.csv']:(folder/name).write_text(data)
   report={};p=build_radar(root,report,'exclude',None)
   self.assertEqual(p.runs,['Legitimate/111.csv']);self.assertTrue(bool(p.extra.all()))
   self.assertEqual([r['run'] for r in report['inventory'] if not r['included']],['Legitimate/114.csv'])
 def test_pool_parity_detects_labels_features_edges_and_missing_targets(self):
  a=synthetic_pool();self.assertTrue(compare(a,a)['pass'])
  b=copy.deepcopy(a);b.y[0]=(b.y[0]+1)%len(b.class_names);self.assertFalse(compare(a,b)['pass'])
  b=copy.deepcopy(a);b.x[0,0]+=1;self.assertFalse(compare(a,b)['pass'])
  b=copy.deepcopy(a);b.edge_type[0]=1-b.edge_type[0];self.assertFalse(compare(a,b)['pass'])
 def test_radar_raw_aggregation_and_metadata_label_vocabulary(self):
  self.assertEqual(len(RADAR_CLASSES),16)
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);d=root/'Blackhole/Packet_Trace_1500s';d.mkdir(parents=True)
   (d/'101.csv').write_text('PHY_LAYER_START_TIME(US),SOURCE_ID,DESTINATION_ID,TRANSMITTER_ID,RECEIVER_ID,RPL_RANK,RPL_VERSION,CONTROL_PACKET_TYPE/APP_NAME,PCKT_LABEL\n0,SENSOR-1,SENSOR-2,SENSOR-1,SENSOR-2,100,2,DIO,0\n2000000,SENSOR-1,SENSOR-2,SENSOR-1,SENSOR-2,0,,APP,0\n')
   (d/'attacks_start_time.txt').write_text('101: Test - Malicious node: 1 - Attack start time: 1000000\n')
   p=build_radar(root,{},'exclude',None)
   self.assertEqual(p.class_names,RADAR_CLASSES);self.assertEqual(p.y.tolist(),[1,0])
   np.testing.assert_array_equal(p.x.numpy()[0],[100,100,1,1,0,0,2,0])
   self.assertEqual(p.x.numpy()[1,7],2);self.assertEqual(int((p.edge_type==0).sum()),1)
 def test_probability_metrics_known_values_and_temperature_order(self):
  p=np.array([[.8,.2],[.2,.8]]);y=np.array([0,1]);r=probability_metrics(y,p)
  self.assertAlmostEqual(r['nll'],-np.log(.8));self.assertAlmostEqual(r['brier_multiclass'],.08);self.assertAlmostEqual(r['ece'],.2)
  p=np.array([[.1,.9],[.7,.3],[.2,.8]])
  np.testing.assert_array_equal(np.argsort(p[:,0]),np.argsort(transform(p,3.)[:,0]))
if __name__=='__main__':unittest.main()
