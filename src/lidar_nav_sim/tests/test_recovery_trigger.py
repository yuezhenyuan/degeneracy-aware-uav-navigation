import importlib.util,sys,unittest
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'scripts/collaboration/recovery_trigger.py'
s=importlib.util.spec_from_file_location('recovery_trigger',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
class TriggerTests(unittest.TestCase):
 def call(self,dv,states=None):
  n=len(dv);return m.find_trigger(np.arange(n)*.1,np.ones(n,int)if states is None else states,np.ones(n,bool),np.ones((n,3)),dv,np.zeros(n),40)
 def test_early_zero_never_triggers(self):
  n,trace=self.call(np.zeros(60));self.assertIsNone(n);self.assertFalse(any(x['armed']for x in trace))
 def test_signal_then_plateau_and_prefix_causality(self):
  dv=np.r_[np.zeros(5),np.full(5,.04),np.zeros(50)];n,trace=self.call(dv)
  self.assertIsNotNone(n);self.assertGreater(n,10)
  changed=dv.copy();changed[n:]=20;self.assertEqual(self.call(changed)[0],n)
  self.assertEqual(self.call(-dv)[0],n)
  changed[n:]=np.nan;self.assertEqual(self.call(changed)[0],n)
 def test_geometry_must_be_healthy(self):
  dv=np.r_[np.zeros(5),np.full(5,.04),np.zeros(50)];self.assertIsNone(self.call(dv,np.full(60,3))[0])
 def test_zero_mean_oscillation_is_not_stability(self):
  dv=np.r_[np.full(5,.04),np.tile([.03,-.03],28)][:60];self.assertIsNone(self.call(dv)[0])
 def test_timestamp_jitter_does_not_break_window_coverage(self):
  dv=np.r_[np.zeros(5),np.full(5,.04),np.zeros(50)];n=len(dv);t=np.arange(n)*.1+np.tile([-.0001,.0001],n//2)
  k,trace=m.find_trigger(t,np.ones(n,int),np.ones(n,bool),np.ones((n,3)),dv,np.zeros(n),40)
  self.assertIsNotNone(k);self.assertLessEqual(k,20)
  self.assertGreaterEqual(trace[-1]['window_span_s'],.5-1e-9)
 def test_no_force_at_deadline(self):
  self.assertIsNone(self.call(np.full(60,.01))[0])
if __name__=='__main__':unittest.main()
